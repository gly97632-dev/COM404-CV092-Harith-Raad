"""HSV proposals + moment/shape filtering + HOG / linear SVM."""
from pathlib import Path
import argparse,csv,json,zipfile
from xml.etree import ElementTree as ET
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASSES=("background","trafficlight","stop","speedlimit","crosswalk")
SEED=92
CELL_IDS=(np.arange(48)[:,None]//8*6+np.arange(48)[None,:]//8).ravel()*9
PALETTE=[(0,0,0),(255,175,30),(255,70,85),(60,150,255),(200,100,240)]

def ious(box,boxes):
    if not len(boxes):return np.zeros(0)
    b=np.asarray(boxes,dtype=np.float32); a=np.asarray(box,dtype=np.float32)
    wh=np.maximum(np.minimum(a[2:],b[:,2:])-np.maximum(a[:2],b[:,:2]),0)
    inter=wh[:,0]*wh[:,1]
    ar=np.prod(a[2:]-a[:2]); br=np.prod(b[:,2:]-b[:,:2],axis=1)
    return inter/np.maximum(ar+br-inter,1e-9)

def load_case(z,name):
    root=ET.fromstring(z.read(name))
    img=cv2.imdecode(np.frombuffer(z.read("images/"+root.findtext("filename")),np.uint8),cv2.IMREAD_COLOR)
    if img is None:raise ValueError(name)
    h,w=img.shape[:2];boxes=[];labels=[]
    for obj in root.findall("object"):
        lab=obj.findtext("name").lower()
        if lab not in CLASSES:raise ValueError(lab)
        b=obj.find("bndbox")
        # VOC coordinates are treated as pixel corner bounds; clip to image.
        x1,y1,x2,y2=[int(float(b.findtext(k))) for k in ("xmin","ymin","xmax","ymax")]
        x1,x2=np.clip([x1,x2],0,w);y1,y2=np.clip([y1,y2],0,h)
        if x2>x1 and y2>y1:boxes.append([x1,y1,x2,y2]);labels.append(CLASSES.index(lab))
    if max(h,w)>720:
        scale=720/max(h,w);nw,nh=round(w*scale),round(h*scale)
        img=cv2.resize(img,(nw,nh),interpolation=cv2.INTER_AREA)
        boxes=np.asarray(boxes,np.float32)*[nw/w,nh/h,nw/w,nh/h]
    return img,np.asarray(boxes,np.float32).reshape(-1,4),np.asarray(labels,np.int32)

def proposals(image):
    h,w=image.shape[:2]
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    def mask(lo,hi):return cv2.inRange(hsv,np.array(lo,np.uint8),np.array(hi,np.uint8))
    red=mask((0,80,45),(12,255,255))|mask((166,80,45),(179,255,255))
    yellow=mask((13,65,65),(40,255,255))
    green=mask((40,65,55),(94,255,255))
    blue=mask((94,65,55),(135,255,255))
    white=mask((0,0,145),(179,85,255))
    dark=mask((0,0,0),(179,255,65))
    mixes=[(red,0),(yellow,0),(green,0),(blue,0),(red|yellow|green,0),(white,1),(dark,2)]
    candidates=[]
    close=cv2.getStructuringElement(cv2.MORPH_RECT,(3,3))
    def add(cx,cy,bw,bh,priority):
        a=(max(0,round(cx-bw/2)),max(0,round(cy-bh/2)),min(w,round(cx+bw/2)),min(h,round(cy+bh/2)))
        ww,hh=a[2]-a[0],a[3]-a[1]
        if ww>=8 and hh>=8 and ww*hh<0.80*w*h and 0.15<ww/hh<5:
            candidates.append((priority,a))
    for m,typ in mixes:
        m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,close)
        contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        ranked=[]
        for c in contours:
            x,y,bw,bh=cv2.boundingRect(c)
            if min(bw,bh)<5 or bw*bh>.8*w*h:continue
            mom=cv2.moments(c)
            if mom["m00"]<10:continue
            fill=mom["m00"]/(bw*bh)
            # Principal-axis spread from second central moments.
            a,b,d=mom["mu20"]/mom["m00"],mom["mu11"]/mom["m00"],mom["mu02"]/mom["m00"]
            disc=np.sqrt(max((a-d)**2+4*b*b,0))
            elong=(a+d+disc)/max(a+d-disc,1e-6)
            aspect=bw/bh
            if fill<0.10 or not 0.12<aspect<6 or elong>45:continue
            if typ==2 and aspect>1.4:continue
            score=(3-typ)*2+fill+min(np.sqrt(mom["m00"])/25,2)
            ranked.append((score,x,y,bw,bh))
        for priority,x,y,bw,bh in sorted(ranked,reverse=True)[:18 if typ==0 else 14]:
            cx,cy=x+bw/2,y+bh/2
            add(cx,cy,bw*1.12,bh*1.12,priority)
            if typ==0:
                add(cx,cy,bw*1.50,bh*1.50,priority-.4)
                # Bright bulbs can lie near the top, middle or bottom of a dark signal.
                if .55<bw/bh<1.8:
                    unit=max(bw,bh)
                    for shift in (-.85,0,.85):
                        add(cx,cy+shift*unit,unit*1.55,unit*3.0,priority-.65)
            elif typ==2:add(cx,cy,bw*1.16,bh*1.16,priority-.3)
    candidates.sort(reverse=True)
    kept=[]
    for _,b in candidates:
        if not len(kept) or ious(b,kept).max()<.88:
            kept.append(b)
        if len(kept)>=160:break
    return np.asarray(kept,np.float32).reshape(-1,4)

def hog(image,box):
    x1,y1,x2,y2=np.rint(box).astype(int)
    crop=image[y1:y2,x1:x2]
    if crop.size==0:raise ValueError("empty crop")
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    gray=cv2.resize(gray,(48,48),interpolation=cv2.INTER_AREA)
    # Unsigned gradient orientations in 9 bins, 8x8 cells; 2x2 cell
    # blocks with one-cell stride and L2-Hys normalisation.
    gray=gray.astype(np.float32)/255.0
    gx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=1)
    gy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=1)
    mag,angle=cv2.cartToPolar(gx,gy,angleInDegrees=True)
    bins=(angle.ravel()%180)/20
    lo=np.floor(bins).astype(np.int32);fraction=bins-lo
    hist=np.bincount(CELL_IDS+lo%9,weights=mag.ravel()*(1-fraction),minlength=324)
    hist+=np.bincount(CELL_IDS+(lo+1)%9,weights=mag.ravel()*fraction,minlength=324)
    cells=hist.reshape(6,6,9)
    blocks=np.concatenate([cells[:5,:5],cells[:5,1:],cells[1:,:5],cells[1:,1:]],axis=2)
    blocks/=np.sqrt(np.sum(blocks*blocks,axis=2,keepdims=True)+1e-6)
    blocks=np.minimum(blocks,.2)
    blocks/=np.sqrt(np.sum(blocks*blocks,axis=2,keepdims=True)+1e-6)
    return blocks.astype(np.float32).ravel()

def chosen_matches(boxes,gt):
    return np.array([ious(b,gt).max() if len(gt) else 0 for b in boxes])

def training_set(z,names):
    rng=np.random.default_rng(SEED);features=[];labels=[];proposal_hits=0;num_gt=0
    for idx,name in enumerate(names):
        img,gt,y=load_case(z,name)
        pp=proposals(img)
        for b,t in zip(gt,y):
            features.append(hog(img,b));labels.append(t)
            # Mirror training positives, never test images.
            x1,y1,x2,y2=np.rint(b).astype(int)
            if x2>x1 and y2>y1:
                crop=cv2.flip(img[y1:y2,x1:x2],1)
                if crop.size:features.append(hog(crop,[0,0,crop.shape[1],crop.shape[0]]));labels.append(t)
        if len(gt) and len(pp):
            for b,t in zip(gt,y):
                ov=ious(b,pp)
                num_gt+=1;proposal_hits+=int(ov.max()>=.5)
                for j in np.argsort(ov)[-3:]:
                    if ov[j]>=.5:features.append(hog(img,pp[j]));labels.append(t)
        if len(pp):
            overlaps=chosen_matches(pp,gt)
            negatives=np.flatnonzero(overlaps<.15)
            if len(negatives)>24:negatives=rng.choice(negatives,24,replace=False)
            for j in negatives:features.append(hog(img,pp[j]));labels.append(0)
        # Random background windows supplement the color candidates.
        h,w=img.shape[:2]
        for _ in range(8):
            bw=int(rng.uniform(.05,.30)*w);bh=int(rng.uniform(.05,.30)*h)
            if min(bw,bh)<8 or bw>=w or bh>=h:continue
            x=int(rng.integers(0,w-bw+1));yy=int(rng.integers(0,h-bh+1))
            b=[x,yy,x+bw,yy+bh]
            if not len(gt) or ious(b,gt).max()<.1:features.append(hog(img,b));labels.append(0)
        if (idx+1)%100==0:print(f"Training crops: {idx+1}/{len(names)} images",flush=True)
    x=np.asarray(features,np.float32); y=np.asarray(labels,np.int32)
    print("Training crops",x.shape,"class counts",np.bincount(y,minlength=5).tolist(),flush=True)
    svm=LinearSVC(C=.1,class_weight="balanced",random_state=SEED,dual="auto",max_iter=4000)
    svm.fit(x,y)
    return svm,np.bincount(y,minlength=5).tolist()

def predict(image,model,threshold=0.0,pp=None):
    if pp is None:pp=proposals(image)
    if not len(pp):return np.empty((0,4),np.float32),np.empty(0,int),np.empty(0)
    x=np.array([hog(image,b) for b in pp],dtype=np.float32)
    scores=model.decision_function(x)
    bestidx=scores.argmax(1)
    labels=model.classes_[bestidx];conf=scores[np.arange(len(pp)),bestidx]
    order=np.argsort(-conf);kept=[]
    for j in order:
        if labels[j]==0 or conf[j]<threshold:continue
        if not kept or ious(pp[j],pp[kept]).max()<.4:kept.append(j)
    return pp[kept],labels[kept],conf[kept]

def match(pred,plabels,gt,labels):
    # Confidence-sorted, one-to-one, class-agnostic matching at IoU >= .50.
    used=set();matches=[]
    for i,b in enumerate(pred):
        o=ious(b,gt)
        for j in np.argsort(-o):
            if o[j]<.5:break
            if j not in used:
                used.add(j);matches.append((i,int(j),float(o[j]),int(plabels[i]==labels[j])));break
    return matches

def render(image,gt,y,pred,p,caption):
    rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
    def draw(boxes,labels,color,prefix):
        for b,t in zip(boxes,labels):
            x1,y1,x2,y2=np.rint(b).astype(int)
            cv2.rectangle(rgb,(x1,y1),(x2,y2),color,2)
            tag=prefix+CLASSES[t]
            cv2.putText(rgb,tag,(x1,max(12,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.42,color,1,cv2.LINE_AA)
    draw(gt,y,(25,255,90),"GT: ")
    draw(pred,p,(255,100,30),"P: ")
    return rgb

def montage(out,name,items):
    if not items:return
    fig,axes=plt.subplots(1,len(items),figsize=(10,3.8),squeeze=False,layout="constrained")
    for ax,(caption,im) in zip(axes[0],items):
        ax.imshow(im);ax.set_title(caption,fontsize=9);ax.axis("off")
    fig.savefig(out/name,dpi=125);plt.close(fig)

def evaluate(z,names,model,out):
    rows=[]; confusion=np.zeros((4,4),int); successes=[]; failures=[]
    worst=[];good=[];total_gt=total_pred=tp=correct=proposal_hit=0
    for idx,name in enumerate(names):
        img,gt,y=load_case(z,name);pp=proposals(img)
        pred,pl,conf=predict(img,model,pp=pp)
        matches=match(pred,pl,gt,y)
        done=len(matches);right=sum(m[3] for m in matches)
        for i,j,_,_ in matches:confusion[y[j]-1,pl[i]-1]+=1
        hits=sum(bool(len(pp) and ious(b,pp).max()>=.5) for b in gt)
        row={"image":name.split("/")[-1],"gt":len(gt),"proposals":len(pp),"proposal_hits":hits,
             "predicted":len(pred),"tp":done,"fp":len(pred)-done,"fn":len(gt)-done,"correct_class":right}
        rows.append(row);total_gt+=len(gt);total_pred+=len(pred);tp+=done;correct+=right;proposal_hit+=hits
        error=(len(gt)-done)+(len(pred)-done)+(done-right)
        cap=f"{name.split('/')[-1][:-4]} | TP {done}, FP {len(pred)-done}, FN {len(gt)-done}"
        # Keep strongest failures and clean successes; exact deterministic selection.
        if error and (len(worst)<3 or error>worst[-1][0]):
            worst.append((error,cap,render(img,gt,y,pred,pl,cap)));worst.sort(key=lambda x:-x[0]);worst=worst[:3]
        if error==0 and done and len(good)<3:good.append((cap,render(img,gt,y,pred,pl,cap)))
        if (idx+1)%50==0:print(f"Test {idx+1}/{len(names)}",flush=True)
    with (out/"per_image.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    montage(out,"failure_examples.jpg",[(c,i) for _,c,i in worst])
    montage(out,"successful_examples.jpg",good)
    np.savetxt(out/"matched_class_confusion.csv",confusion,fmt="%d",delimiter=",",header=",".join(CLASSES[1:]),comments="")
    metrics={"test_images":len(names),"gt":total_gt,"predicted":total_pred,"tp":tp,"fp":total_pred-tp,"fn":total_gt-tp,
            "proposal_hits":proposal_hit,"proposal_recall":proposal_hit/total_gt,"precision":tp/max(total_pred,1),
            "recall":tp/total_gt,"matched_correct":correct,"classification_accuracy":correct/max(tp,1),
            "class_aware_precision":correct/max(total_pred,1),"class_aware_recall":correct/total_gt,
            "confusion":confusion.tolist()}
    return metrics

def run(data,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(data) as z:
        names=sorted(n for n in z.namelist() if n.startswith("annotations/") and n.endswith(".xml"))
        assert len(names)==877
        train,test=train_test_split(names,test_size=.2,random_state=SEED)
        (out/"split.json").write_text(json.dumps({"seed":SEED,"train":train,"test":test},indent=2))
        model,counts=training_set(z,train)
        modeldir=out.parent/"models";modeldir.mkdir(exist_ok=True)
        joblib.dump(model,modeldir/"hog_svm.joblib",compress=3)
        metrics=evaluate(z,test,model,out)
        metrics.update({"train_images":len(train),"training_crop_counts":dict(zip(CLASSES,counts))})
        (out/"metrics.json").write_text(json.dumps(metrics,indent=2))
        demo=out.parent/"examples";demo.mkdir(exist_ok=True)
        # Save one held-out photo for an offline prediction demo.
        img,gt,y=load_case(z,test[0]);cv2.imwrite(str(demo/"street.jpg"),img,[cv2.IMWRITE_JPEG_QUALITY,90])
        (demo/"source.txt").write_text(f"Original Road Sign Detection dataset; held-out {test[0]}. Resized to at most 720 px and JPEG encoded.\n")
        print(json.dumps(metrics,indent=2),flush=True)

def demo(image,model,out):
    img=cv2.imread(image)
    if img is None:raise FileNotFoundError(image)
    h,w=img.shape[:2]
    if max(h,w)>720:img=cv2.resize(img,(round(w*720/max(h,w)),round(h*720/max(h,w))))
    clf=joblib.load(model)
    b,y,c=predict(img,clf)
    rgb=render(img,[],[],b,y,"")
    out=Path(out);out.parent.mkdir(exist_ok=True,parents=True)
    cv2.imwrite(str(out),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    print([(CLASSES[t],np.rint(box).astype(int).tolist(),round(float(s),3)) for box,t,s in zip(b,y,c)])

if __name__=="__main__":
    cv2.setNumThreads(2)
    a=argparse.ArgumentParser()
    a.add_argument("--data",default="data/road-sign-detection.zip")
    a.add_argument("--out",default="results")
    a.add_argument("--demo",metavar="IMAGE")
    a.add_argument("--model",default="models/hog_svm.joblib")
    a.add_argument("--demo-output",default="demo_output.jpg")
    p=a.parse_args()
    if p.demo:demo(p.demo,p.model,p.demo_output)
    else:run(p.data,p.out)
