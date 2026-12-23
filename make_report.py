"""Create two English pages from the measured test results."""
from pathlib import Path
import json
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor,white
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Paragraph
from reportlab.lib.utils import ImageReader

root=Path(__file__).resolve().parent; m=json.loads((root/"results/metrics.json").read_text())
w,h=A4; X=42; W=w-2*X
navy=HexColor("#263850"); accent=HexColor("#B55727"); muted=HexColor("#59636E"); pale=HexColor("#FCF0E8")
c=canvas.Canvas(str(root/"report.pdf"),pagesize=A4)
c.setTitle("CV-092 | Road-sign detection");c.setAuthor("Harith Raad Fahad Fadhel Al-Rubaie")
def para(s,y,size=10.4):
    p=Paragraph(s,ParagraphStyle("body",fontName="Helvetica",fontSize=size,leading=size*1.31,textColor=navy))
    _,ph=p.wrap(W,1000);p.drawOn(c,X,y-ph);return y-ph
def hd(s,y):
    c.setFillColor(accent);c.setFont("Helvetica-Bold",13);c.drawString(X,y,s);return y-10
def header(title):
    c.setFillColor(accent);c.rect(0,h-9,w,9,stroke=0,fill=1)
    c.setFillColor(navy);c.setFont("Helvetica-Bold",20);c.drawString(X,h-42,title)
    c.setFont("Helvetica",10);c.setFillColor(muted);c.drawString(X,h-60,"CV-092 | Harith Raad Fahad Fadhel Al-Rubaie")
def footer(n):
    c.setStrokeColor(HexColor("#DFD5CF"));c.line(X,40,w-X,40)
    c.setFillColor(muted);c.setFont("Helvetica",9);c.drawString(X,25,"COM404 | Al-Farabi University");c.drawRightString(w-X,25,f"{n} / 2")
def table(rows,y,headers=("Metric","Test result")):
    rh=23
    c.setFillColor(accent);c.rect(X,y-rh,W,rh,fill=1,stroke=0)
    c.setFont("Helvetica-Bold",10);c.setFillColor(white)
    c.drawString(X+8,y-15,headers[0]);c.drawRightString(X+W-8,y-15,headers[1]);y-=rh
    for i,(k,v) in enumerate(rows):
        if i%2==0:c.setFillColor(pale);c.rect(X,y-rh,W,rh,stroke=0,fill=1)
        c.setFont("Helvetica",10);c.setFillColor(navy);c.drawString(X+8,y-15,k);c.drawRightString(X+W-8,y-15,str(v));y-=rh
    return y
def image(name,y,maxh):
    p=root/"results"/name
    if not p.exists():return para("No examples of this category were observed.",y,9)
    im=ImageReader(str(p));iw,ih=im.getSize();r=min(maxh/ih,W/iw);ww,hh=iw*r,ih*r
    c.drawImage(im,X+(W-ww)/2,y-hh,width=ww,height=hh);return y-hh

header("Road-sign detection")
y=hd("Problem",h-88)
y=para("Locate and identify four categories of road signs and signals: traffic light, stop, speed limit, and crosswalk. The goal is a classical computer-vision detector, not a deep neural network.",y)
y=hd("Data and split",y-21)
y=para(f"The Road Sign Detection dataset, Andrew Maranhao (Kaggle), has 877 PNG street photographs with Pascal VOC bounding boxes. Random image-level 80/20 split (seed 92): <b>{m['train_images']} train, {m['test_images']} test</b>. Test annotations were not used for training. The detector limits image size to a maximum side of 720 pixels; boxes scale accordingly.",y)
y=para('<link href="https://www.kaggle.com/datasets/andrewmvd/road-sign-detection" color="#B55727">https://www.kaggle.com/datasets/andrewmvd/road-sign-detection</link>',y-4,9.2)
y=hd("Method",y-21)
y=para("<b>Propose:</b> threshold HSV ranges for red, yellow, green, blue, white and dark regions. Morphological closing connects fragmented regions. Candidate contours are rejected using area, aspect ratio, moment-based fill and principal-axis elongation; candidate expansions cover sign borders and tall traffic lights.",y)
y=para("<b>Classify:</b> resize each crop to 48 x 48, extract 900-dimensional HOG (8 x 8 cells, nine unsigned orientation bins, 2 x 2 L2-Hys blocks). Train a class-weighted linear SVM on annotated training crops, mirrored positives, matching proposals and background negatives (C = 0.1). At inference, reject background and negative-margin regions, then suppress overlaps at IoU 0.4.",y-5)
y=hd("Evaluation and measured test results",y-22)
y=para("One-to-one class-agnostic matching in score order at IoU >= 0.50. Detection precision = TP/(TP+FP); recall = TP/(TP+FN). Classification accuracy is correct labels among matched detections, not among all true signs.",y)
y=table([("Ground-truth boxes / predicted boxes",f"{m['gt']} / {m['predicted']}"),
         ("True positives / false positives / false negatives",f"{m['tp']} / {m['fp']} / {m['fn']}"),
         ("Detection precision",f"{100*m['precision']:.2f}%"),("Detection recall",f"{100*m['recall']:.2f}%"),
         ("Classification accuracy of matched signs",f"{100*m['classification_accuracy']:.2f}% ({m['matched_correct']}/{m['tp']})"),
         ("HSV proposal recall before SVM",f"{100*m['proposal_recall']:.2f}%")],y-8)
y=para(f"With correct class required, precision is {100*m['class_aware_precision']:.2f}% and recall is {100*m['class_aware_recall']:.2f}%. These are local test-set results, not real-world driving reliability.",y-9,9.8)
assert y>48,y
footer(1);c.showPage()

header("Detection examples and limitations")
y=hd("Test failures",h-88)
y=para("Green boxes mark ground truth (GT); orange boxes are predictions (P). Examples are selected by highest number of missed boxes, false detections and wrong matched labels. A prediction may overlap a sign but still fail IoU 0.5 or have the wrong label.",y,9.7)
y=image("failure_examples.jpg",y-5,180)
y=hd("Correct test detections",y-17)
y=para("The following examples, when available, have no unmatched boxes or incorrect matched classes.",y,9.5)
y=image("successful_examples.jpg",y-4,140)
y=hd("Analysis",y-17)
miss=m["gt"]-m["proposal_hits"]
y=para(f"{miss} of {m['gt']} true signs had no HSV candidate with IoU >= 0.5 before classification. Of the {m['tp']} matched detections, {m['tp']-m['matched_correct']} had the wrong class. Proposal generation is sensitive to color and scale; a classifier cannot recover a missing candidate. Background edges and similarly shaped objects can produce false detections.",y,9.5)
y=hd("Limitations and sources",y-17)
y=para("Fixed HSV bounds are sensitive to illumination, faded signs and reflections. HOG may confuse signs with similar silhouettes; resizing can remove detail from tiny signs. The split is random by image and is not grouped by capture location. No additional datasets or road deployment were tested.",y,9.4)
y=para("Sources: Andrew Maranhao, Road Sign Detection (Kaggle); Dalal and Triggs (2005), Histograms of Oriented Gradients; OpenCV and scikit-learn. ChatGPT assisted with code, experiment execution, plotting and report preparation. Results were calculated from the dataset annotations.",y-5,9.1)
assert y>46,y
footer(2);c.save()
