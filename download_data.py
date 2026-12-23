"""Download the original public Kaggle dataset archive."""
from pathlib import Path
from urllib.request import Request,urlopen
from zipfile import ZipFile
URL="https://www.kaggle.com/api/v1/datasets/download/andrewmvd/road-sign-detection"
path=Path("data/road-sign-detection.zip")
path.parent.mkdir(exist_ok=True)
if not path.exists():
    tmp=path.with_suffix(".partial")
    with urlopen(Request(URL,headers={"User-Agent":"Mozilla/5.0"}),timeout=120) as r,tmp.open("wb") as f:
        while chunk:=r.read(1024*1024):f.write(chunk)
    tmp.replace(path)
with ZipFile(path) as z:
    assert len([n for n in z.namelist() if n.startswith("annotations/") and n.endswith(".xml")])==877
    assert z.testzip() is None
print("Original archive verified:",path)
