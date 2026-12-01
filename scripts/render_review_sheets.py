"""Render PDF pages locally and build review sheets; keep OCR-free text diagnostics."""
import argparse
import json
import shutil
import subprocess
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps
from pypdf import PdfReader

def main():
    p=argparse.ArgumentParser()
    p.add_argument("pdf",type=Path);p.add_argument("output",type=Path)
    p.add_argument("--pdftoppm",default=shutil.which("pdftoppm"))
    a=p.parse_args()
    if not a.pdftoppm:raise RuntimeError("Pass the bundled Poppler pdftoppm executable.")
    a.output.mkdir(parents=True,exist_ok=True)
    reader=PdfReader(a.pdf)
    subprocess.run([a.pdftoppm,"-scale-to","1280","-png",str(a.pdf),str(a.output/"page")],check=True)
    rendered=sorted(a.output.glob("page-*.png"),key=lambda f:int(f.stem.split("-")[-1]))
    assert len(rendered)==len(reader.pages)
    details=[]
    for i,page in enumerate(reader.pages):
        text=page.extract_text()
        assert text.strip()
        details.append(dict(page=i+1,text_chars=len(text),first=text.strip()[:100]))
    (a.output/"pages.json").write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding="utf-8")
    for start in range(0,len(rendered),8):
        selected=rendered[start:start+8]
        sheet=Image.new("RGB",(4*365,((len(selected)+3)//4)*540),"white");draw=ImageDraw.Draw(sheet)
        for pos,f in enumerate(selected):
            with Image.open(f) as im:thumb=ImageOps.contain(im.convert("RGB"),(356,505))
            x=(pos%4)*365;y=(pos//4)*540
            sheet.paste(thumb,(x,y));draw.text((x+7,y+509),f"Page {start+pos+1}",fill="black")
        sheet.save(a.output/f"overview-{start+1:03}.jpg",quality=92)
    print(a.pdf,len(rendered))
if __name__=="__main__":main()
