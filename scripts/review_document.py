"""Apply four Word reviewer corrections without rebuilding the desktop author's document."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile
from lxml import etree as ET
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/review_revision"
N={"w":"http://schemas.openxmlformats.org/wordprocessingml/2006/main","w15":"http://schemas.microsoft.com/office/word/2012/wordml","a":"http://schemas.openxmlformats.org/drawingml/2006/main","wp":"http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing","r":"http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
def xml(doc):
    return ET.tostring(doc,encoding="UTF-8",xml_declaration=True,standalone=True)
def edit(source):
    evidence=json.loads((OUT/"figures/sources.json").read_text(encoding="utf-8"))
    peak="、".join(f"{m['maximum']:.3f}" for m in evidence['attention'])
    with ZipFile(source) as zin:
        doc=ET.fromstring(zin.read("word/document.xml"))
        rels={r.get("Id"):r.get("Target") for r in ET.fromstring(zin.read("word/_rels/document.xml.rels"))}
        paras=doc.xpath("//w:body/w:p",namespaces=N)
        values={
        "图3-3以本地 LFW 样本展示眼部、鼻梁、唇部和下颌定位。":"图3-3按下颌、眉、鼻、眼和唇给出68点定位；坐标原点在左上角，横纵轴单位为像素。图中标出第9点（颏部）、31点（鼻尖）、37和46点（两侧眼角）及49点（嘴角）。",
        "图3-3同时展示变换前后的实测关键点。":"图3-3左右面板的编号一一对应，可沿同一关键点检查对齐前后的坐标变化。",
        "图3-3 真实 68 点定位与对齐前后对照":"图3-3 原始与对齐坐标系中的68个实测关键点",
        "图3-4使用相同人脸、相同目标面积观察三种纹理，便于区分颜色变化与面积变化。":"图3-4上排在同一人脸贴敷三种模板，中排按原色放大各模板中央48×48像素。下排显示该局部红通道减去均值后的偏差，三列共用色标。外科模板有横向明暗条带，N95模板从中线向两侧缓慢变暗，布模板只有细小的周期起伏。在112×112的训练输入上，布纹经重采样后较难辨认。",
        "图3-4 50% 档三类程序口罩同图对照":"图3-4 三类程序口罩的50%贴敷效果与原色纹理局部",
        "图3-5展示同一原图的六档结果与实测面积。":"图3-5逐档列出同一底图的目标值和清单中的实际遮挡面积，便于检查覆盖边缘随档位上移的位置。",
        "图3-5 同一底图对应的六档遮挡":"图3-5 同一底图六档遮挡的目标比例与实测比例",
        "图3-6展示真实 checkpoint 对遮挡样本的前向响应。热图是指定层的空间响应或权值投影，模型在若干部位响应较强并不能独立证明该部位贡献了身份判别。":f"图3-6给出种子42的三个模型在同一50%遮挡输入上的响应。在第四残差阶段末块的注意力输出端，对通道取绝对值的均值，保留原生空间网格，以统一线性色标绘制。十字表示各图最大响应的位置，SE、ECA、CBAM的峰值依次为{peak}。这一读数描述该层激活幅度；单幅样本的热区不能说明眼部或口罩区域对身份判别的因果贡献。",
        "图3-6 SE、ECA、CBAM 前向响应":"图3-6 同一输入、同一网络位置下的三种注意力输出响应"}
        changed=set()
        for p in paras:
            nodes=p.xpath(".//w:t",namespaces=N)
            original="".join(n.text or "" for n in nodes)
            for a,b in values.items():
                if a not in original: continue
                # Replace just the text span, preserving markers and run formatting outside it.
                start=original.index(a);end=start+len(a);offset=0
                for node in nodes:
                    t=node.text or "";last=offset+len(t)
                    if offset<end and last>start:
                        node.text=t[:max(0,start-offset)]+(b if offset<=start<last else "")+t[max(0,end-offset):]
                    offset=last
                changed.add(a)
        assert changed==set(values),set(values)-changed
        parts={}
        for num in ("3-3","3-4","3-5","3-6"):
            idx=next(i for i,p in enumerate(paras) if "".join(p.xpath(".//w:t/text()",namespaces=N)).startswith(f"图{num} "))
            drawing=paras[idx-1]
            rid,=drawing.xpath(".//a:blip/@r:embed",namespaces=N)
            path=OUT/"figures"/f"{num}.png"
            parts["word/"+rels[rid]]=path.read_bytes()
            with Image.open(path) as im: w,h=im.size
            extent,=drawing.xpath(".//wp:extent",namespaces=N)
            width=int(extent.get("cx"));height=round(width*h/w)
            for e in drawing.xpath(".//wp:extent|.//a:xfrm/a:ext",namespaces=N):
                e.set("cy",str(height))
        comments=ET.fromstring(zin.read("word/commentsExtended.xml"))
        assert len(comments)==4
        for e in comments:e.set("{"+N["w15"]+"}done","1")
        parts.update({"word/document.xml":xml(doc),"word/commentsExtended.xml":xml(comments)})
        target=OUT/"技术报告_批注修订版.docx"
        with ZipFile(target,"w") as zout:
            for entry in zin.infolist():
                zout.writestr(entry,parts.get(entry.filename,zin.read(entry.filename)))
    with ZipFile(target) as checked:
        assert checked.testzip() is None
        assert all(c.get("{"+N["w15"]+"}done")=="1" for c in ET.fromstring(checked.read("word/commentsExtended.xml")))
    print(target)
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("source",type=Path)
    edit(parser.parse_args().source)
