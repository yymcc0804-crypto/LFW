"""Build equivalent Week 13 Markdown, DOCX and PDF from the audited inputs."""
import csv
import html
import json
import re
import sys
from pathlib import Path
from statistics import mean, stdev

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, KeepTogether, LongTable, PageBreak, Paragraph, SimpleDocTemplate, Spacer, TableStyle
from reportlab.platypus.tableofcontents import TableOfContents
from PIL import Image as PILImage

OUT=Path.cwd()
BASE=OUT / "技术报告"

def blocks(source):
    for block in re.split(r"\n\s*\n",source.strip()):
        for line in block.splitlines() if block.startswith("#") else [block]:
            if re.match(r"^#{1,3} ",line):
                heading,title=line.split(" ",1)
                yield "heading",(len(heading),title)
            elif line.startswith("|"):
                rows=[[v.strip() for v in row.strip().strip("|").split("|")] for row in line.splitlines()]
                yield "table",[rows[0],*rows[2:]]
            elif line.startswith("!["):
                label,path=re.fullmatch(r"!\[(.*)\]\((.*)\)",line).groups()
                yield "figure",(label,OUT/path)
            elif line.startswith("$$"):
                yield "equation",line.splitlines()[1].replace(r"\quad"," ").replace(r"\qquad"," ").replace("^{T}","ᵀ")
            else:
                yield "para",line


def field(p,text,cached=None):
    run=p.add_run()
    begin=OxmlElement("w:fldChar"); begin.set(qn("w:fldCharType"),"begin")
    instr=OxmlElement("w:instrText"); instr.text=text
    run._r.extend([begin,instr])
    if cached is not None:
        sep=OxmlElement("w:fldChar"); sep.set(qn("w:fldCharType"),"separate")
        run._r.append(sep)
        p.add_run(cached)
        run=p.add_run()
    end=OxmlElement("w:fldChar"); end.set(qn("w:fldCharType"),"end")
    run._r.append(end)


def make_docx(source):
    doc=Document()
    sec=doc.sections[0]
    sec.page_height,sec.page_width=Cm(29.7),Cm(21)
    sec.left_margin=sec.right_margin=Cm(2.45)
    sec.top_margin=sec.bottom_margin=Cm(2.35)
    for name in ("Normal","Title","Heading 1","Heading 2","Caption"):
        style=doc.styles[name]
        style.font.name="Times New Roman"
        style.font.color.rgb=RGBColor(0,0,0)
        style._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"),"宋体" if name in ("Normal","Caption") else "黑体")
    normal=doc.styles["Normal"]
    normal.font.size=Pt(11)
    normal.paragraph_format.line_spacing=1.45
    foot=sec.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.CENTER
    field(foot," PAGE ","1")
    update=OxmlElement("w:updateFields"); update.set(qn("w:val"),"true"); doc.settings.element.append(update)
    for kind,value in blocks(source):
        if kind=="heading":
            depth,title=value
            if depth==1:
                doc.add_paragraph(title,"Title").alignment=WD_ALIGN_PARAGRAPH.CENTER
            else:
                doc.add_heading(title,depth-1)
        elif kind=="table":
            grid=doc.add_table(rows=0,cols=len(value[0]));grid.style="Table Grid"
            for i,row in enumerate(value):
                cells=grid.add_row().cells
                for c,v in zip(cells,row,strict=True):
                    c.text=v
                    if i < len(value)-1 and len(value)<=13:
                        c.paragraphs[0].paragraph_format.keep_with_next=True
                    for r in c.paragraphs[0].runs:
                        r.font.size=Pt(9)
                        r.bold=i==0
                if i==0:
                    grid.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
        elif kind=="figure":
            label,path=value
            doc.add_picture(str(path),width=Cm(15.8))
            p=doc.paragraphs[-1];p.alignment=WD_ALIGN_PARAGRAPH.CENTER;p.paragraph_format.keep_with_next=True
            doc.add_paragraph(label,"Caption").alignment=WD_ALIGN_PARAGRAPH.CENTER
        elif kind=="equation":
            doc.add_paragraph(value).alignment=WD_ALIGN_PARAGRAPH.CENTER
        else:
            p=doc.add_paragraph(value)
            if value.startswith("表"):
                p.paragraph_format.keep_with_next=True
            if value=="第13周课程技术报告":
                p.alignment=WD_ALIGN_PARAGRAPH.CENTER
                p=doc.add_paragraph("目录","Title");p.alignment=WD_ALIGN_PARAGRAPH.CENTER
                field(doc.add_paragraph(), r' TOC \o "1-2" \h \z \u ', "在 Word 中更新目录字段以显示页码")
    doc.save(BASE.with_suffix(".docx"))


class NumberedDocument(SimpleDocTemplate):
    def afterFlowable(self,flowable):
        if isinstance(flowable,Paragraph) and flowable.style.name in ("chapter","section"):
            self.notify("TOCEntry",(0 if flowable.style.name=="chapter" else 1,flowable.getPlainText(),self.page))


def make_pdf(source):
    pdfmetrics.registerFont(TTFont("Song",r"C:\Windows\Fonts\STSONG.TTF"))
    pdfmetrics.registerFont(TTFont("Hei",r"C:\Windows\Fonts\simhei.ttf"))
    def pstyle(name,font,size,lead,**opts):
        return ParagraphStyle(name,fontName=font,fontSize=size,leading=lead,wordWrap="CJK",**opts)
    styles={
        "title":pstyle("title","Hei",19,29,alignment=1,spaceAfter=20),
        "chapter":pstyle("chapter","Hei",15,23,spaceBefore=10,spaceAfter=6,keepWithNext=True),
        "section":pstyle("section","Hei",12,18,spaceBefore=8,spaceAfter=4,keepWithNext=True),
        "body":pstyle("body","Song",11,17,spaceAfter=7,splitLongWords=True),
        "caption":pstyle("caption","Hei",9,13,alignment=1,spaceBefore=5,spaceAfter=6),
        "cell":pstyle("cell","Song",8.8,12),
    }
    substitutions={ "₂": "<sub>2</sub>", "²": "<super>2</super>",
                    "ᵀ": "<super>T</super>", "−": "-", "̂": "" }
    items=[]
    for kind,value in blocks(source):
        if kind=="heading":
            depth,title=value
            items.append(Paragraph(html.escape(title),styles[{1:"title",2:"chapter",3:"section"}[depth]]))
        elif kind=="table":
            cells=[[Paragraph(html.escape(v),styles["cell"]) for v in row] for row in value]
            t=LongTable(cells,colWidths=[445/len(value[0])]*len(value[0]),repeatRows=1)
            t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e9eef3")),
                                   ("GRID",(0,0),(-1,-1),.35,colors.HexColor("#9da9b6")),
                                   ("VALIGN",(0,0),(-1,-1),"MIDDLE")]))
            items.extend([t,Spacer(1,7)])
        elif kind=="figure":
            label,path=value
            with PILImage.open(path) as img: w,h=img.size
            width=min(445,300*w/h)
            items.append(KeepTogether([Image(str(path),width=width,height=width*h/w),
                                       Paragraph(html.escape(label),styles["caption"])]))
        else:
            style=styles["caption"] if kind=="equation" or value.startswith("表") else styles["body"]
            markup=html.escape(value).replace("\n","<br/>")
            for character,replacement in substitutions.items():
                markup=markup.replace(character,replacement)
            markup=re.sub(r"_\{([A-Za-z]+)\}", r"<sub>\1</sub>", markup)
            p=Paragraph(markup,style)
            if value.startswith("表"): p.keepWithNext=True
            items.append(p)
            if value=="第13周课程技术报告":
                toc=TableOfContents()
                toc.levelStyles=[pstyle("toc0","Hei",11,16),pstyle("toc1","Song",9,13,leftIndent=16)]
                items.extend([Spacer(1,12),Paragraph("目录",styles["title"]),toc,PageBreak()])
    def page(canvas,_doc):
        canvas.setFont("Song",10)
        canvas.drawCentredString(A4[0]/2,30,str(canvas.getPageNumber()))
    doc=NumberedDocument(str(BASE.with_suffix(".pdf")),pagesize=A4,leftMargin=67,rightMargin=67,
                         topMargin=58,bottomMargin=55,title="口罩遮挡条件下的人脸识别与恢复联合方法研究")
    doc.multiBuild(items,onFirstPage=page,onLaterPages=page)


