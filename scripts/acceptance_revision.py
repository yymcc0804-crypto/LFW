"""Generate an acceptance ledger after checking files, raw scores and claim sources."""
import json
import re
import subprocess
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from pypdf import PdfReader
from pptx import Presentation
from docx import Document

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/rectified_final"
AN=ROOT/"outputs/rectified/analysis"
TITLE="口罩遮挡条件下的人脸识别与恢复联合方法研究"
def git(*args):
    return subprocess.check_output(["git","-c","safe.directory="+ROOT.as_posix(),*args],cwd=ROOT,text=True,encoding="utf-8").strip()
def main():
    md=(OUT/(TITLE+".md")).read_text(encoding="utf-8")
    word=Document(OUT/(TITLE+".docx"))
    pdf=PdfReader(OUT/(TITLE+".pdf"))
    expected=json.loads((OUT/"report_checks.json").read_text())
    assert len(word.inline_shapes)==expected["figures"]
    assert len([p for p in word.paragraphs if re.fullmatch(r"第[一二三四五六七八]章 [^\t]+",p.text.strip())])==8
    assert len(Presentation(OUT/"A07_十分钟答辩.pptx").slides)==10
    assert len(pdf.pages)>8 and all(page.extract_text().strip() for page in pdf.pages)
    assert "TODO" not in md and "{{" not in md
    from generate_thesis import proposal_references
    assert all(r in md for r in proposal_references())
    check=pd.read_csv(OUT/"checkpoint核验.csv");assert len(check)==33
    v=pd.read_csv(AN/"verification.csv");ab=pd.read_csv(AN/"paired.csv")
    q=pd.read_csv(AN/"restoration.csv");at=pd.read_csv(AN/"attributes.csv")
    ef=pd.read_csv(AN/"efficiency.csv")
    assert len(v.groupby(["group","seed"]))==33
    tar="tar_at_far_roc_interpolated"
    pick=ab[(ab.group=="E")&(ab.reference=="A")&(ab.ratio==.5)].set_index("metric")
    e=v[(v.group=="E")&(v["mode"]=="restored")];a=v[(v.group=="A")&(v["mode"]=="raw")]
    retention=100*e[e.ratio==0].accuracy.mean()/a[a.ratio==0].accuracy.mean()
    remote=git("remote","-v")
    largest=ef.training_peak_mib.max()
    summ=expected
    txt=f"""# A07 项目验收记录

| 验收项 | 实测与证据 |
| --- | --- |
| 正式运行 | 11个不同处理条件 × 3个种子，共{len(check)}份已校验检查点。去属性与D相同。每次20轮，全量测试六档。 |
| 统计重复 | 42、2024、777；训练权重SHA-256及指标摘要见 checkpoint核验.csv。 |
| 50%档主指标 | E减A的ROC插值TAR为{pick.loc[tar,'difference_pp']:+.4f}个百分点，双侧p={pick.loc[tar,'p']:.5f}，目标+6个百分点。 |
| 50%档副指标 | E减A的EER为{pick.loc['eer','difference_pp']:+.4f}个百分点，p={pick.loc['eer','p']:.5f}，目标−3个百分点。 |
| 无遮挡保持率 | E/A准确率×100%={retention:.3f}%，开题要求99%。配套低FAR结果见表5-3。 |
| 四类属性 | E组三种子Macro-F1={at[at.group=='E'].macro_f1.mean():.4f}；逐类指标与混淆计数在attributes.csv。 |
| 图像恢复 | restoration.csv共有{len(q)}条按视图、种子和遮挡归档的记录；原图与恢复结果见图7-1，原始记录含逐图余弦变化。 |
| 计算开销 | 总训练轮次实测时间（含轮末验证，不含评估及I/O）{ef.training_seconds.sum()/3600:.2f}小时，全组最高训练分配显存{largest:.1f} MiB。 |
| 文档结构 | 8章、{summ['body_han']}个正文汉字、24条原序及追加文献、{len(word.inline_shapes)}幅图；PDF为{len(pdf.pages)}页。 |
| 演示 | 本目录5分钟演示脚本，10页答辩PPT含逐页讲解时间。 |
| 范围限制 | 无MFR2；MLFW仅80正对与12负对。无额外LPIPS权重，未测LPIPS。ResNet-50与一致性权重扫描按历史协议单列。 |

## 数据与代码

报告中的验证、恢复、属性、消融及任务梯度结论分别对应 outputs/rectified/analysis 下的 verification.csv、restoration.csv、attributes.csv、paired.csv 与 figures/gradient_cosine.csv。训练参数、依赖、数据来源与可复现入口见根目录 README.md 和 configs/experiment.yaml。

本机工作版本 {git('rev-parse','HEAD')}，备份标签 pre-rectification。远程配置状态为“{'已配置，推送仍以远端校验记录为准' if remote else '未配置'}”。原始人脸图、逐人索引、训练权重及任何含人脸的演示与报告仅保存在本地。
"""
    (OUT/"最终验收报告.md").write_text(txt,encoding="utf-8")
    print("Accepted local deliverables",len(check),len(pdf.pages),len(word.inline_shapes))
if __name__=="__main__":
    import sys
    sys.path.insert(0,str(ROOT))
    main()
