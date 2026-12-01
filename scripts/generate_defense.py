"""Build the local, editable 10-minute defense deck from the verified report tables."""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches,Pt

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"reports/rectified_final"
AN=ROOT/"outputs/rectified/analysis"
def main():
    paired=pd.read_csv(AN/"paired.csv")
    q=pd.read_csv(AN/"restoration.csv")
    attr=pd.read_csv(AN/"attributes.csv")
    v=pd.read_csv(AN/"verification.csv")
    assert len(v[["group","seed"]].drop_duplicates())==33
    sel=paired.query("group=='E' and reference=='A' and ratio==.5").set_index("metric")
    tar=sel.loc["tar_at_far_roc_interpolated"];eer=sel.loc["eer"]
    q=q.query("group=='E' and ratio==.5").groupby("view").mean(numeric_only=True)
    a=attr[attr.group=="E"].macro_f1.mean()
    out=Presentation();out.slide_width=Inches(13.333);out.slide_height=Inches(7.5)
    navy=RGBColor.from_string("17334D")
    def box(slide,x,y,w,h,txt,size,bold=False,color=navy):
        shape=slide.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h))
        frame=shape.text_frame;frame.word_wrap=True
        for i,line in enumerate(txt.split("\n")):
            p=frame.paragraphs[0] if i==0 else frame.add_paragraph();p.text=line
            p.space_after=Pt(10)
            for r in p.runs:r.font.name="Microsoft YaHei";r.font.size=Pt(size);r.font.bold=bold;r.font.color.rgb=color
    def page(title,subtitle,file,items,ref,notes):
        slide=out.slides.add_slide(out.slide_layouts[6])
        box(slide,.52,.30,12.35,.70,title,27,True)
        box(slide,.55,1.11,12.2,.55,subtitle,16,False)
        path=OUT/"图表"/file
        with Image.open(path) as image:ratio=image.width/image.height
        w=min(7.35,4.55*ratio);h=w/ratio
        slide.shapes.add_picture(str(path),Inches(.55+(7.35-w)/2),Inches(1.80+(4.55-h)/2),Inches(w),Inches(h))
        box(slide,8.22,1.85,4.48,4.65,"\n".join(items),20)
        box(slide,.55,6.85,12.1,.42,ref,12,color=RGBColor.from_string("536673"))
        slide.notes_slide.notes_text_frame.text=notes
    slide=out.slides.add_slide(out.slide_layouts[6])
    box(slide,.9,1.45,11.6,1.55,"口罩遮挡条件下的人脸识别\n与恢复联合方法研究",32,True)
    box(slide,.95,3.5,11.3,1.4,"当下半脸被遮住，像素恢复能否帮助验证同一人？\nA07 课题答辩　｜　10 分钟",20)
    slide.notes_slide.notes_text_frame.text="0:00–0:45。从登记照清晰、探测照戴口罩的验证问题切入。说明恢复后的下半脸是模型推断。"
    page("六档遮挡在同一底图上控制覆盖面积","身份先划分，派生图继承底图索引。","3-5.png",["12,536 张完整底图","62,680 对非零遮挡图","面积最大偏差 0.133 个百分点"],"实验来源：outputs/paired/coverage_summary.json、逐图配对清单","0:45–1:45。说明未通过定位的693张原图及误差的分母。")
    page("恢复、身份与属性使用明确的输入路径","参考侧始终使用干净图，恢复器测试时只接收RGB。","联合结构.png",["带跳跃连接的解码器预测颜色与混合掩模","身份损失经恢复输出回传","原始探测嵌入预测四类属性"],"方法：src/models.py、src/reconstruction.py；ArcFace [1]、ResNet [3]","1:45–3:00。结合图说明四项损失、掩模训练监督，以及不同组仅更换指定模块。")
    page("同一误报目标需要区分两种测试读数","每个模型在50%验证档选阈值，再对全量测试身份计算六档指标。","低误报ROC.png",["固定阈值给出实际FAR和TAR","测试ROC插值比较共同FAR","每档 3,620 个正对、564,025 个负对"],"实验来源：逐种子验证分数、测试ROC和verification.csv","3:00–4:00。说明已知身份分类和未见身份验证的区别，解释为什么普通准确率高。")
    page(f"50%档的插值TAR变化为 {tar.difference_pp:+.3f} 个百分点","曲线展示三个独立训练种子的均值和样本标准差。","ROC插值TAR.png",[f"主指标要求 +6 个百分点",f"配对 p = {tar.p:.4f}",f"EER变化 {eer.difference_pp:+.3f} 个百分点"],"实验来源：analysis/paired.csv、verification.csv","4:00–5:10。读出配对区间，分别解释TAR和EER的验收，指出三个种子的功效限制。")
    page("像素保真与身份保持需要分别测量","同一输入和参考目标，比较遮挡输入与恢复输出。","恢复质量.png",[f"50%档输出PSNR {q.loc['output','psnr_db']:.2f} dB",f"SSIM {q.loc['input','ssim']:.3f} → {q.loc['output','ssim']:.3f}",f"四类属性 Macro-F1 {a:.3f}"],"实验来源：analysis/restoration.csv、attributes.csv","5:10–6:15。分辨全图指标、遮挡范围和身份相似度。属性结果只对应程序模板。")
    page("五组单因素去除检验各模块的贡献","去属性实验与D完全等价，复用D的三个独立训练记录。","消融与种子.png",["每个点是一次训练","固定划分、批量与训练轮数","与 E 配对后比较差值"],"实验来源：analysis/paired.csv、验证消融源表","6:15–7:25。指出最不稳定的组，区别点估计和有统计支持的证据。")
    page("最不利的恢复样本揭示身份偏移","按测试样本的身份余弦变化排序，显示20%、50%、80%三档。","恢复与身份偏移.png",["原始裁剪与对齐目标分列","亮残差表示像素误差较大","案例展示风险，频率须用全量样本估计"],"实验来源：E_42正式检查点、逐图质量表与原始LFW裁剪","7:25–8:40。指认一幅失败例，解释生成细节不能视为被遮住部位的观测。")
    page("验收结论限定于身份隔离的合成测试","核心结论使用验证校准、独立测试和三种子配对检验。","EER.png",[f"TAR目标{'达到' if tar.difference_pp>=6 else '未达到'}",f"EER目标{'达到' if -eer.difference_pp>=3 else '未达到'}","MLFW子集仅12个负对；MFR2缺失"],"依据：正式技术报告第五至八章；完整文献与公开DOI见报告文后","8:40–9:45。重述可支持的结论，说明未测边界及真实数据检验所需要的独立身份。")
    slide=out.slides.add_slide(out.slide_layouts[6]);box(slide,.6,.5,12,1,"主要参考文献与复现材料",26,True)
    box(slide,.7,1.65,11.8,4.7,"[1] Deng et al. ArcFace. CVPR, 2019.\n[3] He et al. Deep Residual Learning for Image Recognition. CVPR, 2016.\n[9] Li et al. Recovery-Based Occluded Face Recognition by Identity-Guided Inpainting. Sensors, 2024.\n\n完整原始分数、独立检验与图表数据见本地 outputs/rectified。",18)
    slide.notes_slide.notes_text_frame.text="9:45–10:00。提供复现入口，答疑时返回前一页结论。"
    out.save(OUT/"A07_十分钟答辩.pptx")
    shutil.copyfile(ROOT/"configs/demo.md",OUT/"五分钟项目演示脚本.md")
if __name__=="__main__":main()
