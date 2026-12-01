"""Write the eight-chapter report using only completed experiments and local evidence."""
import csv
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from generate_thesis import proposal_references
OLD=ROOT/"reports/week13_final"
AN=ROOT/"outputs/rectified/analysis"
OUT=ROOT/"reports/rectified_final"
TITLE="口罩遮挡条件下的人脸识别与恢复联合方法研究"
def load(path):return json.loads(path.read_text(encoding="utf-8"))
def mdtable(cols,rows):
    return "\n".join("| "+" | ".join(str(item) for item in row)+" |" for row in [cols,["---"]*len(cols),*rows])
def main():
    v=pd.read_csv(AN/"verification.csv")
    assert len(v[["group","seed"]].drop_duplicates())==33 and set(v.seed)=={42,2024,777}
    rawgroups=["A","B","C","SE","CBAM","no_restore"]
    active=v[((v.group.isin(rawgroups))&(v["mode"]=="raw"))|((~v.group.isin(rawgroups))&(v["mode"]=="restored"))]
    assert len(active)==33*6
    q=pd.read_csv(AN/"restoration.csv");at=pd.read_csv(AN/"attributes.csv");ef=pd.read_csv(AN/"efficiency.csv")
    tests=pd.read_csv(AN/"paired.csv");ci=pd.read_csv(AN/"intervals.csv")
    old=(ROOT/"configs/report_background.md").read_text(encoding="utf-8")
    bibliography=load(ROOT/"audit/references/verified.json")
    refs=proposal_references()
    assert len(refs)==16
    for r in bibliography[16:]:
        assert r["similarity"]>=.97 and r["doi"]
        author=", ".join(r["authors"][:3])+(", et al." if len(r["authors"])>3 else ".")
        typ="J" if r["number"]==20 else ("EB/OL" if r["number"]==18 else "C")
        venue=r["venue"][-1];loc=str(r["year"])+(", "+r["volume"] if r["volume"] else "")+("("+r["issue"]+")" if r["issue"] else "")
        refs.append(f"[{r['number']}] {author} {r['title']}[{typ}]. {venue}, {loc}: {r['pages']}. DOI: {r['doi']}.")
    OUT.mkdir(exist_ok=True,parents=True);figs=OUT/"图表";figs.mkdir(exist_ok=True)
    parts=["# "+TITLE,"第13周课程技术报告","## 摘要"]
    def par(text):parts.append(text)
    def sec(i,title):par("### "+i+" "+title)
    def chapter(num,title):par("## "+num+" "+title)
    def fig(path,caption):
        shutil.copyfile(path,figs/path.name);par(f"![{caption}](图表/{path.name})")
    def oldpara(num):
        return re.search(r"^### "+re.escape(num)+r" [^\n]+\n\n([^\n]+)",old,flags=re.M)[1]
    def sub(g,r=.5):return active[(active.group==g)&(active.ratio==r)]
    def mean(g,f,r=.5):return sub(g,r)[f].mean()
    tar="tar_at_far_roc_interpolated";fixed="tar_at_calibrated_threshold";far="far_at_calibrated_threshold"
    def test(g,ref,f):return tests[(tests.group==g)&(tests.reference==ref)&(tests.ratio==.5)&(tests.metric==f)].iloc[0]
    dt=test("E","A",tar);de=test("E","A","eer")
    retention=100*mean("E","accuracy",0)/mean("A","accuracy",0)
    def fmt(g,f,r=.5):
        a=sub(g,r)[f]*100
        return f"{a.mean():.3f} ± {a.std():.3f}"
    def goal(v):return "达到" if v else "未达到"
    par(f"本研究在身份隔离的 LFW 配对数据上比较直接验证、跨遮挡表示学习及图像恢复。对12,536张底图生成62,680对非零遮挡样本，比较三种注意力和轻量恢复解码器，另以共享编码器预测四类佩戴属性。各组在六档遮挡、三个独立训练种子下评估。50%遮挡处，联合模型相对直接输入基线的测试ROC插值TAR变化为{dt.difference_pp:+.3f}个百分点，EER变化为{de.difference_pp:+.3f}个百分点。普通准确率的无遮挡保持率为{retention:.2f}%。全文同时报告实际阈值、恢复前后验证差异、像素质量及身份偏移。")
    par("关键词　人脸验证；口罩遮挡；身份保持；图像恢复；多任务学习")
    chapter("第一章","绪论")
    for n,title in [("1.1","研究背景与意义"),("1.2","遮挡造成的观测缺失"),("1.3","双图验证的应用条件"),("1.4","研究目标与验收条件")]:sec(n,title);par(oldpara(n))
    sec("1.5","研究问题与对照")
    par("课题把一张无遮挡证件照作为参考，把另一张可能戴口罩的人脸作为探测。实验分别询问三个问题：在严格低误报率下能否认出同一人，重建能否降低遮挡引起的表征偏移，以及属性标签能否帮助识别网络区分材料与身份信息。将这三个问题合并到一个判决数字，会掩盖模型在不同任务之间的取舍。本文将每个问题与独立输出相连，并在相同身份和配对索引上比较恢复前后的结果。")
    chapter("第二章","问题形式化与相关工作综述")
    for n,title in [("2.1","双图验证与阈值判决"),("2.2","有效面部支撑和实际覆盖"),("2.3","角度表示与训练身份"),("2.4","遮挡识别与恢复"),("2.5","注意力重标定")]:sec(n,title);par(oldpara(n))
    sec("2.6","身份约束与条件恢复")
    par("补全模型面对的是同一张可见区域对应多种合理下半脸的逆问题。[9]把身份信息用于遮挡恢复，[13]结合去遮挡与特征过滤，提示联合方法应同时在图像域和验证域检查。PhotoMaker[17]与InstantID[18]说明外部参考可以提供身份条件；Arc2Face[19]与ConsistentID[20]分别利用人脸嵌入和局部条件约束生成。它们的任务包含合成新外观，与同一人的另一张真实照片做低误报验证仍需专门的配对协议。")
    par("PuLID[21]使用对比对齐控制身份，Face Adapter[22]分别处理身份和属性。二者提示属性信息可作为训练信号，但属性标签稳定并不足以保证身份区分度。通用图像恢复研究[23]关注视觉质量，在人脸数据上还需追踪恢复后分数向哪一种身份移动。大规模生成脸基准[24]考察合成分布的系统偏差，与本实验只有三种程序口罩的覆盖范围有关。本文采用的身份保持检验使用同一冻结检查点与完整测试集合；上述文献中的生成结果均未当作本文实验样本。")
    chapter("第三章","数据集构建与预处理")
    sec("3.1","来源、划分与清洗")
    par("数据索引保留来源包、原始成员名、底图编号、身份、划分和像素摘要。先对身份分组，再生成派生图；全部子图继承底图划分。审计分别对身份字符串、底图键和原始像素散列检查跨集合计数，三种检查均为零。关键点处理尝试13,229张，693张未通过单脸或定位条件，有效底图均恰好包含六个视图。该筛选可能保留较容易检测的正脸，后续结论限定到这个可检测子集。")
    index=load(ROOT/"outputs/rectified/cache/index.json")["records"]
    ss=pd.DataFrame(index).groupby("split").agg(images=("key","size"),identities=("identity","nunique"))
    par("表3-1　完整六档交集中的样本规模（来源：逐底图数据索引）")
    par(mdtable(["划分","底图","身份","非零遮挡配对"],[[k,r.images,r.identities,5*r.images] for k,r in ss.iterrows()]))
    sec("3.2","关键点、对齐与遮挡面积")
    par("dlib以两眼关键点质心建立对齐基准。两眼中点变换到112×112输出的水平中线、约37%高度处，两眼中心距控制在图宽的34%。检测器返回的68个坐标与原图接受相同的仿射变换；下颌点和上推眉点近似定义脸部多边形，再与有效原图像素支持求交。图3-1分色标出下颌、眉、鼻、眼和唇，以相同编号表示变换前后的同一关键点。边缘存在补边时，实际遮挡面积的分母随有效区域变化。")
    for num,cap in [("3-3","图3-1 关键点在原始与对齐坐标中的位置"),("3-4","图3-2 相同面积下的三类材料、原色局部与红通道偏差"),("3-5","图3-3 同一底图六档遮挡与实测比例")]:fig(ROOT/f"reports/review_revision/figures/{num}.png",cap)
    par("图3-2的三列分别采用外科条带、N95缓慢折面和布料周期纹理。中排按原色放大中央48×48像素，下排使用共同的红通道偏差色标，给出纹理强弱的可复核读数。图3-3保持同一底图，只显示六种面积条件；类型随清单中的确定性规则变化。面积审计以有效区域内非零透明度像素计数，最大绝对偏差0.133个百分点，低于3个百分点。这个结果提供几何精度证据，人工佩戴的褶皱、耳带、阴影与姿态仍会带来域差异。")
    fig(AN/"figures/面积误差.png","图3-4 非零遮挡配对的实际面积误差分布")
    fig(AN/"figures/划分规模.png","图3-5 各身份划分的完整底图和身份数")
    chapter("第四章","人脸识别与图像恢复联合模型")
    sec("4.1","恢复路径与测试输入")
    par("图4-1中的恢复器先以两次卷积编码局部纹理，再经两级下采样形成三个尺度。浅层的十二通道保留眼和口罩边缘，中间层二十四通道，瓶颈三十二通道。解码端逐级上采样，并拼接同尺度编码特征。最后的四通道卷积产生三通道候选颜色和一个像素级混合系数。候选颜色与输入按该系数逐像素相加，得到与输入尺寸一致的彩色恢复图。网络可以在可见区域保留输入，也可以在遮挡区域使用预测颜色；对二者之间的取舍由监督信号决定。")
    fig(AN/"figures/联合结构.png","图4-1 恢复、识别和属性分支的连接")
    par("训练时将遮挡图与对应干净PNG逐像素比较，任一颜色通道发生变化即标为可观测的修改区域。它近似生成掩模，颜色恰好相等的合成像素可能漏标。该掩模只参与损失权重和混合门监督，从未作为测试时模型输入。对外部照片执行恢复只需RGB图像。模型因此不能通过读取干净目标的像素差来决定推理掩模。开题中的非零透明度仍作为几何面积定义，训练监督代理与面积统计分别保存。")
    sec("4.2","共享表示与四项损失")
    par("识别编码器由ResNet-18、四个阶段末块的可选注意力和512维归一化输出构成。无恢复组编码遮挡图；有恢复组编码恢复图。所有验证的注册侧都编码干净参考图。属性头从原始遮挡观测的同一编码器取得嵌入，线性预测无遮挡、外科、N95和布料；保留这一路输入使预测可利用可观测的材料信息。对有恢复的模型额外计算未经过解码器的探测得分，可以在相同权重内检查恢复前后身份保持。")
    par("总目标由身份角度间隔交叉熵、重建项、跨视图对比项及属性交叉熵组成。启用时权重依次为1、1、0.1和1。ArcFace使用角度间隔0.5、尺度64。重建损失按样本将修改像素的绝对误差赋四倍权，再除以该图总像素权重，对三通道和批次取均值；其余两个分量为一减结构相似度，以及权重0.1的掩模二元交叉熵。结构相似度按有效七像素方窗、单位动态范围计算。消融结构项时仅移除结构损失，保留像素项和掩模监督。")
    par("对比损失在批内所有干净和探测嵌入之间求余弦距离。同身份对的平方距离与异身份对在单位间隔内的平方不足量分别按有效对数归一化。干净编码和恢复编码均参与梯度更新。身份与跨视图项通过恢复图回传至解码器，像素项直接作用于解码器，属性梯度作用于原始输入路径的共享编码器和分类头。梯度检查以实际反向传播确认每个已启用模块出现非零梯度，后文再检查任务梯度是否一致。")
    sec("4.3","开题与整改实验编号")
    par("开题原组别和整改组别采用两个独立命名范围。原D为CBAM，原E采用验证选定的注意力与一致性；其历史分数均可由原始NPZ复算。以下无特别说明的字母均指整改实验：A只以干净图训练，B使用六档轮换训练，C在B上加入ECA，D在C上加入恢复和一致性，E在D上启用属性分类。SE与CBAM分别在B上替换对应注意力，验证主干、配对和阈值协议相同。辨析C至D的变化还需要单因素消融，不能把这一组间差值全部归因于图像恢复。")
    chapter("第五章","实验设置与结果分析")
    sec("5.1","训练预算与验证协议")
    par("各组固定种子42、2024、777，从独立随机初始化开始。单卡RTX 3060 Laptop GPU执行混合精度更新，有效批量32，动量随机梯度下降的初始及固定学习率为0.03，训练20轮。每轮访问训练集全部合格底图一次，按底图顺序、模型种子和轮次循环选择六种视图，使同一底图在六轮内遍历六档。为保持最后一批的有效批量，用已打乱序列的前缀补齐，并在日志记录实际处理数。各组更新次数一致，防止合成视图更多的组仅因更新次数较多而占优。历史管线逐轮遍历全部非零视图，不能直接把两代训练成绩合并为种子重复。")
    par("验证阶段将不同底图按固定排序组成所有上三角配对，以靠前者作干净参考。测试每档含3,620个同身份对和564,025个异身份对，最小可分辨经验误接受率约0.00000177。每个模型、每种探测路径均以50%验证档拟合满足目标FAR的阈值，用该阈值计算六档测试的实际FAR、TAR及混淆计数。另在完整测试ROC上对目标误接受率进行分段线性插值；该读数不参与训练、阈值或检查点选择。EER由错误接受率与错误拒绝率交叉位置插值得到。重复单位为模型训练种子。")
    par("表5-1　50%档实际工作点与描述性ROC指标（三种子均值±样本标准差，%）")
    par(mdtable(["组","固定TAR","实际FAR","ROC插值TAR","EER"],[[g,*[fmt(g,f) for f in (fixed,far,tar,"eer")]] for g in ["A","B","C","D","E","SE","CBAM"]]))
    par("表5-2　完整模型50%档独立校准记录（阈值为余弦分数，接受率为%）")
    par(mdtable(["种子","验证阈值","实际FAR","固定TAR","ROC插值TAR"],[[int(r.seed),f"{r.threshold:.7f}",*[f"{100*r[f]:.4f}" for f in (far,fixed,tar)]] for _,r in sub("E").iterrows()]))
    sec("5.2","面积响应与保持率")
    par(f"表5-1中，E相对A的测试ROC插值TAR变化为{dt.difference_pp:+.3f}个百分点，配对95%区间为[{dt.ci_low_pp:.3f}, {dt.ci_high_pp:.3f}]个百分点，双侧p={dt.p:.4f}。EER变化为{de.difference_pp:+.3f}个百分点，p={de.p:.4f}。主指标{goal(dt.difference_pp>=6)}6个百分点目标，副指标{goal(de.difference_pp<=-3)}降低3个百分点目标。实际校准阈值下的TAR变化另为{100*(mean('E',fixed)-mean('A',fixed)):+.3f}个百分点。三种子的结果反映初始化和样本顺序波动，区间不能解释为新用户或新场景的覆盖概率。")
    for name,label in [("低误报ROC","图5-1 50%档测试ROC，种子42"),("ROC插值TAR","图5-2 六档测试ROC插值TAR"),("EER","图5-3 遮挡与等错误率"),("验证准确率","图5-4 遮挡与固定阈值验证准确率")]:fig(AN/f"figures/{name}.png",label)
    entries=[]
    for r in sorted(active.ratio.unique()):
        entries.append([f"{r:.0%}",*[f"{100*mean(g,f,r):.3f}" for f in (tar,"eer","accuracy") for g in ("A","E")]])
    par("表5-3　六档测试的种子均值（%，A/E按列对照）")
    par(mdtable(["遮挡","A TAR","E TAR","A EER","E EER","A 准确率","E 准确率"],entries))
    a=[mean("E","accuracy",r) for r in sorted(active.ratio.unique())]
    cliff=next((r for i,r in enumerate(sorted(active.ratio.unique())) if a[i]<.8 and any(z>=.9 for z in a[:i])),None)
    par(f"表5-3和图5-2至图5-4采用同一测试对和同一组模型。无遮挡准确率保持率按完整模型除以直接输入基线计算，结果为{retention:.3f}%，{goal(retention>=99)}99%目标。同期A、E的无遮挡ROC插值TAR分别为{100*mean('A',tar,0):.3f}%和{100*mean('E',tar,0):.3f}%，EER分别为{100*mean('A','eer',0):.3f}%和{100*mean('E','eer',0):.3f}%。"+"六档均值中"+("没有观测到准确率由至少90%跌破80%的开题骤降点。" if cliff is None else f"在{cliff:.0%}首次符合开题骤降定义。")+"分段拟合的斜率变化与这个操作性定义应分别解释；接近全拒绝也能得到很高的普通准确率，因此不得由一条平坦曲线认定遮挡无影响。")
    par("表5-4　完整模型50%档的补充验证指标（%）")
    par(mdtable(["ROC-AUC","准确率","精确率","召回率","F1","平衡准确率"],[[fmt("E",f) for f in ("auc","accuracy","precision","recall","f1","balanced_accuracy")]]))
    sec("5.3","恢复质量与属性分类")
    qual=q[(q.group=="E")&(q["view"]=="output")].groupby("ratio").mean(numeric_only=True)
    par("表5-5　按档位先合并像素均方误差算PSNR，再对种子取均值")
    par(mdtable(["遮挡","PSNR/dB","SSIM","恢复与干净余弦","恢复与遮挡余弦"],[[f"{r:.0%}",*[f"{x[f]:.4f}" for f in ("psnr_db","ssim","cos_clean","cos_raw")]] for r,x in qual.iterrows()]))
    fig(AN/"figures/恢复质量.png","图5-5 按面积比较原始遮挡输入与恢复输出")
    fig(AN/"figures/六档恢复示例.png","图5-5a 固定随机样本在六档遮挡下的恢复预测及配对目标")
    aa=at[at.group=="E"].groupby("category").mean(numeric_only=True)
    par(f"表5-5与图5-5中，各样本的输出尺寸与对齐目标相同，SSIM与余弦均先按图像再按种子平均。无遮挡输入自身作为参考时均方误差为零，其PSNR为正无穷，曲线仅绘有限值。四类属性的宏平均F1为{aa.macro_f1.mean():.4f}。图5-6将三个种子的混淆计数相加，颜色按真实类内比例标度。相同图像在图中有三次模型预测，不能据此把样本量当作三个独立受试人群。")
    par(mdtable(["真实类","精确率","召回率／类内准确率"],[[k,f"{r.precision:.4f}",f"{r.recall:.4f}"] for k,r in aa.iterrows()]))
    fig(AN/"figures/属性混淆矩阵.png","图5-6 四类口罩属性的测试混淆矩阵")
    chapter("第六章","消融实验与讨论")
    sec("6.1","单因素去除与资源开销")
    par("以E组为共同起点，逐项移除注意力、恢复器、跨视图对比、属性头或结构相似性损失。去属性组与D的网络、输入和损失完全相同，因此使用D的三个独立训练记录；再训练同一组不能新增一种处理条件。去恢复组把原始遮挡图编码为探测嵌入；去结构项保留重建输出和其余损失。每个差值使用同种子模型配对计算，跨不同训练初始化或测试样本直接比较容易夸大不确定性估计的精度。")
    par("表6-1　完整模型减去单因素消融组的差值（50%档，百分点）")
    par(mdtable(["移除项","插值TAR差","TAR的p值","EER差"],[[label,f"{test('E',g,tar).difference_pp:+.3f}",f"{test('E',g,tar).p:.4f}",f"{test('E',g,'eer').difference_pp:+.3f}"] for label,g in [("注意力","no_attention"),("恢复","no_restore"),("一致性","no_cons"),("属性","D"),("结构项","no_ssim")]]))
    for name,label in [("消融与种子","图6-1 消融组三个训练种子的EER"),("训练损失","图6-2 身份训练和辅助损失的演化"),("验证任务曲线","图6-3 固定验证档的像素、身份和属性诊断"),("效率","图6-4 推理参数量与单图延时")]:fig(AN/f"figures/{name}.png",label)
    eff=ef.groupby("group").mean(numeric_only=True)
    par("表6-2　相同GPU上的部署与训练开销（三种子均值）")
    par(mdtable(["组","参数/M","GFLOPs","单图/ms","训练峰值/MiB","训练/h"],[[g,f"{r.parameters/1e6:.3f}",f"{r.flops_conv_linear/1e9:.3f}",f"{r.inference_ms:.3f}",f"{r.training_peak_mib:.1f}",f"{r.training_seconds/3600:.3f}"] for g,r in eff.iterrows()]))
    par("推理计时预热20次，以单张112×112输入执行100次同步前向，不含文件读取、对齐和人脸检测。卷积和线性层按每次乘加两个浮点运算估算；归一化、插值和其他逐点运算未计入此估计。有属性的模型同时使用原始探测和恢复探测，参数可共享但两次前向的运算不能只算一次。训练耗时为各轮实测训练和轮末验证时间之和，断点序列化、独立测试和队列等待另计。")
    sec("6.2","区分层响应与身份判断")
    fig(ROOT/"reports/review_revision/figures/3-6.png","图6-5 历史注意力模型在同一验证输入上的末层响应")
    fig(AN/"figures/整改注意力响应.png","图6-6 整改SE、ECA、CBAM模型在同一测试图上的响应")
    par("图6-5保留开题对照中三个历史检查点的诊断。统一层位置和色标后，SE、ECA和CBAM的通道平均绝对响应峰值分别为0.086、0.209和0.129。图6-6对本次整改训练的三个正式模型进行相同层位的测量，采用固定随机底图。每幅图的组间色标一致，单一样例用于定位响应峰。比较注意力的定量证据来自表5-1中相同训练预算的B、C、SE及CBAM四组。原开题的ResNet-50和三个一致性权重另有历史记录，整改训练仅在统一的新任务目标下更换指定因素。")
    chapter("第七章","负结果分析")
    sec("7.1","身份偏移与恢复前后的工作点")
    fail=pd.read_csv(AN/"figures/恢复与身份偏移.csv")
    ev=v[(v.group=="E")&(v.ratio==.5)].groupby("mode").mean(numeric_only=True)
    par(f"在相同E组权重内，50%档由原始探测切换为恢复探测后，测试ROC插值TAR变化{100*(ev.loc['restored',tar]-ev.loc['raw',tar]):+.3f}个百分点，EER变化{100*(ev.loc['restored','eer']-ev.loc['raw','eer']):+.3f}个百分点。两条路径用各自的验证分数校准后分别固定；测试ROC比较则显式控制相同误接受率。恢复改变身份得分的方向与像素回归误差可以不同。对输入扰动更平滑的输出，也可能抹去区分两个人的细节。")
    fig(AN/"figures/恢复与身份偏移.png","图7-1 各档身份相似度变化最不利样例及残差（E，种子42）")
    par("图7-1按恢复后与干净目标的余弦减去恢复前余弦，将测试底图逐档排序，展示20%、50%、80%处变化最小的样本。三档差值依次为"+"、".join(f"{x:+.4f}" for x in fail.difference)+"。第一列是原始裁剪，第二列是实际遮挡输入，第三列是网络推断，第四列是同源对齐目标，最后一列给出各通道平均绝对残差。选例规则偏向最不利结果，不能用这三张图估算发生频率。高遮挡使鼻唇与下颌纹理无法直接观测，对这些部位的输出应解释为条件估计。")
    fig(AN/"figures/身份分数分布.png","图7-2 同身份、异身份在恢复前后的分数分布")
    sec("7.2","梯度方向、模板依赖和外部效度")
    grads=pd.read_csv(AN/"figures/gradient_cosine.csv")
    par("为检查联合目标是否存在局部方向冲突，在种子42最终权重上固定一个32张训练样本批次，对指定编码器和解码器输出层分别求各任务梯度余弦。该批次可比较的梯度对中，最小余弦为"+f"{grads.cos.min():.4f}，负值共有{int((grads.cos<0).sum())}对。"+"这个诊断只描述所选参数和批次的一阶方向，无法将完整训练中的性能变化归因于某一对损失。表6-1中的逐项去除结果提供互补证据，仍受三个种子的统计功效限制。")
    par("四类属性标签与三个固定模板紧密相连。模型可能利用材料颜色或纹理识别类别，因此合成测试上的宏平均F1不能直接解释为真实佩戴分类效果。待获得实际佩戴身份协议后，可固定训练模型、阈值和输出路径，分别测量模板外材料、低光、运动模糊和侧脸。现有MLFW子集只有12个负对，其经验FAR分辨率远高于千分之一；本地也缺少MFR2。这些条件限制了对低误报率真实性能的结论。未引入额外大型感知模型，本次没有LPIPS实测值。")
    tx=pd.read_csv(AN/"texture_diagnostic.csv")
    ext=pd.read_csv(AN/"mlfw.csv")
    ext_e=ext[(ext.group=="E")&(ext["mode"]=="restored")]
    par(f"为了区分颜色和局部纹理的作用，在50%测试档保持原底图和原模板轮廓，把已修改区域替换为该区域的平均RGB值。这项诊断需要干净配对定位修改区域，只用于解释。E组三种子在外科、N95、布料三类上的宏平均F1从{tx.original_macro_f1.mean():.4f}变为{tx.flat_macro_f1.mean():.4f}，预测类别变化的图像比例为{100*tx.changed.mean():.2f}%。该干预保留大致颜色并移除了局部变化，还会改变边界像素；单一消融无法把变化全部归因于织物纹理。冻结完整模型在本地MLFW已对齐子集上沿用相应验证阈值，恢复路径平均实际TAR为{100*ext_e[fixed].mean():.3f}%，实际FAR为{100*ext_e[far].mean():.3f}%。每次仅有12个异身份试次，单个误接受就改变约8.33个百分点。")
    chapter("第八章","结论与展望")
    par(f"本研究在同一身份隔离协议下完成像素恢复、身份验证和口罩属性多任务比较，保留每个训练种子的原始分数和检查点。在50%遮挡处，三种子均值的主指标{goal(dt.difference_pp>=6)}开题阈值，EER降幅{goal(-de.difference_pp>=3)}副指标目标，无遮挡准确率保持率{goal(retention>=99)}99%要求。门禁验证关心的是异身份得分最高的一小部分样本，因此平均像素质量、普通准确率和单张热图都不足以代替低FAR测试。下一步可固定现有协议，增加多种真实材料和多照明条件的独立采集，重新测定身份分数尾部的变化，并以新身份和更充分的模型重复检验泛化。")
    content="\n\n".join(parts)
    counted=content[content.index("## 第一章"):]
    count=len(re.findall(r"[\u3400-\u9fff]","".join(x for x in counted.splitlines() if not x.startswith(("#","!","|","表")))))
    assert 5000<=count<=8000,count
    par("## 参考文献");parts.extend(refs)
    par("## 复现说明")
    par(f"正文（第一章至第八章）共{count}个汉字，不含章标题、图表、摘要及文献。逐种子阈值与八项验证指标见verification.csv；统计区间和配对检验见intervals.csv与paired.csv。图5-1至图7-2的源表、逐图源路径与检查点摘要在项目本地结果目录中保存。文献[1]至[16]按开题PDF原序保留，新增文献以DOI登记版本著录。")
    source="\n\n".join(parts)+"\n";base=OUT/TITLE
    base.with_suffix(".md").write_text(source,encoding="utf-8")
    import report_layout as layout
    layout.OUT=OUT;layout.BASE=base;layout.make_docx(source);layout.make_pdf(source)
    (OUT/"report_checks.json").write_text(json.dumps(dict(body_han=count,refs=len(refs),runs=33,chapters=8,figures=source.count("!["),primary_delta_pp=dt.difference_pp,eer_delta_pp=de.difference_pp),indent=2),encoding="utf-8")
    print(base,count,flush=True)
if __name__=="__main__":main()
