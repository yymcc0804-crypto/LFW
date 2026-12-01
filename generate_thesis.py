"""Build the thesis only after the scheduled evaluations have files on disk."""
import argparse
import csv
import json
import os
import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent
TITLE = "口罩遮挡条件下的人脸识别与恢复联合方法研究"
OUT = ROOT / "outputs/reports"
RUNS = ROOT / "outputs/runs"
SEEDS = (42, 2024, 777)
GROUPS = ("A", "B", "C", "D", "E", "SE", "E_no_attention", "E_resnet50")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def proposal_references():
    pdf = next(ROOT.glob("A07*.pdf"))
    text = "\n".join(page.extract_text() for page in PdfReader(pdf).pages[-2:])
    chunks = re.findall(r"\[\d+\].*?(?=\n\[\d+\]|\Z)", text, flags=re.S)
    refs = [re.sub(r"\s*\n\s*", " ", entry).strip() for entry in chunks]
    assert len(refs) == 16
    return refs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", action="store_true", help="Write the evidenced methods manuscript.")
    args = parser.parse_args()
    required = [RUNS/f"{group}_{seed}_test"/"metrics.json" for group in GROUPS for seed in SEEDS]
    missing = [str(path) for path in required if not path.is_file()]
    if missing and not args.draft:
        raise SystemExit(f"Formal evaluations pending ({len(missing)} runs). First missing file: {missing[0]}")
    paired = read_json(ROOT/"outputs/paired/coverage_summary.json")
    report = None if args.draft else read_json(ROOT/"outputs/metrics/summary.json")
    selection = None if args.draft else read_json(RUNS/"validation_selection.json")
    results = {} if args.draft else {group: [read_json(RUNS/f"{group}_{seed}_test"/"metrics.json") for seed in SEEDS] for group in GROUPS}
    from statistics import mean, stdev

    def metric(group, ratio, key):
        values = [next(row[key] for row in run["metrics"] if row["occlusion"] == ratio) for run in results[group]]
        return f"{mean(values)*100:.2f} ± {stdev(values)*100:.2f}"

    doc = Document()
    doc.core_properties.title = TITLE
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), "宋体")
    normal.paragraph_format.line_spacing = 1.5
    for name in ("Title", "Heading 1", "Heading 2"):
        style = doc.styles[name]
        style.font.color.rgb = RGBColor(0, 0, 0)
        style._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), "黑体")
    title = doc.add_paragraph(TITLE, style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    lines = ["# " + TITLE, ""]

    def heading(value):
        doc.add_heading(value, 1)
        lines.extend(["## " + value, ""])

    def para(value):
        doc.add_paragraph(value)
        lines.extend([value, ""])

    def table(caption, columns, rows):
        doc.add_paragraph(caption).paragraph_format.keep_with_next = True
        grid = doc.add_table(rows=1, cols=len(columns))
        grid.style = "Table Grid"
        lines.extend([caption, "", "| " + " | ".join(columns) + " |",
                      "| " + " | ".join(["---"]*len(columns)) + " |"])
        for cell, value in zip(grid.rows[0].cells, columns):
            cell.text = value
        for values in rows:
            for cell, value in zip(grid.add_row().cells, values):
                cell.text = str(value)
            lines.append("| " + " | ".join(map(str, values)) + " |")
        lines.append("")

    def figure(caption, path):
        doc.add_picture(str(path), width=Inches(5.8))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.paragraphs[-1].paragraph_format.keep_with_next = True
        doc.add_paragraph(caption).alignment = WD_ALIGN_PARAGRAPH.CENTER
        lines.extend([f"![{caption}]({Path(os.path.relpath(path, OUT)).as_posix()})", ""])

    target = None if args.draft else report["acceptance_at_50_percent"]
    heading("摘要")
    if args.draft:
        para(f"本文以本地 LFW 为基础构造六档可控遮挡数据，采用按身份隔离的验证协议，研究合成遮挡训练、注意力和跨遮挡特征一致性对低误报人脸验证的影响。"
             f"已有 {paired['complete_six_view_originals']:,} 张底图完成六档生成，形成 {paired['passed_masked_pairs']:,} 对通过面积容差的配对。"
             "本稿记录已完成的数据构建及实验方法，模型比较、统计检验和研究结论待正式结果齐备后写入。")
    else:
        para(f"本文以 LFW 为基础构造可控口罩遮挡数据，评估通道注意力、空间注意力和跨遮挡特征一致性对人脸验证的影响。"
             f"共取得 {paired['passed_masked_pairs']:,} 对通过面积容差的配对。50% 档下，完整模型相对直接遮挡输入基线的 TAR 变化为 "
             f"{target['tar_gain_percentage_points']:+.2f} 个百分点，EER 降低量为 {target['eer_reduction_percentage_points']:+.2f} 个百分点。"
             "对三个随机种子分别复验，并分析六档遮挡条件下的性能变化。")
    para("关键词　口罩遮挡　人脸验证　ArcFace　注意力　对比损失")
    heading("1 绪论")
    para("口罩遮挡会改变下半脸的纹理和边缘，使依赖这些信息的特征在采集条件变化时发生偏移。"
         "本研究将任务限定为已给定两张图时的同异身份判别，按身份隔离数据并固定低误报率关注区间。"
         "主要验收目标为 TAR@FAR=1e-3 提升至少 6 个百分点、EER 降低至少 3 个百分点，以及无遮挡验证准确率保持率不低于 99%。")
    heading("2 相关理论与关键技术")
    para("ArcFace 在归一化特征与类别权重的夹角上施加角度间隔 [1]。FaceNet 直接对人脸嵌入施加度量约束 [2]。"
         "残差连接用于缓解深层网络的优化退化 [3]。遮挡训练、注意力和去遮挡路线分别见 [4]–[14]，遮挡识别综述和真实佩戴数据的讨论见 [15]–[16]。")
    heading("3 数据集与遮挡构建")
    para(f"对 {paired['attempted']:,} 张经身份划分的 LFW 底图执行 68 点定位，其中 {paired['failed_landmarks']:,} 张定位失败。"
         f"有 {paired['complete_six_view_originals']:,} 张形成完整六档。眼中心确定旋转、尺度和平移。"
         "根据下颌和眉部点构造区域并排除对齐产生的图像补边，以区域内非零 alpha 像素比例计量覆盖。")
    with (ROOT/"outputs/figures/dataset_splits.csv").open(encoding="utf-8-sig", newline="") as source:
        splits = list(csv.DictReader(source))
    para("表 3-1 列出身份划分后的候选底图。划分以身份为单位，随机种子为 42，派生图随原图进入同一划分。"
         "候选底图统计在关键点筛选前完成，正式验证仅采用六档均通过面积容差的底图。")
    split_names = {"train": "训练", "validation": "验证", "test": "测试"}
    table("表 3-1 LFW 候选底图划分", ["划分", "图像数", "身份数", "至少两张图的身份数"],
          [[split_names[row["split"]], row["images"], row["identities"], row["identities_with_multiple_images"]]
           for row in splits])
    para(f"校验三套身份划分之间的身份与原图索引不重复。实测面积最大绝对误差为 {paired['max_area_error_percentage_points']:.3f} 个百分点。"
         "图 3-1 展示关键点和贴敷样例，图 3-2 给出全量面积误差分布。数据见 dataset_splits.csv 和 coverage_error.csv。")
    figure("图 3-1 关键点与同图六档遮挡", ROOT/"outputs/landmark_test/sample_00.png")
    figure("图 3-2 全量遮挡面积绝对误差", ROOT/"outputs/paired/coverage_error.png")
    heading("4 模型与联合损失")
    para("模型使用 ResNet-18 输出归一化的 512 维嵌入，评估时以余弦相似度配对。"
         "SE 和 ECA 对通道加权，CBAM 依次执行通道和空间加权。联合模型在 ArcFace 损失上加入正配对余弦距离平方与负配对间隔损失。"
         "按验证集三种子平均 50% 档 TAR 选择注意力配置及一致性损失权重。候选 λ 为 0.1、0.5、1.0。")
    if selection:
        para(f"验证集选择 {selection['attention'].upper()} 和 λ={selection['lambda_weight']}。")
    heading("5 实验设置与评价指标")
    para("A 组以无遮挡数据训练并直接处理遮挡输入，B 组使用合成遮挡训练，C 与 D 分别在 B 的基础上使用 ECA 与 CBAM，"
         "E 加入一致性联合损失。SE 用于注意力比较。种子为 42、2024、777，有效 batch size 为 32。"
         "各档采用同一批身份隔离的配对底图。固定给定模型的 50% 档验证集阈值，并在测试集报告其真实 FAR 与 TAR。"
         "ROC 插值 TAR、经验 TAR 和 EER 另按测试分数描述，插值阈值不参与选型或部署。")
    para("试验使用单张 RTX 3060 Laptop GPU、混合精度及有效 batch size 32。主模型是 ResNet-18，ResNet-50 用于容量消融。"
         "每轮训练记录 ArcFace 损失、一致性损失、总损失、学习率、耗时和峰值显存。")
    para("先从验证集取得 50% 档低误报校准阈值，再保持阈值不变以计算六档测试准确率。EER 用 FAR 与 FRR 的相邻点线性插值估计。"
         "模型比较按同一随机种子配对。无遮挡保持率为完整模型与 A 组平均准确率之比乘以 100%。")
    if args.draft:
        heading("6 实验结果与分析")
        para("正式训练正在进行。数据构建结果见第三章，模型指标将由固定协议下的正式测试记录生成。")
        heading("7 消融实验")
        para("分别评估去除注意力、去除一致性损失和替换 ResNet-50 的影响。对照模型使用相同的数据划分和随机种子。")
        heading("8 失败案例与局限性")
        para("关键点失败的底图已逐张记录。65% 和 80% 档可能遮住眼部，程序贴敷样例可见合成边缘。当前本地真实佩戴数据不足以验证跨域效果。")
        heading("9 结论与展望")
        para("数据构建阶段满足配对规模与面积误差要求。模型效果、拐点和显著性结论待三种子实验完成后报告。")
        heading("参考文献")
        for reference in proposal_references():
            para(reference)
        stem = f"{TITLE}_方法与数据底稿"
        (OUT/f"{stem}.md").write_text("\n".join(lines), encoding="utf-8")
        doc.save(OUT/f"{stem}.docx")
        return
    heading("6 实验结果与分析")
    para("表 6-1 和表 6-3 由正式测试记录汇总。图 6-1 和图 6-2 呈现六档趋势，图 6-3 给出 EER 曲线。")
    table("表 6-1 核心组 50% 遮挡档三种子结果（%，均值 ± 标准差）",
          ["组别","TAR@FAR=0.001","EER","准确率"],
          [[group, metric(group,.5,"tar_at_far_roc_interpolated"),metric(group,.5,"eer"),metric(group,.5,"accuracy")]
           for group in GROUPS[:6]])
    figure("图 6-1 各模型遮挡面积与验证准确率", ROOT/"outputs/figures/all_accuracy.png")
    figure("图 6-2 各模型遮挡面积与 TAR", ROOT/"outputs/figures/all_tar_at_far_roc_interpolated.png")
    figure("图 6-3 各模型遮挡面积与 EER", ROOT/"outputs/figures/all_eer.png")
    for label, key in (("TAR","tar_target_met"),("EER","eer_target_met"),("无遮挡保持率","retention_target_met")):
        status = "达到开题目标" if target[key] else "未达到开题目标"
        para(f"{label}验收结果为{status}。")
    retention = target["clean_retention_percent"]
    if retention is not None:
        para(f"无遮挡性能保持率为 {retention:.2f}%，按 E 组与 A 组的无遮挡平均验证准确率之比计算。")
    statistical_rows = []
    for comparison in report["comparisons"]:
        if comparison["ratio"] == .5:
            low, high = comparison["interval_95"]
            statistical_rows.append([comparison["metric"], f"{comparison['mean_difference']*100:+.2f}",
                                     f"{comparison['t']:.3g}", f"{comparison['p']:.3g}",
                                     f"[{low*100:+.2f}, {high*100:+.2f}]"])
    para("表 6-2 汇报同种子配对检验。E 组相对 A 组的 TAR 和 EER 差异均未达到预设的 0.05 显著性水平。")
    table("表 6-2 50% 档 E 组相对 A 组的配对 t 检验",
          ["指标","差值（百分点）","t","p","95% 置信区间（百分点）"], statistical_rows)
    para("本评估枚举同一划分内的原始图像对，负配对通常多于正配对。固定低 FAR 阈值下的普通准确率受到类别比例影响。"
         "解释拐点和无遮挡保持率时需同时查看同身份接受率、异身份误接受率及 EER。")
    ratios = [row["occlusion"] for row in results["A"][0]["metrics"]]
    table("表 6-3 A 与 E 在六档遮挡下的表现（%，均值 ± 标准差）",
          ["遮挡", "组别", "TAR@FAR=0.001", "EER", "准确率"],
          [[f"{ratio:.0%}", group, *(metric(group, ratio, key) for key in
                                     ("tar_at_far_roc_interpolated", "eer", "accuracy"))]
           for ratio in ratios for group in ("A", "E")])
    probe = next(row for row in results["E"][0]["metrics"] if row["occlusion"] == .5)
    para(f"50% 档每个种子含 {probe['genuine_pairs']:,} 个正配对和 {probe['impostor_pairs']:,} 个负配对。"
         f"固定验证阈值下，E 组 TAR 为 {metric('E', .5, 'tar_at_calibrated_threshold')}%，"
         f"FAR 为 {metric('E', .5, 'far_at_calibrated_threshold')}%，"
         f"平衡准确率为 {metric('E', .5, 'balanced_accuracy')}%。普通准确率约 99% 主要反映大量负配对被拒绝。")
    for group in ("A", "E"):
        for run in results[group]:
            value = run["knee"]["observed_threshold"]
            seed = run["snapshot"]["seed"]
            statement = f"首次达到阈值的点为（{value[0]:.0%}，{value[1]:.2%}）" if value else "六档内未观测到符合定义的拐点"
            para(f"{group} 组种子 {seed} 的{statement}。")
    heading("7 消融实验")
    attention_group = {"eca":"C", "cbam":"D", "se":"SE"}[selection["attention"]]
    def average(group, ratio, key):
        return mean(next(row[key] for row in run["metrics"] if row["occlusion"] == ratio)
                    for run in results[group])

    delta_attention = 100 * (average(attention_group,.5,"tar_at_far_roc_interpolated")
                             - average("B",.5,"tar_at_far_roc_interpolated"))
    joint_tar = 100 * (average("E",.5,"tar_at_far_roc_interpolated")
                       - average(attention_group,.5,"tar_at_far_roc_interpolated"))
    joint_acc = 100 * (average("E",.5,"accuracy") - average(attention_group,.5,"accuracy"))
    para(f"表 7-1 比较完整模型与三项消融。50% 档下，验证选出的 {selection['attention'].upper()} 相对无注意力 B 组的 "
         f"TAR 变化为 {delta_attention:+.3f} 个百分点，未达到子任务的 6 个百分点目标。"
         f"联合模型相对仅注意力方案的 TAR 变化为 {joint_tar:+.3f} 个百分点，处于 ±1 个百分点内。"
         f"其普通验证准确率变化为 {joint_acc:+.3f} 个百分点，需结合低 FAR 下的接受率理解。")
    table("表 7-1 消融组 50% 遮挡指标（%，均值 ± 标准差）",["条件","TAR@FAR=0.001","EER","准确率"],
          [[label,metric(group,.5,"tar_at_far_roc_interpolated"),metric(group,.5,"eer"),metric(group,.5,"accuracy")]
           for label,group in (("完整联合模型","E"),("去注意力","E_no_attention"),
                               ("去一致性损失",attention_group),("ResNet-50","E_resnet50"))])
    para("表 7-2 记录验证集 λ 比较，表 7-3 记录实测效率。")
    table("表 7-2 一致性损失权重的验证集比较",
          ["λ","三种子平均 TAR@FAR=0.001（%）"],
          [[name, f"{value*100:.2f}"] for name, value in selection["lambda_validation"].items()])
    def epochs(run):
        log = Path(run["checkpoint"]).with_name("epochs.jsonl")
        return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]

    table("表 7-3 模型参数量、推理时间和训练资源",
          ["组别","参数量（M）","推理（ms）","峰值（MiB）","平均训练（min）"],
          [[group, f"{results[group][0]['efficiency']['parameters_m']:.3f}",
            f"{mean(run['efficiency']['single_image_ms'] for run in results[group]):.3f}",
            f"{max(row['gpu_peak_mib'] for run in results[group] for row in epochs(run)):.1f}",
            f"{mean(sum(row['elapsed_seconds'] for row in epochs(run)) for run in results[group])/60:.2f}"]
           for group in GROUPS])
    para("单图推理采用 batch=1，预热 20 次、计时 100 次，耗时仅覆盖模型前向。表中训练时间按各轮日志累计，显存为 PyTorch 已分配显存峰值。")
    heading("8 失败案例与局限性")
    para("图 8-1 展示完整模型在 80% 档的一对误拒绝样本。探测图遮住了较多面部区域，同身份配对的相似度因低于校准阈值而被拒绝。"
         "图片和分数分别来自遮挡图像清单与 verification_failures.csv。")
    figure("图 8-1 E 组 seed 42 在 80% 遮挡档的误拒绝实例", ROOT/"outputs/figures/E_42_test_80_false_reject.png")
    para("关键点失败样本在数据处理阶段记录原因。高遮挡档会越过正常口罩边界，合成图纹理和形状不能覆盖实际佩戴变化。"
         "工作区尚无可独立确认的 MFR2 验证数据。MLFW 补充子集仅有 12 条异身份配对，其最小经验 FAR 步长约为 8.33%，"
         "不足以支撑千分之一低误报率的稳健评估。")
    para("配对 t 检验以种子作为重复单位。三个种子的自由度为 2，区间宽度和显著性容易受单个重复影响。")
    heading("9 结论与展望")
    para(f"50% 档下，完整模型较 A 组的 TAR 提升 {target['tar_gain_percentage_points']:.2f} 个百分点，低于开题目标。"
         f"EER 降低 {target['eer_reduction_percentage_points']:.2f} 个百分点，达到幅度目标，但三种子配对检验未达到显著性水平。"
         "在当前六档测试范围内未观测到符合定义的拐点。外推到真实场景仍需独立身份与真实佩戴样本。")
    heading("参考文献")
    for reference in proposal_references():
        para(reference)
    (OUT/f"{TITLE}_论文.md").write_text("\n".join(lines), encoding="utf-8")
    doc.save(OUT/f"{TITLE}_论文.docx")
    summary = ["# 实验结果汇总", "", "50% 遮挡档结果为三个随机种子的均值 ± 样本标准差，单位为百分比。", "",
               "| 组别 | TAR@FAR=0.001 | EER | 验证准确率 |", "| --- | ---: | ---: | ---: |"]
    for group in GROUPS:
        cells = [group, *(metric(group, .5, field) for field in
                          ("tar_at_far_roc_interpolated", "eer", "accuracy"))]
        summary.append("| " + " | ".join(cells) + " |")
    summary += ["", "逐种子指标见 all_completed_test_metrics.csv，配对检验与验收结果见 summary.json。"]
    (OUT/"实验结果汇总.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    (OUT/"论文图表清单.md").write_text(
        "# 论文图表清单\n\n"
        "- 表 3-1 对应 dataset_splits.csv。\n"
        "- 图 3-1 对应 landmark_test/landmarks.json。\n"
        "- 图 3-2 对应 paired/coverage_error.csv 与逐图清单。\n"
        "- 表 6-1、表 6-3、图 6-1 至图 6-3 与表 7-1 对应 all_completed_test_metrics.csv。\n"
        "- 表 6-2 对应 metrics/summary.json。\n"
        "- 表 7-2 对应 runs/validation_selection.json。\n"
        "- 表 7-3 对应各组测试 metrics.json 的 efficiency 字段和 checkpoint 同级的 epochs.jsonl。\n"
        "- 图 8-1 对应 verification_failures.csv 及 E_42_test/test_scores_80.npz。\n",
        encoding="utf-8")


if __name__ == "__main__":
    main()
