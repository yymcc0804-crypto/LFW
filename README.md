# 口罩遮挡条件下的人脸识别与恢复联合方法研究

## 整改实验

根目录的原始代码快照标签为 `pre-rectification`。审计报告在 `audit/PROJECT_AUDIT.md`。旧开题 A–E 的定义保存在 `configs/experiments.yaml`。新增像素恢复与四分类实验使用 `configs/experiment.yaml`，输出根目录为 `outputs/rectified`。每个配置从头训练三个种子，固定20轮、32张有效批量。每轮覆盖全部训练底图，按种子和轮次循环六档，最后一批按当轮打乱序列的前缀补齐。去属性消融等价于整改D。

从本目录依次运行以下入口，使用已有本地数据时可跳过原始图像合成。首次构造缓存约需2.8 GB，数据和权重见 `data/README.md`。为重新执行原图流程保留原始数据来源及开题PDF，命名为 `A07课题开题报告(1).pdf`。实验环境使用项目虚拟环境。报告脚本需要 python-docx、pypdf、reportlab、pandas；答辩文件需要 python-pptx。

```powershell
.\.venv\Scripts\python.exe scripts/audit_revision.py
.\.venv\Scripts\python.exe scripts/prepare_data.py
.\.venv\Scripts\python.exe scripts/train_all.py --smoke
.\.venv\Scripts\python.exe scripts/evaluate_all.py --smoke
.\.venv\Scripts\python.exe scripts/run_rectification.py
.\.venv\Scripts\python.exe scripts/summarize_revision.py
.\.venv\Scripts\python.exe scripts/visualize_revision.py
.\.venv\Scripts\python.exe scripts/external_revision.py
.\.venv\Scripts\python.exe scripts/verify_bibliography.py
.\.venv\Scripts\python.exe scripts/review_figures.py
python scripts/generate_report.py
python scripts/generate_defense.py
```

全量入口依次完成核心组、注意力比较和五种单因素消融。训练结束后才运行全量聚合、制图和论文生成。每轮以临时文件替换 checkpoint，进程中断可重跑相同命令。测试阈值从各模式50%验证档固定，原始和恢复探测分别校准。评分文件的键排序对应上三角索引。恢复损失的支持掩模来自训练PNG的色值差；正式推理只使用RGB。PSNR按全档像素MSE计算，SSIM使用7×7有效窗；像素恢复、身份偏移和低误报率验证分别报告。

历史结果审计需要旧的 outputs/runs 档案。桌面稿批注修订入口为 `scripts/review_document.py <审阅稿路径>`，会读取 `scripts/review_figures.py` 重绘的4幅插图。论文引用保留开题PDF前16条，新增条目从核验过的DOI记录生成。公开许可和隐私范围以各原始数据来源为准，Git默认仅跟踪代码和脱敏说明。

## 已验证的入口

在 E:/LFW 运行以下命令。

```powershell
python -X utf8 scripts/01_inspect_data.py
python -m tests.test_components
python -X utf8 smoke_test.py
```

盘点输出位于 outputs/data。真实 LFW 图像 CPU 冒烟测试使用每个划分两名身份、每人两张照片，执行单次优化、checkpoint 保存和恢复、验证阈值拟合、测试评分和 ROC 绘制。outputs/smoke 保存诊断证据，正式结果仍待生成。

## 正式实验依赖

LFW 使用 seed 42 固定身份划分，训练、验证、测试分别约占身份数量的 80%、10%、10%。原图和派生遮挡图应以原图 pair_id 继承划分。正式训练用 configs/experiments.yaml 中定义的 A–E、SE、六个遮挡档及三个随机种子。

项目虚拟环境为 E:/LFW/.venv，复用本机已验证的 CUDA 版 PyTorch 2.5.1，dlib 20.0.1 单独安装在项目环境内。单卡 RTX 3060 Laptop GPU 有 6 GiB 显存。权重及 SHA-256 记录见 models/landmarks/integrity.json。

提供预测权重并安装 dlib 后，可以先构建 24 张原图的贴敷试验。每次为构建结果指定新的输出目录。

```powershell
.\.venv\Scripts\python.exe scripts/02_build_dataset.py --weights models/landmarks/shape_predictor_68_face_landmarks.dat --limit 24 --output outputs/paired_pilot
```

派生图由同一原图继承身份和划分。面积按面部多边形内、对齐后仍来自原图的有效像素中非零 alpha 的比例计算。完整统计及复现参数见 outputs/paired/coverage_summary.json、coverage_error.csv 和 build_metadata.json。程序生成模板用于控制遮挡区域，高遮挡档会覆盖眼部，形态与日常佩戴存在差异。

正式批量流程在工作区根目录运行。

```powershell
$projectPython = '.\.venv\Scripts\python.exe'
& $projectPython scripts/test_landmarks.py
& $projectPython scripts/02_build_dataset.py --weights models/landmarks/shape_predictor_68_face_landmarks.dat
& $projectPython scripts/audit_generated_dataset.py outputs/paired/dataset_manifest.csv
& $projectPython -u run_experiments.py --manifest outputs/paired/dataset_manifest.csv
& $projectPython plot_training_diagnostics.py
& $projectPython plot_experiment_results.py
```

生成目录已存在时使用新的输出目录并将对应清单传入后续阶段。正式训练重复执行同一命令时从匹配配置的 checkpoint 恢复。论文脚本 generate_thesis.py 使用含 python-docx 和 pypdf 的解释器，缺少正式评估记录时会退出。

已验证可用的 CUDA 环境位于 D:/Python3.12.2/.venv。用 PowerShell 执行如下 GPU 诊断。

```powershell
& 'D:/Python3.12.2/.venv/Scripts/python.exe' -X utf8 smoke_test.py --device cuda
```


正式训练和评估入口使用已构建的六档图像。以下为 A 组 seed 42 的调用示例。

```powershell
$python = 'D:/Python3.12.2/.venv/Scripts/python.exe'
& $python train_model.py --manifest outputs/paired/dataset_manifest.csv --output outputs/runs/A_42 --group A --seed 42
& $python evaluate_model.py --checkpoint outputs/runs/A_42/checkpoint.pt --split validation --output outputs/runs/A_42_validation
& $python evaluate_model.py --checkpoint outputs/runs/A_42/checkpoint.pt --split test --output outputs/runs/A_42_test
```

六档验证共用 50% 档验证集校准阈值。ROC 上插值 TAR 和实测 TAR 作为描述性指标单独记录，同时保存固定阈值下的实际 FAR 和 TAR。各档基于六档均通过面积审查的原图交集，固定以排序后靠前的原图为参考侧。


