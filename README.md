# 口罩遮挡条件下的人脸识别与恢复联合方法研究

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


