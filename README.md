# 口罩遮挡条件下的人脸识别与恢复联合方法研究

A07 在身份隔离的 LFW 六档遮挡数据上评估人脸验证、RGB 恢复和口罩属性判别。E 组由轻量恢复网络、ECA 身份编码器和四类属性头组成，以 ArcFace、配对恢复、一致性和属性分类损失联合训练。另有基线、SE、CBAM 和单因素消融实验。

## 环境

实测 Windows 11（内部版本 26200）、Python 3.12.2、PyTorch 2.5.1+cu121、CUDA 运行时 12.1、RTX 3060 Laptop GPU（6 GiB）。训练、推理和数据处理的直接依赖版本见 requirements.txt。文档依赖版本取自生成历史报告的独立解释器。以下命令面向项目根目录的 PowerShell；在新克隆中创建环境，已有环境直接激活。Windows 从源码安装 dlib 时需要 CMake 和 Visual C++ 构建工具。

~~~powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -c "import torch,dlib; print(torch.__version__, torch.cuda.get_device_name(), dlib.__version__)"
~~~

## 数据和验证协议

从 LFW 项目发布渠道按使用条件取得原始图像。在本地将包含 `lfw/身份/图像.jpg` 的 ZIP 放在 `9ebd6-main/9ebd6-main/lfw.zip`。如果下载的是 tar.gz，解包后按相同层次创建 ZIP。权重摘要及本地文件说明见 [data/README.md](data/README.md)。[LFW 数据集项目](https://vis-www.cs.umass.edu/lfw/)

~~~powershell
python scripts/01_inspect_data.py
python scripts/download_landmark_weights.py
python scripts/prepare_landmark_weights.py tmp/landmarks/shape_predictor_68_face_landmarks.dat.bz2 --source https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2
python scripts/test_landmarks.py
python scripts/02_build_dataset.py --weights models/landmarks/shape_predictor_68_face_landmarks.dat
python scripts/audit_generated_dataset.py outputs/paired/dataset_manifest.csv
python scripts/export_manifest.py
python scripts/prepare_data.py
~~~

合成入口要求新的输出目录。已有完整数据时从清单审计继续即可。在已有工作区验证合成可给构造命令追加 `--limit 12 --output outputs/my_pilot`，再审计该目录下的清单。

盘点阶段排除跨身份重像，并以像素摘要去重。身份排序后用种子 42 打乱，按 80%/10%/10% 分配训练、验证和测试集。派生图继承底图的身份与集合。dlib 68 点检测后按双眼中心作相似变换，对齐到 112×112。按底图键摘要与档位确定外科、N95、布口罩模板，目标覆盖率为 0%、20%、35%、50%、65%、80%。面积分母采用脸部多边形内有效原图像素。通过质控的索引在 `data/manifests/dataset_manifest.csv`，检测失败及面积偏差保存在本地审计目录。

每个测试集合内对不同底图取上三角的全部配对，同身份为正对、异身份为负对。按底图键排序，前者用干净参考图，后者使用原始遮挡或恢复视图。固定阈值指标使用 50% 档验证集分别校准两种视图；TAR@FAR=0.001 为测试 ROC 上的插值。属性 Macro-F1 汇合测试集全部六档的四类计数。

## 训练、选模和评估

数据划分始终固定。种子 42、2024、777 分别设置 Python、NumPy、PyTorch 和 CUDA，启用确定性算法。DataLoader 使用单进程，训练顺序来自以 seed×100000+epoch 初始化的 torch.Generator。每个种子独立初始化网络、ArcFace 头和 SGD。每次训练 20 轮，学习率 0.03，批量 32。全量参数及各组定义见 [configs/experiment.yaml](configs/experiment.yaml)。

课程 E 组预先以 50% 档验证集恢复结构损失（1−平均 SSIM）最小的一轮选模，并列取最早轮。训练总损失包含四个任务项。验证身份未出现在训练分类头中，因此单列结构验证损失。最新断点和最佳权重分别保存为 checkpoint.pt 和 best.pt。下面的单种子和三种子入口可重复执行，已完成的匹配训练会复用断点。

~~~powershell
python -m src.train --seed 42
foreach ($seed in 42,2024,777) { python -m src.train --seed $seed; if ($LASTEXITCODE) { throw "training failed" } }
python -m src.evaluate
python scripts/summarize_results.py
python scripts/plot_course_results.py
python scripts/check_course.py
~~~

历史 33 次正式实验（11 配置×3 种子）使用固定预算第 20 轮权重。复现全部历史组用 `python scripts/run_rectification.py`，然后运行 `python scripts/summarize_revision.py` 和 `python scripts/visualize_revision.py`。对应表在 outputs/rectified/analysis。课程选模结果写入独立的 outputs/course 和 experiments 目录。两种选模协议的数值分别报告。

## 快速核验

~~~powershell
python -m unittest discover -s tests
python -m src.train --seed 42 --smoke
python -m src.evaluate --seed 42 --smoke
python scripts/summarize_results.py --from-records
~~~

最后一条仅需仓库内的三个 seed 记录即可重算均值、样本标准差和配对检验。重算逐对评分及绘制本地人脸对比需要重建数据和权重。每个 seed 的 config.yaml 记录环境和代码摘要，train.log 为逐轮原始 JSON 行。final_metrics.json 含两种视图的六档测试结果、逐类指标、混淆矩阵和效率。干净输入 MSE 为零时 PSNR 的数学值为正无穷，在严格 JSON 中存为 null。FLOPs 统计卷积与线性层，每次乘加计两次运算。

所有可共享的统计图及其绘图数据见 experiments/summary/figures。本地恢复示例及原始底图键见 outputs/course/example。逐对分数、带身份清单、脸部图像、权重和训练缓存均保存在本地。

## 核心实验结果

按 50% 遮挡档、恢复探测视图报告识别和恢复指标。属性 Macro-F1 对应全部六档。标准差使用三个独立训练种子的样本标准差。逐种子记录和统计表位于 experiments/summary。


|种子|TAR@0.001|EER|ROC-AUC|Accuracy|F1|PSNR (dB)|SSIM|Macro-F1|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|42|0.005525|0.350000|0.705237|0.992842|0.007814|20.058671|0.768576|0.112202|
|2024|0.003867|0.341240|0.705239|0.992472|0.006972|17.959438|0.757186|0.112938|
|777|0.006906|0.295763|0.766610|0.993015|0.008006|20.154797|0.772966|0.218327|
|均值|0.005433|0.329001|0.725695|0.992777|0.007597|19.390969|0.766243|0.147823|
|样本标准差|0.001521|0.029116|0.035433|0.000277|0.000550|1.240673|0.008145|0.061060|
