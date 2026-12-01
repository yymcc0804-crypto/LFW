# 实验数据

原图使用已取得的 LFW 发布包，存放在本地 9ebd6-main/9ebd6-main/lfw.zip。审计入口为 scripts/01_inspect_data.py，六档合成入口为 scripts/02_build_dataset.py，逐图索引为 outputs/paired/dataset_manifest.csv。使用开题指定并已获授权的 dlib 68 点模型。压缩文件 SHA-256 为 7d6637b8f34ddb0c1363e09a4628acb34314019ec3566fd66b80c04dda6980f5，解压模型为 fbdc2cb80eb9aa7a758672cbfdda32ba6300efe9b6e6c7a299ff7e736b11b92f。[dlib 发布文件](https://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2)

原图、派生图、带身份的清单、原始逐对分数和权重仅在本地保存。外部评估使用本地 MLFW 明确对应的子集。MFR2 缺少本地数据。
