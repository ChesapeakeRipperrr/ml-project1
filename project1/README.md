# Project 1：五数据集分类实验

## 复现顺序

本包包含源码和 `preprocessing/run_20261018_155058_857116/`，不包含原始数据、
`inner_splits/` 或 `results/`。在解压后的项目目录（本 README 所在目录）使用 Python 3.11/3.12。
若已有符合 `requirements.txt` 的环境，可跳过安装。按以下顺序重新运行实验：

```powershell
python -m pip install -r requirements.txt
python -X utf8 prepare_inner_splits.py
python -X utf8 tune.py --all
python -X utf8 mlp.py
```

`prepare_inner_splits.py` 根据随包提供的预处理数据生成并检查内层索引；
`tune.py --all` 运行五套数据、两种传统模型、全部五折；
`mlp.py` 运行五套数据五折。
只运行 `python tune.py` 默认仅是 ADNI-fMRI 第 1 折。
`train.py` 是可选的固定参数基线，不是调参前置步骤。
脚本每次写入新的 `results/` 目录，不覆盖旧结果。传统模型全量搜索本机耗时约 43.5 分钟。

## 数据、选择与指标

`config.py` 读取随包提供的 `preprocessing/run_20261018_155058_857116/` 和其中的外层五折。
若要从原始 MAT 数据重新预处理，可使用 `preprocess_simple.ipynb`；原始 MAT 数据不在本包内。
ADNI 表格为 NC/MCI/AD 三分类，
MCI 包含 MCIn、MCIp；OCD 的两条完全重复记录保留并同组划分。
表格直接使用二维特征，fMRI 每个样本提取 4005 维脑区相关特征。
预处理数组、标签和索引保持不变。

传统模型共用外层训练集内的三折索引：粗搜、细搜和 one-SE 均基于验证 AUC；
one-SE 会优先较简单配置，不保证选最高平均 AUC。
MLP 每折比较 `[32,16]`/`[64,32]` × `weight_decay=0.0001`/`0.001`，
用完整验证集 AUC 早停（最多 200 轮，patience=20），交叉熵用于训练。
标准化和特征筛选仅在相应训练部分拟合；选定后在全部 outer_train 重新拟合，
最后才评估 outer_test。

主指标为 ROC-AUC，另报告 F1、Accuracy、Precision、Recall。
二分类以标签 1 为正类，F1/Precision/Recall 用 binary；
多分类 AUC 为逐类 OvR 后宏平均，F1/Precision/Recall 用 macro。
AUC 使用连续分数：SVM 为 decision_function、随机森林为 predict_proba、
MLP 为 softmax；分数与 `class_order` 对应，不能用预测标签计算 AUC。

## 结果文件

`summary.csv` 是每个数据集/模型的五折等权均值和样本标准差；
`metrics.csv` 是逐折五项指标，`predictions.csv` 含逐样本标签与连续分数。
传统模型的 `candidates.csv` 记录 AUC 搜索和 one-SE 选择；
MLP 的 `candidates.csv`、`history.csv` 记录配置、最佳轮数及训练曲线。
完整搜索的 `metrics.csv` 应有 50 行，MLP 的应有 25 行。
