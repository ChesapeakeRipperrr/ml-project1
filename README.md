# Project 1：五数据集分类实验

## uv 环境与交接（Project 1 / Project 2 共用）

安装 uv 后，在解压后的本目录执行：

```powershell
uv sync --locked
uv run python -X utf8 config.py
```

第一条命令按 `uv.lock` 安装依赖并创建本地 `.venv`；第二条仅读取五套数据并打印形状与类别数量，不训练。
Python 版本由 `.python-version` 指定为 3.12.12，uv 可在缺少该版本时自动下载。
首次同步需要联网下载尚未缓存的 Python 和依赖。
后续脚本统一使用 `uv run python 脚本名.py`，无需手动激活虚拟环境。
Project 2 的模型下载与本地冻结加载入口已添加，训练入口尚未实现。
目录结构与运行说明见 [project2/README.md](project2/README.md)。
首次下载模型使用 `uv run python -m project2.download_model`。

交接时必须包含 `pyproject.toml`、`uv.lock`、`.python-version`、根目录 Python 源码，
以及 `preprocessing/run_20261018_155058_857116/` 和匹配的 `inner_splits/` 数据。
不要打包 `.venv` 或 uv 缓存。BERT 预训练权重不属于 Python 依赖，需另行下载；
若需要接收者免下载模型，应同时附带本地模型目录。

新增依赖使用 `uv add 包名`，并一起交接更新后的 `pyproject.toml` 与 `uv.lock`。
`requirements.txt` 仅保留为 Project 1 的历史依赖记录，不再作为安装入口；统一使用 uv 配置。

## 已完成与交接

五套数据的 SVM、随机森林和 MLP 均已完成五折外层评估。报告使用以下完整结果：

- SVM、随机森林：`results/search_auc_20261027_175616_502425/`（50 个模型折）。
- MLP：`results/mlp_auc_20261027_171009_931962/`（25 折）。

五折测试指标（均值 ± 标准差）：

| 数据集 | 模型 | AUC | F1 | Accuracy | Precision | Recall |
|---|---|---:|---:|---:|---:|---:|
| ADNI 三分类 | SVM | 0.716 ± 0.020 | 0.259 ± 0.090 | 0.500 ± 0.032 | 0.249 ± 0.193 | 0.353 ± 0.045 |
| ADNI 三分类 | 随机森林 | 0.743 ± 0.033 | 0.480 ± 0.110 | 0.535 ± 0.077 | 0.564 ± 0.102 | 0.492 ± 0.100 |
| ADNI 三分类 | MLP | 0.745 ± 0.068 | 0.555 ± 0.057 | 0.584 ± 0.044 | 0.583 ± 0.070 | 0.547 ± 0.050 |
| ADNI-fMRI | SVM | 0.516 ± 0.039 | 0.133 ± 0.045 | 0.282 ± 0.021 | 0.098 ± 0.056 | 0.248 ± 0.005 |
| ADNI-fMRI | 随机森林 | 0.539 ± 0.072 | 0.245 ± 0.041 | 0.286 ± 0.047 | 0.233 ± 0.047 | 0.274 ± 0.043 |
| ADNI-fMRI | MLP | 0.550 ± 0.061 | 0.250 ± 0.075 | 0.292 ± 0.084 | 0.280 ± 0.165 | 0.286 ± 0.087 |
| FTD | SVM | 0.669 ± 0.087 | 0.664 ± 0.065 | 0.586 ± 0.075 | 0.595 ± 0.080 | 0.800 ± 0.215 |
| FTD | 随机森林 | 0.648 ± 0.071 | 0.643 ± 0.040 | 0.585 ± 0.036 | 0.587 ± 0.031 | 0.716 ± 0.088 |
| FTD | MLP | 0.687 ± 0.101 | 0.639 ± 0.058 | 0.625 ± 0.077 | 0.664 ± 0.117 | 0.632 ± 0.091 |
| OCD | SVM | 0.834 ± 0.156 | 0.861 ± 0.043 | 0.757 ± 0.069 | 0.757 ± 0.069 | 1.000 ± 0.000 |
| OCD | 随机森林 | 0.787 ± 0.150 | 0.831 ± 0.077 | 0.721 ± 0.104 | 0.751 ± 0.073 | 0.933 ± 0.109 |
| OCD | MLP | 0.703 ± 0.073 | 0.836 ± 0.076 | 0.733 ± 0.105 | 0.771 ± 0.091 | 0.919 ± 0.102 |
| PPMI | SVM | 0.565 ± 0.037 | 0.163 ± 0.365 | 0.386 ± 0.169 | 0.138 ± 0.308 | 0.200 ± 0.447 |
| PPMI | 随机森林 | 0.571 ± 0.044 | 0.782 ± 0.026 | 0.661 ± 0.025 | 0.702 ± 0.016 | 0.885 ± 0.077 |
| PPMI | MLP | 0.547 ± 0.041 | 0.719 ± 0.114 | 0.613 ± 0.084 | 0.701 ± 0.028 | 0.766 ± 0.208 |

交接包包含本目录的 `.py` 代码、`README.md`、`pyproject.toml`、`uv.lock`、`.python-version`，以及
`preprocessing/run_20261018_155058_857116/`、
`inner_splits/run_20261018_155058_857116/` 和上述两个结果目录。
MLP 的 ADNI-fMRI 第 1 折记录已包含在完整结果目录中。
`preprocessing/` 被 `.gitignore` 排除，不能只导出 Git 仓库。
从已处理数组复现实验不需要原始 `dataset/`；共享原始 MAT 文件前应确认权限。

## 复现顺序

在 `project` 目录使用上述 uv 环境。
现有完整结果可直接写报告；需要重新运行时执行：

```powershell
uv sync --locked
uv run python -X utf8 prepare_inner_splits.py
uv run python -X utf8 tune.py --all
uv run python -X utf8 mlp.py
```

`prepare_inner_splits.py` 检查并复用已有索引；
`tune.py --all` 运行五套数据、两种传统模型、全部五折；
`mlp.py` 运行五套数据五折，兼容的已完成折会复用。
只运行 `uv run python tune.py` 默认仅是 ADNI-fMRI 第 1 折。
`train.py` 是可选的固定参数基线，不是调参前置步骤。
脚本每次写入新的 `results/` 目录，不覆盖旧结果。传统模型全量搜索本机耗时约 43.5 分钟。

## 数据、选择与指标

`config.py` 读取上述预处理目录和外层五折。ADNI 表格为 NC/MCI/AD 三分类，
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

报告图表应使用完整五折汇总并标明结果目录；
此前已查看过部分外层测试结果，本次重跑属于探索性再分析。
