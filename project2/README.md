# Project 2：Soft Prompt + 冻结 BERT

所有命令在项目根目录执行，统一使用 uv。

## 结构
project/
├── pyproject.toml / uv.lock / .python-version  # 共用环境
├── config.py                 # Project 1 数据与外层五折
├── features.py               # 表格/fMRI 基础特征
├── evaluation.py             # 五项指标、预测记录与汇总
├── prepare_inner_splits.py    # 已有内层索引工具，data.py 引用其路径
├── preprocessing/            # 已处理数据
├── inner_splits/             # 已保存训练/验证索引
├── project2/
│   ├── __init__.py
│   ├── settings.py           # 路径、模型标识、默认参数
│   ├── download_model.py     # 独立联网下载模型
│   ├── data.py               # 数据读取、折内 StandardScaler/PCA
│   ├── model.py              # 数值编码、Prompt、冻结 BERT、线性分类头
│   ├── train.py              # 选轮数、重训、评估、逐折恢复
│   └── README.md
├── pretrained/bert-tiny/      # 本地模型权重
└── results/                  # 各次运行独立保存

## 安装与运行
安装 uv 后同步依赖；已有本地模型时跳过下载命令：
uv sync --locked
uv run python -m project2.download_model

模型为 `google/bert_uncased_L-2_H-128_A-2`，保存到 `pretrained/bert-tiny/`。
训练只加载本地权重，不自动下载。

一折冒烟（内层最多两轮，外层按选定轮数重训；结果标记 smoke，不用于正式报告）：
uv run python -m project2.train --datasets ADNI_3class --folds 1 --device cpu --max-epochs 2 --smoke

正式五数据集五折（默认选择全部数据集与五折）：
uv run python -m project2.train --device cpu

恢复上述正式运行：将路径替换为实际目录，并保持原运行参数一致。
uv run python -m project2.train --device cpu --resume "results/project2_实际时间戳"

恢复仅跳过配置、索引与文件完整性匹配的已完成折；未完成折从头训练，不支持从某个 epoch 续训。
旧格式 smoke 结果不能直接恢复。恢复自定义运行时，也需原样带上数据集、折数、smoke 等参数。

无 Prompt 对照（其余默认设置不变，另建结果目录）：
uv run python -m project2.train --device cpu --prompt-length 0

代码支持 `--device auto`（默认）、`cpu`、`cuda` 或 `cuda:0`。
当前环境为 CPU 版 PyTorch；GPU 需另行配置兼容的 CUDA 版 PyTorch、NVIDIA GPU 和驱动，仅指定 `cuda` 不会安装这些组件。

## 训练流程
复用 Project 1 数据、标签、外层五折和已有 MLP 内层训练/验证索引，不重新划分。
表格使用原特征，fMRI 使用已有 4005 维相关特征。
每折先仅在内层训练集拟合 StandardScaler/PCA，以验证 AUC 早停并选择训练轮数；
再重设种子、重新初始化模型，在完整外层训练集重新拟合预处理并重训，最后评估外层测试集。
PCA 维数为 `min(配置上限, 特征数, 当前训练样本数−1)`。

仅训练数值编码器、Soft Prompt 和线性分类头，BERT 参数冻结并保持 eval 模式。
默认 seed=42、PCA上限32、Prompt长度8、batch size=16、学习率1e-3、weight decay=1e-4、最多100轮、patience=15。
评价沿用 AUC、F1、Accuracy、Precision、Recall：二分类标签1为正类，多分类 AUC 为宏平均 OvR，F1/Precision/Recall 用 macro；汇总为五折均值与样本标准差。

## 输出与交接

每次运行生成 `results/project2_时间戳/`；冒烟目录为 `project2_smoke_时间戳/`。
运行目录包含 `config.json`、`history.csv`、`metrics.csv`、`predictions.csv`、`summary.csv`，逐折更新汇总。
每个 `数据集/fold_N/` 包含配置、训练记录、指标、预测、`checkpoint.pt`、`preprocessor.pkl`、`expected.json` 和 `completed.json`。
记录区分 `inner_selection` 与 `outer_refit`；配置及指标包含选定轮数、seed、设备和模型标识。

交接必需：三个 uv 环境文件、`project2/`、上述四个根目录共用 Python 文件、
`preprocessing/run_20261018_155058_857116/` 和匹配的 `inner_splits/`。
免下载模型时附带 `pretrained/bert-tiny/`；交接结果或恢复运行时附带对应结果目录。
不打包 `.venv/`，不使用历史 `requirements.txt` 安装。
