# Project 2：分类实验

所有命令在项目根目录执行。BERT/linear 默认跑五套数据五折，GCN 默认跑三个 fMRI 数据集五折。

## 文件职责

```text
project2/
├── settings.py           # 路径与默认参数
├── data.py               # 复用数据、划分和折内预处理
├── model.py              # BERT、逐维/脑区编码、Prompt、分类头
├── tune.py               # 共用训练工具与内层调参
├── train.py              # BERT/linear 统一运行入口
├── download_model.py     # 独立下载 BERT 权重
├── gcn.py / gcn_train.py  # GCN 模型、构图与独立入口
└── bert_no_pca_data.py    # 历史 pickle 导入路径，保留即可
```

共用根目录的 `config.py`、`features.py`、`evaluation.py` 和 `prepare_inner_splits.py`。

## 安装与运行

```powershell
uv sync --locked
# 仅 BERT 需要；已有 pretrained/bert-tiny/ 时跳过
uv run python -m project2.download_model
```

常用实验命令：

```powershell
# BERT + PCA（默认模式）
uv run python -m project2.train --pca --device cpu
# BERT，无 PCA
uv run python -m project2.train --no-pca --device cpu
# BERT + PCA，内层搜索 3×2 个组合
uv run python -m project2.train --pca --tune --pca-grid 16 32 64 --lr-grid 0.0003 0.001 --device cpu
# PCA 后直接线性分类
uv run python -m project2.train --model linear --device cpu
# GCN，无 PCA、无 Prompt，仅支持 fMRI
uv run python -m project2.gcn_train --device cpu
```

`--no-pca` 仅支持 BERT 固定参数训练，不能与 `--tune` 或 `--model linear` 混用。
BERT 无 Prompt 对照使用 `--prompt-length 0`；类别加权使用 `--class-weight balanced`，默认 `none`。
可用 `--datasets PPMI --folds 1` 限定运行范围；其他默认参数见 `settings.py`。
GPU 需可用的 CUDA 环境，再指定 `--device cuda`。

一折两轮 smoke（不用于正式报告）：
```powershell
uv run python -m project2.train --no-pca --datasets ADNI_3class --folds 1 --max-epochs 2 --smoke --device cpu
```

恢复运行：保留全部原参数，再增加 `--resume` 和实际结果目录，例如：
```powershell
uv run python -m project2.train --no-pca --device cpu --resume "results/project2_bert_no_pca_实际时间戳"
```
恢复会跳过匹配且完整的已完成折，未完成折从头训练；不从某个 epoch 续训。BERT 合并前的旧目录不直接续跑。

## 数据与评估

复用 Project 1 标签、外层五折和内层训练/验证索引。预处理仅在当前训练部分拟合；
内层按验证 AUC 选择参数与轮数，再重新初始化、在完整外层训练集重训，最后测试一次。

- **PCA**：表格原特征或 fMRI 的4005维相关特征 → StandardScaler → PCA → 逐维编码。
- **无 PCA BERT**：表格仅标准化；fMRI 使用对角线为零的90×90相关矩阵，折内标准化后每个脑区生成一个 token。
- **GCN**：每位受试者单独构图，使用正相关 top-k 边和两层 GCN，不跨受试者连边。

BERT 冻结，仅训练输入编码、Soft Prompt 与分类头。无 PCA 的 fMRI 同时改变了编码方式。
报告 AUC、F1、Accuracy、Precision、Recall 的五折均值与样本标准差；指标规则沿用 Project 1。

## 结果与交接

结果保存到 `results/` 下独立的时间戳目录；`smoke` 表示冒烟实验，`.log` 是终端日志。

| 文件 | 用途 |
|---|---|
| `summary.csv` | 五折指标汇总 |
| `metrics.csv` / `predictions.csv` | 逐折指标 / 样本预测概率 |
| `history.csv` | 训练记录，区分内层选择与外层重训 |
| 各折 `candidates.csv` / `config.json` | 候选与选择结果 / 配置 |
| 各折 `checkpoint.pt` / `preprocessor.pkl` | 模型 / 配套预处理器 |
| 各折 `expected.json` / `completed.json` | 恢复匹配与文件完整性记录 |

PCA 的 `train_loss` 为训练批次损失；无 PCA BERT/GCN 的 `train_loss`、`val_loss` 为 eval 模式损失，另存 `optimization_loss`。
交接需包含三个 uv 环境文件、`project2/`、上述共用代码、匹配的 `preprocessing/` 和 `inner_splits/`；
免下载模型时附带 `pretrained/bert-tiny/`，需要结果或恢复时附带对应结果目录。不打包 `.venv/`。
