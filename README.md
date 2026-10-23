# 预处理
在已有NumPy、SciPy、scikit-learn的Python环境中，在project目录中打开Notebook并从头运行。dataset文件夹应放在该目录中。
结果保存到当前工作目录下preprocessing中的新run文件夹；preprocessing不存在时自动创建，旧成果不删除。
config.py相对于自身位置读取preprocessing下指定的run目录。使用另一批结果时，只需修改RUN_DIR中的run目录名。
每套数据仅有data.npz（含数组、来源与外层五折索引）及label_mapping.json。
不生成内层划分，不标准化，不训练模型。ADNI三分类是当前方案。


在 VS Code 打开项目文件夹，然后打开终端，按顺序运行：
1. 创建虚拟环境（只需创建一次）
python -m venv .venv
2. 激活环境
.\.venv\Scripts\Activate.ps1
终端前面出现 (.venv)，说明激活成功。
3. 安装项目依赖
python -m pip install -r requirements.txt

python train.py

## 传统模型训练

复用 config.py、features.py、models.py，固定参数，不设置内层验证集或调参。
SVM 使用 StandardScaler + RBF SVC（C=1，gamma=scale）；随机森林使用200棵树。
每折新建模型，随机种子42，沿用已保存的外层索引。
fMRI 按样本提取4005维脑区相关特征，表格数据直接使用原特征。
SVM 的标准化仅在每折训练集拟合；随机森林不标准化。

在 project 目录运行，先验证 PPMI、SVM、第1折：

```powershell
python train.py --datasets PPMI --models svm --folds 1
```

运行五套数据、SVM和随机森林、全部五折（共50次训练）：

```powershell
python train.py
```

每次运行新建 results/run_时间戳/，保存 metrics.csv 和 predictions.csv。
前者记录每折 Accuracy、Macro-Precision、Macro-Recall、Macro-F1（0到1）；
后者记录数据集、模型、折号、样本编号、真实标签和预测标签。
宏平均包括该任务的全部类别，未预测到某类时对应精确率按0计算。
标签编码沿用各数据目录的 label_mapping.json。不保存模型文件或绘图。

## 准备内层划分（不训练）

在 project 目录运行 `python prepare_inner_splits.py`。
复用 config.py 读取的原数据与外层五折，不修改预处理结果。
每个外层训练集生成固定种子42的三折内层划分，SVM、随机森林共用；
另为 MLP 生成固定约20%的验证集。OCD 始终按重复组隔离。
重复运行复用已保存索引；已有索引与当前外层划分不一致时检查报错。
此步骤不改动 train.py，原训练脚本仍运行固定参数基线。

输出到 `inner_splits/<原预处理run目录名>/`：每套数据一个 NPZ，
以及 `class_counts.csv`（每部分样本数、占外层训练集比例、各类数量；
class_0 到 class_3 对应原 label_mapping，任务不存在的类别列记为0）。
全部索引均指向完整 X 的行号，不是外层训练集内部的局部行号。

例如读取 ADNI 第1个外层折、第1个内层折：
```python
import numpy as np
from prepare_inner_splits import OUTPUT_DIR

with np.load(OUTPUT_DIR / "ADNI_3class.npz", allow_pickle=False) as splits:
    train_idx = splits["fold_1_cv_1_train_idx"]  # SVM、随机森林共用
    val_idx = splits["fold_1_cv_1_val_idx"]
    mlp_train_idx = splits["fold_1_mlp_train_idx"]
    mlp_val_idx = splits["fold_1_mlp_val_idx"]
```
