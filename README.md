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

## 传统模型参数搜索

先在 project 目录运行 `python tune.py`：默认只计时 ADNI_90_120_fMRI 第1个外层折的
SVM、随机森林，不会自动继续全部实验。确认计算安排后才运行 `python tune.py --all`。
也可用 `--datasets PPMI --models svm --folds 1` 指定部分实验。
旧的 train.py 和基线结果保留不变。

搜索直接读取已保存的共用三折内层全局索引，SVM 每次在内层训练集拟合整个
StandardScaler＋RBF SVC 流程。SVM 粗搜 C=[0.01,0.1,1,10,100]、
gamma=['scale',0.001,0.01,0.1]；随机森林固定200棵树，粗搜
max_depth=[None,5,10,20]、min_samples_leaf=[1,2,4]、max_features=['sqrt',0.3]。

仅围绕粗搜平均 Macro-F1 最高配置细搜一轮（同分取固定顺序第一项）：
SVM 的 C 除以/乘以3，数值 gamma 除以/乘以3；gamma 为 scale 则只细搜 C。
随机森林有限深度减/加2，叶节点最少样本数减/加1。
每次只改一个参数，跳过重复及无效值，最多新增4组。

合并粗细候选后，one-standard-error 阈值为最高均值减去该配置的
三折样本标准差（ddof=1）/√3。阈值内 SVM 优先较小 C，同 C 优先粗搜；
随机森林优先有限且较小深度，再优先较大叶节点最少样本数；剩余按候选顺序。
所选流程在全部外层训练集重新拟合，最后一次性评估外层测试集。
搜索不使用外层测试指标作决定，不改变类别权重等其他参数。

结果保存在新的 `results/search_时间戳/`，仅输出三个 CSV：
`candidates.csv` 含参数、三折得分、均值、标准差、筛选阈值和选择标志；
`metrics.csv` 含最终参数、内层得分、四项测试指标和耗时；
`predictions.csv` 含测试样本编号、真实标签及预测标签。
单数据集第1折运行结束后，估时按该数据集单折耗时乘25，各数据集维度和样本量不同，实际耗时可能明显偏离。

## 训练与内层验证诊断

在 project 目录运行 `python diagnose.py`，默认读取上述完整搜索结果
`search_20261023_131838_525113`，覆盖五套数据、两种模型、五个外层折的内层三折。
可用 `--datasets PPMI --folds 1` 先运行一部分；`--source` 指定其他完整搜索目录。

每个外层折固定使用历史选定的参数，比较以下有限方案，不重新调参：
base（原方案）、balanced（仅增加 class_weight='balanced'）、
pca95（标准化后用 PCA 保留95%方差）；fMRI 另比较 stats（90个脑区的均值与
标准差，共180维）。PCA 和 StandardScaler 均仅在内层训练部分拟合。
单独的 PCA 方案不增加类别权重；stats 方案沿用相同分类参数。

输出到新的 `results/diagnostic_时间戳/`：`metrics.csv` 保存每次拟合的训练/验证
Accuracy、Macro-F1、各类召回率、真实/预测类别数量、参数和维度；
`validation_predictions.csv` 保存内层验证预测；`summary.csv` 为每方案15次拟合的
等权均值（五个外层折各三次），含训练验证差距和各类召回率。
recall_0 等编号沿用各数据集 label_mapping，缺少的类别留空。

这是对已有参数的探索性内层比较；参数此前已用这些内层数据选过，验证得分不属于
新的独立性能估计。各折训练记录重叠，汇总标准差只描述波动，不代表15次独立实验。
脚本不评估外层测试集、不自动替换最终模型，保留原结果。
为避免小样本 PCA 的线程调度开销，运行时限制线性代数库为单线程；threadpoolctl
已由 scikit-learn 依赖提供，无需安装额外框架。
