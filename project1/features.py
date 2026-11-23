"""复用已有预处理结果，生成传统分类模型使用的二维特征。"""

import numpy as np

from config import DATASETS, load_dataset


def make_stat_features(X):
    """每个 fMRI 样本独立计算90个脑区的均值、标准差，共180维。"""
    if X.ndim != 3 or X.shape[1] != 90:
        raise ValueError("统计特征要求输入为（记录数，90，时间点数）")
    values = np.asarray(X, dtype=np.float64)
    return np.concatenate([values.mean(axis=2), values.std(axis=2)], axis=1)


def make_features(X, data_type):
    """表格返回原特征；fMRI 返回每条记录的4005维脑区相关特征。

    data_type 使用 config.py 中的 "tabular" 或 "fmri"。
    不修改 X，不执行标准化、PCA 或特征选择。
    """
    if data_type == "tabular":
        return X
    if data_type != "fmri":
        raise ValueError(f"未知数据类型：{data_type}，应为 tabular 或 fmri")
    if X.ndim != 3 or X.shape[1] != 90 or X.shape[2] < 2:
        raise ValueError("fMRI 的形状应为（记录数，90，时间点数），且至少有2个时间点")

    # 只取上三角，不包含对角线；90×89÷2 = 4005。
    upper = np.triu_indices(90, k=1)
    features = np.empty((len(X), len(upper[0])), dtype=np.float64)

    for i, sample in enumerate(X):
        if not np.isfinite(sample).all():
            raise ValueError(f"第{i + 1}条fMRI记录包含 NaN 或无穷值")

        # 每行是一个脑区的时间序列；所有时间点相同则无法计算相关系数。
        constant = np.all(sample == sample[:, :1], axis=1)
        if constant.any():
            regions = (np.flatnonzero(constant) + 1).tolist()
            raise ValueError(f"第{i + 1}条fMRI记录存在恒定序列，脑区编号：{regions}")

        correlation = np.corrcoef(sample)
        if not np.isfinite(correlation).all():
            raise ValueError(f"第{i + 1}条fMRI记录的相关矩阵出现非有限结果")
        features[i] = correlation[upper]

    return features


if __name__ == "__main__":
    # 直接调用已有加载函数，只验证形状，不保存新数据或开始训练。
    for name in DATASETS:
        data = load_dataset(name)
        X = data["X"]
        features = make_features(X, data["data_type"])
        expected_shape = X.shape if data["data_type"] == "tabular" else (len(X), 4005)
        assert features.shape == expected_shape, f"{name}特征形状不符"
        print(f"{name}：{X.shape} → {features.shape}，验证通过")
