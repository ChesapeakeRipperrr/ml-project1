"""无 PCA 的逐受试者 fMRI 构图与两层 GCN；仅依赖 NumPy/PyTorch。"""

import numpy as np
import torch
from torch import nn


class FMriGraphPreprocessor:
    """每张图独立构造，不拟合跨受试者统计量。

    节点特征：带符号的 90 维相关性向量（对角线置零）。
    边：每个节点最多 top_k 条正相关边，取并集对称化，保留相关系数为权重。
    返回的邻接矩阵已经加自环并执行 D^(-1/2) A D^(-1/2) 归一化。
    """

    def __init__(self, top_k=10):
        if not isinstance(top_k, int) or not 1 <= top_k < 90:
            raise ValueError("top_k 必须为 1 到 89 的整数")
        self.top_k = top_k

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 3 or X.shape[1] != 90 or X.shape[2] < 2 or len(X) == 0:
            raise ValueError("fMRI 输入须为非空 [样本数, 90, 时间点数>=2]")
        if not np.isfinite(X).all():
            raise ValueError("fMRI 输入包含非有限值")
        features, adjacency = [], []
        for sample in X:
            if np.any(np.all(sample == sample[:, :1], axis=1)):
                raise ValueError("脑区存在恒定时间序列，无法计算相关系数")
            correlation = np.corrcoef(sample)
            if not np.isfinite(correlation).all():
                raise ValueError("相关矩阵包含非有限值")
            correlation = np.clip((correlation + correlation.T) / 2, -1, 1)
            np.fill_diagonal(correlation, 0)
            positive = np.maximum(correlation, 0)
            neighbors = np.argsort(-positive, axis=1, kind="stable")[:, :self.top_k]
            mask = np.zeros((90, 90), dtype=bool)
            mask[np.arange(90)[:, None], neighbors] = True
            weights = positive * (mask | mask.T)
            np.fill_diagonal(weights, 1)
            inverse_degree = weights.sum(axis=1) ** -0.5
            normalized = inverse_degree[:, None] * weights * inverse_degree[None, :]
            features.append(correlation)
            adjacency.append(normalized)
        return (np.ascontiguousarray(features, dtype=np.float32),
                np.ascontiguousarray(adjacency, dtype=np.float32))


class SmallGCN(nn.Module):
    """H1=ReLU(A X W1)，H2=ReLU(A H1 W2)，均值池化后分类。"""

    def __init__(self, input_dim, num_classes, hidden_dim=32, dropout=0.3):
        super().__init__()
        if input_dim < 1 or num_classes < 2 or hidden_dim < 1 or not 0 <= dropout < 1:
            raise ValueError("GCN 维数或 dropout 无效")
        self.conv1 = nn.Linear(input_dim, hidden_dim)
        self.conv2 = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, adjacency):
        hidden = self.dropout(torch.relu(self.conv1(torch.bmm(adjacency, x))))
        hidden = torch.relu(self.conv2(torch.bmm(adjacency, hidden)))
        return self.classifier(self.dropout(hidden.mean(dim=1)))
