"""复用 Project 1 数据与划分；仅在显式调用时读取或拟合。"""

from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_array, check_is_fitted

from config import load_dataset
from features import make_features
from prepare_inner_splits import OUTPUT_DIR as INNER_DIR

from .settings import PCA_MAX_COMPONENTS, SEED


def load_dataset_features(name):
    """返回原数据字典，X 替换为基础特征；保留样本顺序和元数据。"""
    data = load_dataset(name)
    X = np.asarray(make_features(data["X"], data["data_type"]), dtype=np.float64)
    y = np.asarray(data["y"], dtype=np.int64)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
        raise ValueError("特征须为二维、标签须为一维，且样本数一致")
    classes = np.array(sorted(data["label_mapping"].values()), dtype=np.int64)
    return {**data, "X": X, "y": y, "classes": classes}


def load_fold_indices(name, data, fold_number):
    """直接复用已确认的划分"""
    if not isinstance(fold_number, (int, np.integer)) or not 1 <= fold_number <= 5:
        raise ValueError("fold_number 必须为 1 到 5 的整数")
    path = INNER_DIR / f"{name}.npz"
    command = "uv run python -X utf8 prepare_inner_splits.py"
    if not path.is_file():
        raise FileNotFoundError(f"缺少内层索引：{path}。请先执行：{command}")
    prefix = f"fold_{fold_number}"
    keys = {
        "inner_train": f"{prefix}_mlp_train_idx",
        "inner_val": f"{prefix}_mlp_val_idx",
    }
    with np.load(path, allow_pickle=False) as saved:
        missing = set(keys.values()) - set(saved.files)
        if missing:
            raise ValueError(f"索引文件缺少键 {sorted(missing)}。请检查后执行：{command}")
        indices = {part: saved[key].copy() for part, key in keys.items()}
    outer = data["folds"][fold_number - 1]
    for part in ("outer_train", "outer_test"):
        indices[part] = outer[f"{part}_idx"].copy()
    for part, values in indices.items():
        if values.ndim != 1 or not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"{part} 须为一维整数索引")
    return indices


class StandardScalerPCA(TransformerMixin, BaseEstimator):
    """显式 fit/transform，可用 pickle 保存；输出始终为 float32。"""

    def __init__(self, max_components=PCA_MAX_COMPONENTS, seed=SEED):
        self.max_components = max_components
        self.seed = seed

    def fit(self, X, y=None):
        X = check_array(X, dtype=np.float64, ensure_min_samples=2)
        if (not isinstance(self.max_components, (int, np.integer))
                or self.max_components < 1):
            raise ValueError("max_components 必须为正整数")
        n_components = min(self.max_components, X.shape[1], len(X) - 1)
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=n_components, svd_solver="randomized",
                        random_state=self.seed)),
        ])
        pipeline.fit(X)
        self.pipeline_ = pipeline
        self.n_components_ = n_components
        self.n_features_in_ = X.shape[1]
        self.n_samples_fit_ = len(X)
        return self

    def transform(self, X):
        check_is_fitted(self, "pipeline_")
        values = self.pipeline_.transform(X)
        return np.ascontiguousarray(values, dtype=np.float32)


@dataclass
class DataPartition:
    """特征、整数标签及其在完整数据中的原始行号。"""
    X: np.ndarray
    y: np.ndarray
    indices: np.ndarray


def prepare_fold(data, indices, stage, max_components=PCA_MAX_COMPONENTS):
    """每次新建并拟合预处理器，返回 (预处理器, 分区字典)。

    stage='inner' 返回 train/val，仅在 inner_train 拟合；
    stage='outer' 返回 train/test，仅在 outer_train 拟合。
    调用 outer 阶段应在验证集选定训练轮数后进行。
    """
    if stage == "inner":
        parts = {"train": "inner_train", "val": "inner_val"}
    elif stage == "outer":
        parts = {"train": "outer_train", "test": "outer_test"}
    else:
        raise ValueError("stage 必须为 inner 或 outer")
    preprocessor = StandardScalerPCA(max_components=max_components)
    preprocessor.fit(data["X"][indices[parts["train"]]])
    partitions = {}
    for part, source in parts.items():
        rows = indices[source]
        partitions[part] = DataPartition(
            X=preprocessor.transform(data["X"][rows]),
            y=np.asarray(data["y"][rows], dtype=np.int64),
            indices=rows.copy(),
        )
    return preprocessor, partitions
