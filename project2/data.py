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


def load_dataset_features(name, pca=True):
    """返回原数据字典，X 替换为基础特征；保留样本顺序和元数据。"""
    data = load_dataset(name)
    X = np.asarray(make_features(data["X"], data["data_type"]) if pca else
                   base_features(data["X"], data["data_type"]), dtype=np.float64)
    y = np.asarray(data["y"], dtype=np.int64)
    if X.ndim not in (2, 3) or y.ndim != 1 or len(X) != len(y):
        raise ValueError("特征须为二维或脑区矩阵，标签须为一维，且样本数一致")
    classes = np.array(sorted(data["label_mapping"].values()), dtype=np.int64)
    return {**data, "raw_shape": list(data["X"].shape), "X": X, "y": y, "classes": classes}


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


def prepare_fold(data, indices, stage, max_components=PCA_MAX_COMPONENTS, pca=True):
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
    preprocessor = StandardScalerPCA(max_components=max_components) if pca else NoPCAPreprocessor(data["data_type"])
    fit = preprocessor.fit if pca else preprocessor.fit_features
    transform = preprocessor.transform if pca else preprocessor.transform_features
    fit(data["X"][indices[parts["train"]]])
    partitions = {}
    for part, source in parts.items():
        rows = indices[source]
        partitions[part] = DataPartition(
            X=transform(data["X"][rows]),
            y=np.asarray(data["y"][rows], dtype=np.int64),
            indices=rows.copy(),
        )
    return preprocessor, partitions


def base_features(X, data_type):
    values = np.asarray(X, dtype=np.float64)
    if values.ndim not in (2, 3) or values.shape[0] == 0 or not np.isfinite(values).all():
        raise ValueError("输入必须非空且不含 NaN 或无穷值")
    if data_type == "tabular":
        if values.ndim != 2 or values.shape[1] < 1:
            raise ValueError("表格输入须为 [N,d]，d>=1")
        return values
    if data_type != "fmri":
        raise ValueError(f"未知数据类型：{data_type}")
    if values.ndim != 3 or values.shape[1] != 90 or values.shape[2] < 2:
        raise ValueError("fMRI 输入须为 [N,90,T]，T>=2")
    matrices = np.empty((len(values), 90, 90), dtype=np.float64)
    for i, sample in enumerate(values):
        if np.any(np.all(sample == sample[:, :1], axis=1)):
            raise ValueError(f"fMRI 第 {i} 条记录存在恒定脑区时间序列")
        correlation = np.corrcoef(sample)
        if not np.isfinite(correlation).all():
            raise ValueError(f"fMRI 第 {i} 条记录相关矩阵无效")
        np.fill_diagonal(correlation, 0)
        matrices[i] = correlation
    return matrices


class NoPCAPreprocessor(TransformerMixin, BaseEstimator):
    """可直接 fit/transform 原始数据；features 方法用于复用独立相关矩阵缓存。"""

    def __init__(self, data_type):
        self.data_type = data_type

    def _validate_features(self, features):
        values = np.asarray(features, dtype=np.float64)
        valid_shape = (values.ndim == 2 and values.shape[1] > 0) if self.data_type == "tabular" else (
            self.data_type == "fmri" and values.ndim == 3 and values.shape[1:] == (90, 90))
        if not valid_shape or len(values) == 0 or not np.isfinite(values).all():
            raise ValueError("基础特征形状或数值无效")
        return values

    def fit_features(self, features):
        values = self._validate_features(features)
        self.feature_shape_ = values.shape[1:]
        self.n_samples_fit_ = len(values)
        self.scaler_ = StandardScaler().fit(values.reshape(len(values), -1))
        return self

    def transform_features(self, features):
        check_is_fitted(self, "scaler_")
        values = self._validate_features(features)
        if values.shape[1:] != self.feature_shape_:
            raise ValueError("输入特征形状与拟合时不一致")
        result = self.scaler_.transform(values.reshape(len(values), -1)).reshape(values.shape)
        if self.data_type == "fmri":
            result[:, np.arange(90), np.arange(90)] = 0
        return np.ascontiguousarray(result, dtype=np.float32)

    def fit(self, X, y=None):
        return self.fit_features(base_features(X, self.data_type))

    def transform(self, X):
        return self.transform_features(base_features(X, self.data_type))

