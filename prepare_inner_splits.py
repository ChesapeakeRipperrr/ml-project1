"""只准备并检查内层全局索引，不提取特征、不训练模型。"""

import csv

import numpy as np
from sklearn.model_selection import (
    StratifiedGroupKFold, StratifiedKFold, train_test_split,
)

from config import DATASETS, PROJECT_DIR, RUN_DIR, load_dataset


SEED = 42
OUTPUT_DIR = PROJECT_DIR / "inner_splits" / RUN_DIR.name


def make_cv_splits(train_idx, y, groups, n_splits):
    """只在外层训练集内划分，再把局部行号换成完整数据的全局行号。"""
    grouped = len(np.unique(groups[train_idx])) < len(train_idx)
    splitter_class = StratifiedGroupKFold if grouped else StratifiedKFold
    splitter = splitter_class(n_splits=n_splits, shuffle=True, random_state=SEED)
    local_X = np.zeros((len(train_idx), 1))
    splits = splitter.split(local_X, y[train_idx], groups[train_idx] if grouped else None)
    return [(np.sort(train_idx[a]), np.sort(train_idx[b])) for a, b in splits]


def make_indices(data):
    """SVM、随机森林共用 cv 索引；MLP 单独使用固定的约20%验证集。"""
    y = data["y"]
    groups = data["duplicate_group_id"]
    saved = {"seed": np.array(SEED)}
    for number, outer in enumerate(data["folds"], 1):
        prefix = f"fold_{number}"
        train_idx = outer["outer_train_idx"]
        # 一并保存外层索引，供后续读取时确认与当前数据配置对应。
        saved[f"{prefix}_outer_train_idx"] = train_idx
        saved[f"{prefix}_outer_test_idx"] = outer["outer_test_idx"]
        for inner, (train, val) in enumerate(make_cv_splits(train_idx, y, groups, 3), 1):
            saved[f"{prefix}_cv_{inner}_train_idx"] = train
            saved[f"{prefix}_cv_{inner}_val_idx"] = val

        grouped = len(np.unique(groups[train_idx])) < len(train_idx)
        if grouped:
            # 固定取分层分组五折中的第1折作为验证集，比例允许近似20%。
            train, val = make_cv_splits(train_idx, y, groups, 5)[0]
        else:
            train, val = train_test_split(
                train_idx, test_size=0.2, stratify=y[train_idx], random_state=SEED,
            )
        saved[f"{prefix}_mlp_train_idx"] = np.sort(train)
        saved[f"{prefix}_mlp_val_idx"] = np.sort(val)
    return saved


def check_pair(train, val, outer_train, outer_test, y, groups):
    """检查全局索引、互斥覆盖、类别齐全和重复组隔离。"""
    for indices in (train, val):
        assert indices.ndim == 1 and np.issubdtype(indices.dtype, np.integer)
        assert len(indices) == len(np.unique(indices))
        assert np.all((indices >= 0) & (indices < len(y)))
        assert np.array_equal(np.unique(y[indices]), np.unique(y))
        assert not np.intersect1d(indices, outer_test).size
        assert not np.intersect1d(groups[indices], groups[outer_test]).size
    assert not np.intersect1d(train, val).size
    assert np.array_equal(np.sort(np.r_[train, val]), np.sort(outer_train))
    assert not np.intersect1d(groups[train], groups[val]).size


def check_indices(name, data, saved):
    """检查所有划分，并返回每个训练/验证部分的类别分布。"""
    y = data["y"]
    groups = data["duplicate_group_id"]
    rows = []
    assert saved["seed"].item() == SEED
    for number, outer in enumerate(data["folds"], 1):
        prefix = f"fold_{number}"
        for part in ("outer_train_idx", "outer_test_idx"):
            assert np.array_equal(saved[f"{prefix}_{part}"], outer[part])
        cv_val = []
        for split_name in ("cv_1", "cv_2", "cv_3", "mlp"):
            train = saved[f"{prefix}_{split_name}_train_idx"]
            val = saved[f"{prefix}_{split_name}_val_idx"]
            check_pair(train, val, outer["outer_train_idx"], outer["outer_test_idx"], y, groups)
            if split_name != "mlp":
                cv_val.extend(val.tolist())
            for part, indices in (("train", train), ("val", val)):
                row = {
                    "dataset": name, "outer_fold": number, "split": split_name,
                    "part": part, "n_samples": len(indices),
                    "fraction_of_outer_train": len(indices) / len(outer["outer_train_idx"]),
                }
                for label in range(4):
                    row[f"class_{label}_count"] = int(np.count_nonzero(y[indices] == label))
                rows.append(row)
        # 三折验证集互不重复，合起来恰好覆盖该外层训练集。
        assert np.array_equal(np.sort(cv_val), np.sort(outer["outer_train_idx"]))
    return rows


def prepare_inner_splits():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in DATASETS:
        data = load_dataset(name)
        path = OUTPUT_DIR / f"{name}.npz"
        if path.exists():
            with np.load(path, allow_pickle=False) as file:
                saved = {key: file[key] for key in file.files}
            status = "复用"
        else:
            saved = make_indices(data)
            status = "生成"
        rows.extend(check_indices(name, data, saved))
        if not path.exists():
            np.savez_compressed(path, **saved)
            with np.load(path, allow_pickle=False) as file:
                assert set(file.files) == set(saved)
                assert all(np.array_equal(file[key], value) for key, value in saved.items())
        print(f"{name}：{status}内层索引，5个外层折检查通过")

    with (OUTPUT_DIR / "class_counts.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"索引和类别分布保存至：{OUTPUT_DIR}")


if __name__ == "__main__":
    prepare_inner_splits()
