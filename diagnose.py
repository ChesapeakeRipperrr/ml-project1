"""固定已有参数，在相同内层划分中检查训练/验证表现并比较有限改动。"""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from config import DATASETS, PROJECT_DIR, RUN_DIR, load_dataset
from features import make_features, make_stat_features
from prepare_inner_splits import OUTPUT_DIR as INNER_DIR, check_indices
from train import save_csv
from tune import model_with_params


DEFAULT_SOURCE = PROJECT_DIR / "results" / "search_20261023_131838_525113"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def diagnostic_model(name, params, variant):
    """每次返回新模型；所有从数据学习的变换都放进训练流程。"""
    model = model_with_params(name, params)
    if variant == "balanced":
        parameter = "svc__class_weight" if name == "svm" else "class_weight"
        model.set_params(**{parameter: "balanced"})
    if variant == "pca95":
        pca = PCA(n_components=0.95, svd_solver="full")
        if name == "svm":
            model = Pipeline([("scaler", model.named_steps["scaler"]),
                              ("pca", pca), ("svc", model.named_steps["svc"])])
        else:
            model = Pipeline([("scaler", StandardScaler()), ("pca", pca),
                              ("forest", model)])
    return model


def scores(y, predicted, labels, prefix):
    result = {
        f"{prefix}_accuracy": accuracy_score(y, predicted),
        f"{prefix}_macro_f1": f1_score(y, predicted, labels=labels,
                                      average="macro", zero_division=0),
    }
    recalls = recall_score(y, predicted, labels=labels, average=None, zero_division=0)
    # 列名固定，便于五套数据写进同一个CSV；不存在的类别留空。
    for label in range(4):
        result[f"{prefix}_recall_{label}"] = recalls[labels.index(label)] if label in labels else ""
        result[f"{prefix}_true_count_{label}"] = int(np.count_nonzero(y == label))
        result[f"{prefix}_pred_count_{label}"] = int(np.count_nonzero(predicted == label))
    return result


def summarize(rows):
    summary = []
    keys = list(dict.fromkeys((r["dataset"], r["model"], r["variant"]) for r in rows))
    for dataset, model, variant in keys:
        group = [r for r in rows if (r["dataset"], r["model"], r["variant"]) == (dataset, model, variant)]
        train = [r["train_macro_f1"] for r in group]
        val = [r["val_macro_f1"] for r in group]
        row = {"dataset": dataset, "model": model, "variant": variant,
               "n_inner_fits": len(group), "train_macro_f1": np.mean(train),
               "val_macro_f1": np.mean(val), "train_val_gap": np.mean(train) - np.mean(val),
               "val_f1_std_descriptive": np.std(val, ddof=1)}
        for label in range(4):
            for part in ["train", "val"]:
                values = [r[f"{part}_recall_{label}"] for r in group]
                row[f"{part}_recall_{label}"] = np.mean(values) if values[0] != "" else ""
        summary.append(row)
    return summary


def run_diagnostics(source, names, folds):
    selected = read_csv(source / "metrics.csv")
    recorded = read_csv(source / "candidates.csv")
    output = PROJECT_DIR / "results" / datetime.now().strftime("diagnostic_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    rows, predictions = [], []
    start_all = perf_counter()
    for name in names:
        data = load_dataset(name)
        with np.load(INNER_DIR / f"{name}.npz", allow_pickle=False) as file:
            inner = {key: file[key] for key in file.files}
        check_indices(name, data, inner)
        features = {"base": make_features(data["X"], data["data_type"])}
        variants = ["base", "balanced", "pca95"]
        if data["data_type"] == "fmri":
            features["stats"] = make_stat_features(data["X"])
            variants.append("stats")
        y = data["y"]
        labels = list(data["label_mapping"].values())
        for fold in folds:
            for name_model in ["svm", "random_forest"]:
                previous = next(r for r in selected if r["dataset"] == name
                                and r["model"] == name_model and int(r["fold"]) == fold)
                if previous["source_run"] != RUN_DIR.name:
                    raise ValueError("历史参数与当前预处理运行目录不一致")
                params = json.loads(previous["params"])
                old_scores = next(r for r in recorded if r["dataset"] == name
                                  and r["model"] == name_model and int(r["fold"]) == fold
                                  and r["selected"] == "True")
                for variant in variants:
                    X = features["stats"] if variant == "stats" else features["base"]
                    for i in range(1, 4):
                        train = inner[f"fold_{fold}_cv_{i}_train_idx"]
                        val = inner[f"fold_{fold}_cv_{i}_val_idx"]
                        model = diagnostic_model(name_model, params, variant)
                        start = perf_counter()
                        model.fit(X[train], y[train])
                        train_pred = model.predict(X[train])
                        val_pred = model.predict(X[val])
                        common = {"dataset": name, "model": name_model, "outer_fold": fold,
                                  "inner_fold": i, "variant": variant}
                        row = {**common, "params": json.dumps(params, sort_keys=True),
                               "parameter_source": source.name, "n_train": len(train),
                               "n_val": len(val), "n_input_features": X.shape[1],
                               "n_output_features": model.named_steps["pca"].n_components_
                               if variant == "pca95" else X.shape[1],
                               **scores(y[train], train_pred, labels, "train"),
                               **scores(y[val], val_pred, labels, "val"),
                               "elapsed_seconds": perf_counter() - start}
                        if variant == "base":
                            assert np.isclose(row["val_macro_f1"], float(old_scores[f"inner_f1_{i}"]))
                        rows.append(row)
                        for index, label in zip(val, val_pred):
                            predictions.append({**common, "sample_id": data["sample_id"][index],
                                                "y_true": int(y[index]), "y_pred": int(label)})
                    # 按方案保存，保留已完成部分；不拟合或评估外层测试数据。
                    save_csv(output / "metrics.csv", rows)
                    save_csv(output / "validation_predictions.csv", predictions)
                    save_csv(output / "summary.csv", summarize(rows))
                    recent = rows[-3:]
                    print(f"{name} | {name_model} | 外层{fold} | {variant} | "
                          f"训练F1={np.mean([r['train_macro_f1'] for r in recent]):.4f} | "
                          f"验证F1={np.mean([r['val_macro_f1'] for r in recent]):.4f}", flush=True)
    print(f"完成{len(rows)}次内层拟合，耗时{perf_counter() - start_all:.1f}秒；{output}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6)))
    args = parser.parse_args()
    # 限制线性代数线程，避免小矩阵PCA因大量线程调度而变慢。
    with threadpool_limits(limits=1):
        run_diagnostics(args.source.resolve(), args.datasets, args.folds)
