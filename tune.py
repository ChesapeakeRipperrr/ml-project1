"""传统模型粗搜、单轮细搜和 one-standard-error 选择；默认只跑 ADNI_90_120_fMRI 第1折。"""

import argparse
from datetime import datetime
from itertools import product
import json
from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

from config import DATASETS, PROJECT_DIR, RUN_DIR, load_dataset
from features import make_features
from models import build_model
from prepare_inner_splits import OUTPUT_DIR as INNER_DIR, SEED, check_indices
from train import save_csv


def coarse_candidates(model_name):
    """列表顺序也是所有剩余同分情形的固定选择顺序。"""
    if model_name == "svm":
        return [dict(C=c, gamma=g) for c, g in product(
            [0.01, 0.1, 1, 10, 100], ["scale", 0.001, 0.01, 0.1],
        )]
    return [dict(max_depth=d, min_samples_leaf=l, max_features=f)
            for d, l, f in product([None, 5, 10, 20], [1, 2, 4], ["sqrt", 0.3])]


def fine_candidates(model_name, best, coarse):
    """只围绕粗搜最高均值配置细搜一轮，每次只改变一个参数。"""
    changes = []
    if model_name == "svm":
        changes.extend(("C", v) for v in [best["C"] / 3, best["C"] * 3])
        if best["gamma"] != "scale":
            changes.extend(("gamma", v) for v in [best["gamma"] / 3, best["gamma"] * 3])
    else:
        if best["max_depth"] is not None:
            changes.extend(("max_depth", best["max_depth"] + v) for v in [-2, 2])
        changes.extend(("min_samples_leaf", best["min_samples_leaf"] + v) for v in [-1, 1])
    candidates = []
    for parameter, value in changes:
        if value <= 0:
            continue
        candidate = dict(best)
        candidate[parameter] = value
        if candidate not in coarse and candidate not in candidates:
            candidates.append(candidate)
    return candidates


def model_with_params(model_name, params):
    model = build_model(model_name, seed=SEED)
    if model_name == "svm":
        model.set_params(**{f"svc__{key}": value for key, value in params.items()})
    else:
        model.set_params(**params)
    return model


def score_candidates(model_name, candidates, stage, X, y, cv, labels):
    results = []
    for number, params in enumerate(candidates, 1):
        scores = []
        for train_idx, val_idx in cv:
            # 新建整个流程，Scaler 只在这个内层训练部分 fit。
            model = model_with_params(model_name, params)
            model.fit(X[train_idx], y[train_idx])
            predicted = model.predict(X[val_idx])
            scores.append(f1_score(y[val_idx], predicted, labels=labels,
                                   average="macro", zero_division=0))
        results.append({"params": params, "stage": stage, "scores": scores,
                        "mean": float(np.mean(scores)),
                        "std": float(np.std(scores, ddof=1))})
        if number % 5 == 0 or number == len(candidates):
            print(f"  {model_name} {stage}: {number}/{len(candidates)}", flush=True)
    return results


def select_one_se(model_name, results):
    """使用最高均值配置的样本标准差/√3，先筛选，再按复杂度偏好选择。"""
    best = max(range(len(results)), key=lambda i: results[i]["mean"])
    threshold = results[best]["mean"] - results[best]["std"] / np.sqrt(3)
    eligible = [i for i, row in enumerate(results) if row["mean"] >= threshold]

    def preference(i):
        row = results[i]
        params = row["params"]
        if model_name == "svm":
            return (params["C"], row["stage"] != "coarse", i)
        depth = params["max_depth"]
        return (depth is None, depth if depth is not None else float("inf"),
                -params["min_samples_leaf"], i)

    return min(eligible, key=preference), best, threshold, eligible


def run_search(dataset_names, model_names, fold_numbers):
    output = PROJECT_DIR / "results" / datetime.now().strftime("search_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    candidate_rows, metric_rows, prediction_rows = [], [], []
    total_start = perf_counter()
    for name in dataset_names:
        data = load_dataset(name)
        with np.load(INNER_DIR / f"{name}.npz", allow_pickle=False) as file:
            inner = {key: file[key] for key in file.files}
        check_indices(name, data, inner)
        X = make_features(data["X"], data["data_type"])
        y = data["y"]
        labels = list(data["label_mapping"].values())
        for fold in fold_numbers:
            outer = data["folds"][fold - 1]
            cv = [(inner[f"fold_{fold}_cv_{i}_train_idx"],
                   inner[f"fold_{fold}_cv_{i}_val_idx"]) for i in range(1, 4)]
            for model_name in model_names:
                start = perf_counter()
                print(f"开始 {name} | {model_name} | 外层第{fold}折", flush=True)
                coarse = coarse_candidates(model_name)
                results = score_candidates(model_name, coarse, "coarse", X, y, cv, labels)
                coarse_best = max(results, key=lambda row: row["mean"])["params"]
                fine = fine_candidates(model_name, coarse_best, coarse)
                results.extend(score_candidates(model_name, fine, "fine", X, y, cv, labels))
                selected, best, threshold, eligible = select_one_se(model_name, results)
                params = results[selected]["params"]

                # 参数至此确定；外层测试数据只在最终重训后用于评估。
                model = model_with_params(model_name, params)
                train_idx, test_idx = outer["outer_train_idx"], outer["outer_test_idx"]
                model.fit(X[train_idx], y[train_idx])
                predicted = model.predict(X[test_idx])
                precision, recall, f1, _ = precision_recall_fscore_support(
                    y[test_idx], predicted, labels=labels, average="macro", zero_division=0,
                )
                elapsed = perf_counter() - start
                common = {"dataset": name, "model": model_name, "fold": fold}
                for i, row in enumerate(results):
                    candidate_rows.append({
                        **common, "candidate": i + 1, "stage": row["stage"],
                        "params": json.dumps(row["params"], sort_keys=True),
                        "inner_f1_1": row["scores"][0], "inner_f1_2": row["scores"][1],
                        "inner_f1_3": row["scores"][2], "mean_macro_f1": row["mean"],
                        "std_macro_f1": row["std"], "one_se_threshold": threshold,
                        "eligible": i in eligible, "selected": i == selected,
                    })
                metric_rows.append({
                    **common, "seed": SEED, "source_run": RUN_DIR.name,
                    "params": json.dumps(params, sort_keys=True),
                    "candidate": selected + 1, "n_candidates": len(results),
                    "inner_best_mean": results[best]["mean"],
                    "inner_best_se": results[best]["std"] / np.sqrt(3),
                    "inner_selected_mean": results[selected]["mean"],
                    "n_train": len(train_idx), "n_test": len(test_idx),
                    "accuracy": accuracy_score(y[test_idx], predicted),
                    "macro_precision": precision, "macro_recall": recall, "macro_f1": f1,
                    "elapsed_seconds": elapsed,
                })
                for index, label in zip(test_idx, predicted):
                    prediction_rows.append({**common, "sample_id": data["sample_id"][index],
                                            "y_true": int(y[index]), "y_pred": int(label)})
                save_csv(output / "candidates.csv", candidate_rows)
                save_csv(output / "metrics.csv", metric_rows)
                save_csv(output / "predictions.csv", prediction_rows)
                print(f"完成：{elapsed:.1f}秒，选定{params}，测试Macro-F1={f1:.4f}", flush=True)
    print(f"本次总耗时：{perf_counter() - total_start:.1f}秒；结果：{output}", flush=True)
    if len(dataset_names) == 1 and fold_numbers == [1]:
        estimate = 25 * sum(row["elapsed_seconds"] for row in metric_rows)
        print(f"按{dataset_names[0]}单折线性外推，五数据集五折约{estimate / 60:.1f}分钟；"
              "fMRI特征维数、候选数量及机器负载不同，实际可能明显偏离。", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=["ADNI_90_120_fMRI"])
    parser.add_argument("--models", nargs="+", choices=["svm", "random_forest"],
                        default=["svm", "random_forest"])
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=[1])
    parser.add_argument("--all", action="store_true", help="显式运行五数据集、全部五折")
    args = parser.parse_args()
    names = list(DATASETS) if args.all else args.datasets
    folds = list(range(1, 6)) if args.all else args.folds
    run_search(names, args.models, folds)
