"""传统模型按内层 AUC 粗搜、单轮细搜和 one-SE 选择；默认只跑 ADNI_90_120_fMRI 第1折。"""

import argparse
from datetime import datetime
from itertools import product
import json
from time import perf_counter

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.pipeline import Pipeline

from config import DATASETS, PROJECT_DIR, RUN_DIR, load_dataset
from evaluation import classification_metrics, model_scores, prediction_rows, summarize_metrics
from features import make_features, make_stat_features
from models import build_model
from prepare_inner_splits import OUTPUT_DIR as INNER_DIR, SEED, check_indices
from train import save_csv


def coarse_candidates(model_name, dataset_name=None):
    """固定各数据集的候选方案；列表顺序也是剩余同分时的选择顺序。"""
    if model_name == "svm":
        c_values = [0.01, 0.1, 1, 10, 100]
        gamma_values = ["scale", 0.001, 0.01, 0.1]
        if dataset_name == "FTD_90_200_fMRI":
            c_values = [0.001] + c_values
            gamma_values = ["scale", 0.0001, 0.001, 0.01, 0.1]
        base = []
        for c, gamma in product(c_values, gamma_values):
            base.append({"C": c, "gamma": gamma})
    else:
        depths, leaves = [None, 5, 10, 20], [1, 2, 4]
        if dataset_name == "FTD_90_200_fMRI":
            depths, leaves = [3, 5, 10, 20], [2, 4, 8]
        base = []
        for depth, leaf, feature_count in product(depths, leaves, ["sqrt", 0.3]):
            base.append({
                "max_depth": depth,
                "min_samples_leaf": leaf,
                "max_features": feature_count,
            })
    # 未传数据集名称时保留原始接口，供历史结果核对使用。
    if dataset_name is None:
        return base
    weights, feature_sets, select_sizes = [None], ["base"], ["all"]
    if dataset_name == "PPMI" or (dataset_name == "ADNI_3class" and model_name == "random_forest"):
        weights = [None, "balanced"]
    if dataset_name == "ADNI_90_120_fMRI":
        select_sizes = ["all", 50, 100, 200]
        if model_name == "svm":
            weights = [None, "balanced"]
    if dataset_name == "OCD_90_200_fMRI" and model_name == "svm":
        feature_sets = ["base", "stats"]
    candidates = []
    for params in base:
        for weight, feature_set, select_k in product(weights, feature_sets, select_sizes):
            candidates.append({
                **params,
                "class_weight": weight,
                "feature_set": feature_set,
                "select_k": select_k,
            })
    return candidates


def fine_candidates(model_name, best, coarse):
    """只围绕粗搜最高均值配置细搜一轮，每次只改变一个参数。"""
    changes = []
    if model_name == "svm":
        for value in [best["C"] / 3, best["C"] * 3]:
            changes.append(("C", value))
        if best["gamma"] != "scale":
            for value in [best["gamma"] / 3, best["gamma"] * 3]:
                changes.append(("gamma", value))
    else:
        if best["max_depth"] is not None:
            for delta in [-2, 2]:
                changes.append(("max_depth", best["max_depth"] + delta))
        for delta in [-1, 1]:
            changes.append(("min_samples_leaf", best["min_samples_leaf"] + delta))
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
    # 元数据不传给分类器；监督式连接筛选和Scaler都在各训练折内fit。
    classifier_params = dict(params)
    classifier_params.pop("feature_set", None)
    k = classifier_params.pop("select_k", "all")
    model = build_model(model_name, seed=SEED)
    if model_name == "svm":
        model.set_params(**{f"svc__{key}": value for key, value in classifier_params.items()})
        if k != "all":
            # 先在训练折内筛选特征，再在同一折拟合标准化与 SVM。
            steps = [("select", SelectKBest(f_classif, k=k))]
            steps.extend(model.steps)
            model = Pipeline(steps)
    else:
        model.set_params(**classifier_params)
        if k != "all":
            model = Pipeline([
                ("select", SelectKBest(f_classif, k=k)),
                ("forest", model),
            ])
    return model


def candidate_features(features, params):
    """相关特征和统计特征按样本独立计算；候选决定使用哪一套。"""
    if isinstance(features, dict):
        return features[params.get("feature_set", "base")]
    return features


def score_candidates(model_name, candidates, stage, X, y, cv, labels):
    """各候选使用相同内层三折，按每折完整验证集的 AUC 评分。"""
    results = []
    for number, params in enumerate(candidates, 1):
        candidate_X = candidate_features(X, params)
        scores = []
        for train_idx, val_idx in cv:
            # 新建整个流程，Scaler 只在这个内层训练部分 fit。
            model = model_with_params(model_name, params)
            model.fit(candidate_X[train_idx], y[train_idx])
            predicted = model.predict(candidate_X[val_idx])
            continuous, score_type = model_scores(model, candidate_X[val_idx], model_name, labels)
            validation_metrics = classification_metrics(
                y[val_idx], predicted, continuous, labels, score_type,
            )
            scores.append(validation_metrics["auc"])
        results.append({"params": params, "stage": stage, "scores": scores,
                        "mean": float(np.mean(scores)),
                        "std": float(np.std(scores, ddof=1))})
        if number % 5 == 0 or number == len(candidates):
            print(f"  {model_name} {stage}: {number}/{len(candidates)}", flush=True)
    return results


def select_one_se(model_name, results):
    """使用最高平均 AUC 配置的样本标准差/√3，先筛选，再按原复杂度偏好选择。"""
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


def save_summary(metric_rows, output):
    """汇总已完成外层折的五项指标，使用各折等权均值和样本标准差。"""
    summary = summarize_metrics(metric_rows)
    save_csv(output / "summary.csv", summary)

    print("\n外层指标汇总：已完成折等权平均，范围0～1；不足5折时不代表五折结果。")
    print("数据集 | 模型 | AUC | F1 | Accuracy | Precision | Recall | 折数")
    for row in summary:
        values = []
        for metric in ["auc", "f1", "accuracy", "precision", "recall"]:
            values.append(f"{row[metric + '_mean']:.4f}")
        print(" | ".join([row["dataset"], row["model"], *values, str(row["n_folds"])]))
    print(f"汇总表保存至：{output / 'summary.csv'}", flush=True)
    return summary


def run_search(dataset_names, model_names, fold_numbers):
    output = PROJECT_DIR / "results" / datetime.now().strftime("search_auc_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    candidate_rows, metric_rows, predictions = [], [], []
    total_start = perf_counter()
    for name in dataset_names:
        data = load_dataset(name)
        with np.load(INNER_DIR / f"{name}.npz", allow_pickle=False) as file:
            inner = {key: file[key] for key in file.files}
        check_indices(name, data, inner)
        features = {"base": make_features(data["X"], data["data_type"])}
        if name == "OCD_90_200_fMRI" and "svm" in model_names:
            features["stats"] = make_stat_features(data["X"])
        y = data["y"]
        labels = sorted(data["label_mapping"].values())
        for fold in fold_numbers:
            outer = data["folds"][fold - 1]
            cv = []
            for inner_fold in range(1, 4):
                prefix = f"fold_{fold}_cv_{inner_fold}"
                cv.append((inner[f"{prefix}_train_idx"], inner[f"{prefix}_val_idx"]))
            for model_name in model_names:
                start = perf_counter()
                print(f"开始 {name} | {model_name} | 外层第{fold}折", flush=True)
                coarse = coarse_candidates(model_name, name)
                results = score_candidates(model_name, coarse, "coarse", features, y, cv, labels)
                coarse_best = max(results, key=lambda row: row["mean"])["params"]
                fine = fine_candidates(model_name, coarse_best, coarse)
                results.extend(score_candidates(model_name, fine, "fine", features, y, cv, labels))
                selected, best, threshold, eligible = select_one_se(model_name, results)
                params = results[selected]["params"]

                # 参数至此确定；外层测试数据只在最终重训后用于评估。
                model = model_with_params(model_name, params)
                X = candidate_features(features, params)
                train_idx, test_idx = outer["outer_train_idx"], outer["outer_test_idx"]
                model.fit(X[train_idx], y[train_idx])
                predicted = model.predict(X[test_idx])
                scores, score_type = model_scores(model, X[test_idx], model_name, labels)
                evaluated = classification_metrics(
                    y[test_idx], predicted, scores, labels, score_type,
                )
                if isinstance(model, Pipeline):
                    n_model_features = model.steps[-1][1].n_features_in_
                else:
                    n_model_features = model.n_features_in_
                elapsed = perf_counter() - start
                common = {"dataset": name, "model": model_name, "fold": fold,
                          "search_plan": "dataset_specific_v1", "selection_metric": "auc"}
                for i, row in enumerate(results):
                    candidate_rows.append({
                        **common, "candidate": i + 1, "stage": row["stage"],
                        "params": json.dumps(row["params"], sort_keys=True),
                        "inner_auc_1": row["scores"][0], "inner_auc_2": row["scores"][1],
                        "inner_auc_3": row["scores"][2], "mean_auc": row["mean"],
                        "std_auc": row["std"], "one_se_threshold": threshold,
                        "eligible": i in eligible, "selected": i == selected,
                    })
                metric_rows.append({
                    **common, "seed": SEED, "source_run": RUN_DIR.name,
                    "params": json.dumps(params, sort_keys=True),
                    "candidate": selected + 1, "n_candidates": len(results),
                    "inner_best_mean_auc": results[best]["mean"],
                    "inner_best_se_auc": results[best]["std"] / np.sqrt(3),
                    "inner_selected_mean_auc": results[selected]["mean"],
                    "n_input_features": X.shape[1],
                    "n_model_features": n_model_features,
                    "n_train": len(train_idx), "n_test": len(test_idx),
                    **evaluated,
                    "elapsed_seconds": elapsed,
                })
                predictions.extend(prediction_rows(
                    common, data, test_idx, predicted, scores, labels, score_type,
                ))
                save_csv(output / "candidates.csv", candidate_rows)
                save_csv(output / "metrics.csv", metric_rows)
                save_csv(output / "predictions.csv", predictions)
                print(f"完成：{elapsed:.1f}秒，选定{params}，"
                      + " | ".join(f"{key}={evaluated[key]:.4f}"
                                   for key in ["auc", "f1", "accuracy", "precision", "recall"]),
                      flush=True)
    save_summary(metric_rows, output)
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
