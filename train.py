"""使用固定参数和已保存的外层五折，训练并保存指标、逐条预测。"""

import argparse
import csv
from datetime import datetime

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from config import DATASETS, PROJECT_DIR, load_dataset
from features import make_features
from models import build_model


def save_csv(path, rows):
    """使用带 BOM 的 UTF-8 保存，方便 Excel 直接打开。"""
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_training(dataset_names, model_names, fold_numbers):
    """每套数据只提取一次特征；每个模型、每折独立训练。"""
    output_dir = PROJECT_DIR / "results" / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    output_dir.mkdir(parents=True, exist_ok=False)
    metrics = []
    predictions = []

    for dataset_name in dataset_names:
        data = load_dataset(dataset_name)
        # fMRI 特征按样本独立计算，不学习其他样本的信息。
        X = make_features(data["X"], data["data_type"])
        y = data["y"]

        for model_name in model_names:
            for fold_number in fold_numbers:
                fold = data["folds"][fold_number - 1]
                train_idx = fold["outer_train_idx"]
                test_idx = fold["outer_test_idx"]

                # 直接沿用已保存索引，保留 OCD 的重复分组约束。
                # 每折新建模型；SVM 的整个 Pipeline 只在训练集 fit。
                model = build_model(model_name, seed=42)
                model.fit(X[train_idx], y[train_idx])
                predicted = model.predict(X[test_idx])

                accuracy = accuracy_score(y[test_idx], predicted)
                precision, recall, f1, _ = precision_recall_fscore_support(
                    y[test_idx], predicted,
                    labels=list(data["label_mapping"].values()),
                    average="macro", zero_division=0,
                )
                metrics.append({
                    "dataset": dataset_name,
                    "model": model_name,
                    "fold": fold_number,
                    "seed": 42,
                    "n_train": len(train_idx),
                    "n_test": len(test_idx),
                    "accuracy": accuracy,
                    "macro_precision": precision,
                    "macro_recall": recall,
                    "macro_f1": f1,
                })

                for index, label in zip(test_idx, predicted):
                    predictions.append({
                        "dataset": dataset_name,
                        "model": model_name,
                        "fold": fold_number,
                        "sample_id": data["sample_id"][index],
                        "y_true": int(y[index]),
                        "y_pred": int(label),
                    })

                # 每折保存一次已有结果，中断时也能保留完成的部分。
                save_csv(output_dir / "metrics.csv", metrics)
                save_csv(output_dir / "predictions.csv", predictions)
                print(
                    f"{dataset_name} | {model_name} | 第{fold_number}折 | "
                    f"Accuracy={accuracy:.4f} | Macro-F1={f1:.4f}",
                    flush=True,
                )

    print(f"结果保存至：{output_dir}", flush=True)
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    parser.add_argument("--models", nargs="+", choices=["svm", "random_forest"],
                        default=["svm", "random_forest"])
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6),
                        default=list(range(1, 6)))
    args = parser.parse_args()
    run_training(args.datasets, args.models, args.folds)
