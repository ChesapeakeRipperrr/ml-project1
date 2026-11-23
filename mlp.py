"""五套数据的五折 MLP：内层选配置/轮数，外层重训后只测试一次。"""

import argparse
import csv
from datetime import datetime
from hashlib import sha256
from itertools import product
import random
from time import perf_counter

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import DATASETS, PROJECT_DIR, load_dataset
from evaluation import classification_metrics, prediction_rows, summarize_metrics
from features import make_features
from models import build_mlp
from prepare_inner_splits import OUTPUT_DIR as INNER_DIR, SEED, check_indices
from train import save_csv


def new_training(X, y, hidden_layers, weight_decay):
    """每次重置种子，新建模型、Adam 和打乱顺序相同的训练加载器。"""
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    model = build_mlp(X.shape[1], int(y.max()) + 1, hidden_layers)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=weight_decay)
    train_X = torch.as_tensor(X, dtype=torch.float32)
    train_y = torch.as_tensor(y, dtype=torch.long)
    dataset = TensorDataset(train_X, train_y)
    generator = torch.Generator().manual_seed(SEED)
    loader = DataLoader(dataset, batch_size=32, shuffle=True, generator=generator)
    return model, optimizer, loader


def train_epoch(model, optimizer, loader):
    model.train()
    criterion = nn.CrossEntropyLoss()
    total = 0.0
    for X, y in loader:
        optimizer.zero_grad()
        loss = criterion(model(X), y)
        if not torch.isfinite(loss):
            raise ValueError("训练损失出现 NaN 或无穷值")
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
    return total / len(loader.dataset)


def validate(model, X, y, classes):
    """关闭 Dropout；用全部验证样本计算平均损失和 AUC。"""
    model.eval()
    with torch.no_grad():
        logits = model(X)
        loss = nn.functional.cross_entropy(logits, y, reduction="sum") / len(y)
        scores = torch.softmax(logits, dim=1).numpy()
    if not torch.isfinite(loss):
        raise ValueError("验证损失出现 NaN 或无穷值")
    predicted = classes[scores.argmax(axis=1)]
    metrics = classification_metrics(y.numpy(), predicted, scores, classes, "probability")
    return loss.item(), metrics["auc"]


def selection_key(row):
    """先比较验证 AUC；同分时先小网络，再选较大 weight_decay。"""
    return (-float(row["best_val_auc"]), int(row["hidden_1"]),
            -float(row["weight_decay"]))


HIDDEN_LAYERS = [(32, 16), (64, 32)]
WEIGHT_DECAYS = [0.0001, 0.001]
MAX_EPOCHS = 200
PATIENCE = 20


def index_hash(*arrays):
    """保存索引指纹，以便只复用同一划分上的结果。"""
    digest = sha256()
    for array in arrays:
        digest.update(np.asarray(array, dtype=np.int64).tobytes())
    return digest.hexdigest()


def read_csv(path):
    """读取项目中 UTF-8 BOM 的结果 CSV。"""
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def rows_for_fold(rows, name, fold_number):
    """从五折结果文件中取指定数据集、指定折。"""
    return [row for row in rows
            if row.get("dataset") == name and int(row.get("fold", 0)) == fold_number]


def save_progress(output, metrics, candidates, history, predictions):
    """每完成一折立即保存，意外中断后已完成折也可复用。"""
    save_csv(output / "metrics.csv", metrics)
    save_csv(output / "candidates.csv", candidates)
    save_csv(output / "history.csv", history)
    save_csv(output / "predictions.csv", predictions)
    save_csv(output / "summary.csv", summarize_metrics(metrics))


def compatible_source(folder, name, fold_number, data, indices, input_dim):
    """只复用参数、样本和连续分数均能验证的旧 AUC 结果。"""
    files = {
        "metrics": folder / "metrics.csv",
        "candidates": folder / "candidates.csv",
        "history": folder / "history.csv",
        "predictions": folder / "predictions.csv",
    }
    if not all(path.is_file() for path in files.values()):
        return None
    try:
        all_metrics = read_csv(files["metrics"])
        metrics = [row for row in all_metrics
                   if row.get("dataset") == name and row.get("model") == "mlp"
                   and int(row.get("fold", 0)) == fold_number]
        if len(metrics) != 1:
            return None
        metric = metrics[0]
        expected_numbers = {
            "seed": 42, "input_dim": input_dim, "dropout": 0.3,
            "learning_rate": 0.001, "batch_size": 32, "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
        }
        if any(not np.isclose(float(metric[key]), value, rtol=0, atol=1e-12)
               for key, value in expected_numbers.items()):
            return None
        if metric.get("loss") != "CrossEntropyLoss":
            return None
        if metric.get("optimizer") != "Adam" or metric.get("device") != "cpu":
            return None
        if metric.get("selection_metric") != "auc" or metric.get("score_type") != "probability":
            return None
        if int(metric["n_inner_train"]) != len(indices["inner_train"]):
            return None
        if int(metric["n_inner_val"]) != len(indices["inner_val"]):
            return None
        if int(metric["n_train"]) != len(indices["outer_train"]):
            return None
        if int(metric["n_test"]) != len(indices["outer_test"]):
            return None
        # 旧单折结果没有保存索引指纹，无法证明内层划分完全相同。
        if metric.get("index_hash") != index_hash(*indices.values()):
            return None

        candidates = rows_for_fold(read_csv(files["candidates"]), name,
                                   fold_number)
        expected_candidates = set()
        for hidden, decay in product(HIDDEN_LAYERS, WEIGHT_DECAYS):
            expected_candidates.add((hidden[0], hidden[1], decay))
        found_candidates = set()
        for row in candidates:
            found_candidates.add((int(row["hidden_1"]), int(row["hidden_2"]),
                                  float(row["weight_decay"])))
        if len(candidates) != 4 or found_candidates != expected_candidates:
            return None
        if sum(row.get("selected") == "True" for row in candidates) != 1:
            return None
        selected = min(candidates, key=selection_key)
        if selected["selected"] != "True" or int(selected["candidate"]) != int(metric["candidate"]):
            return None
        if int(selected["best_epoch"]) != int(metric["best_epoch"]):
            return None

        predictions = rows_for_fold(read_csv(files["predictions"]), name,
                                    fold_number)
        classes = np.array(sorted(data["label_mapping"].values()), dtype=np.int64)
        test_idx = indices["outer_test"]
        if [row["sample_id"] for row in predictions] != data["sample_id"][test_idx].tolist():
            return None
        y_true = np.array([int(row["y_true"]) for row in predictions])
        predicted = np.array([int(row["y_pred"]) for row in predictions])
        scores = np.array([
            [float(row[f"score_{label}"]) for label in classes]
            for row in predictions
        ])
        checked = classification_metrics(y_true, predicted, scores, classes, "probability")
        if not np.array_equal(y_true, data["y"][test_idx]):
            return None
        if any(not np.isclose(checked[key], float(metric[key]), rtol=0, atol=1e-12)
               for key in ["auc", "f1", "accuracy", "precision", "recall"]):
            return None
        history = rows_for_fold(read_csv(files["history"]), name,
                                fold_number)
        if not history:
            return None
        return metric, candidates, history, predictions
    except (KeyError, ValueError, TypeError):
        return None


def find_reusable_result(name, fold_number, data, indices, input_dim, output):
    """从已有 AUC 结果中优先复用较新的兼容折。"""
    folders = sorted((folder for folder in (PROJECT_DIR / "results").glob("mlp_auc_*")
                      if folder != output), reverse=True)
    for folder in folders:
        result = compatible_source(folder, name, fold_number, data, indices, input_dim)
        if result is not None:
            return folder, result
    return None, None


def add_context(rows, name, fold_number, source_dir, reused):
    """在统一文件中标出所属数据集、折号和复用来源。"""
    result = []
    for row in rows:
        current = dict(row)
        current.update({"dataset": name, "fold": fold_number, "reused": reused,
                        "source_result_dir": str(source_dir) if source_dir else ""})
        result.append(current)
    return result


def run_one_fold(name, fold_number, data, X, splits, output):
    """对一折完成四组内层训练、选择、重训和唯一一次外层测试。"""
    prefix = f"fold_{fold_number}"
    indices = {
        "inner_train": splits[f"{prefix}_mlp_train_idx"],
        "inner_val": splits[f"{prefix}_mlp_val_idx"],
        "outer_train": splits[f"{prefix}_outer_train_idx"],
        "outer_test": splits[f"{prefix}_outer_test_idx"],
    }
    classes = np.array(sorted(data["label_mapping"].values()), dtype=np.int64)
    source_dir, source = find_reusable_result(name, fold_number, data, indices, X.shape[1], output)
    if source is not None:
        metric, candidates, history, predictions = source
        metric = dict(metric)
        metric.update({
            "reused": True,
            "source_result_dir": str(source_dir),
            "index_hash": index_hash(*indices.values()),
            "this_run_seconds": 0.0,
        })
        print(f"{name} | 第{fold_number}折 | 复用：{source_dir.name}", flush=True)
        return (
            metric,
            add_context(candidates, name, fold_number, source_dir, True),
            add_context(history, name, fold_number, source_dir, True),
            add_context(predictions, name, fold_number, source_dir, True),
        )

    start = perf_counter()
    # 四组共用仅由 inner_train 拟合的 Scaler；outer_test 不参与此处任何步骤。
    scaler = StandardScaler().fit(X[indices["inner_train"]])
    X_train = scaler.transform(X[indices["inner_train"]]).astype(np.float32)
    X_val = torch.tensor(scaler.transform(X[indices["inner_val"]]), dtype=torch.float32)
    y = data["y"]
    y_val = torch.tensor(y[indices["inner_val"]], dtype=torch.long)
    assert scaler.n_samples_seen_ == len(indices["inner_train"])
    candidates, history = [], []
    for number, (hidden, decay) in enumerate(product(HIDDEN_LAYERS, WEIGHT_DECAYS), 1):
        candidate_start = perf_counter()
        model, optimizer, loader = new_training(X_train, y[indices["inner_train"]],
                                                 hidden, decay)
        best_auc = float("-inf")
        best_epoch = 0
        stale = 0
        loss_at_best_auc = None
        for epoch in range(1, MAX_EPOCHS + 1):
            train_loss = train_epoch(model, optimizer, loader)
            val_loss, val_auc = validate(model, X_val, y_val, classes)
            history.append(dict(stage="inner", candidate=number, epoch=epoch,
                                train_loss=train_loss, val_loss=val_loss, val_auc=val_auc))
            # 严格提高才更新，AUC 同分即保留最早轮数。
            if val_auc > best_auc:
                best_auc = val_auc
                best_epoch = epoch
                loss_at_best_auc = val_loss
                stale = 0
            else:
                stale += 1
            if stale >= PATIENCE:
                break
        candidates.append({
            "candidate": number,
            "hidden_1": hidden[0],
            "hidden_2": hidden[1],
            "weight_decay": decay,
            "selection_metric": "auc",
            "best_val_auc": best_auc,
            "val_loss_at_best_auc": loss_at_best_auc,
            "best_epoch": best_epoch,
            "epochs_run": epoch,
            "seconds": perf_counter() - candidate_start,
        })
        print(f"{name} | 第{fold_number}折 | {hidden}, weight_decay={decay}: "
              f"最高验证AUC={best_auc:.6f}, 最佳轮数={best_epoch}, 实际轮数={epoch}", flush=True)

    best = min(candidates, key=selection_key)
    for row in candidates:
        row["selected"] = row is best

    # 丢弃内层模型；重新初始化并仅在全部 outer_train 拟合。
    refit_start = perf_counter()
    outer_scaler = StandardScaler().fit(X[indices["outer_train"]])
    X_outer = outer_scaler.transform(X[indices["outer_train"]]).astype(np.float32)
    assert outer_scaler.n_samples_seen_ == len(indices["outer_train"])
    chosen_layers = (best["hidden_1"], best["hidden_2"])
    model, optimizer, loader = new_training(X_outer, y[indices["outer_train"]],
                                             chosen_layers, best["weight_decay"])
    for epoch in range(1, best["best_epoch"] + 1):
        loss = train_epoch(model, optimizer, loader)
        history.append(dict(stage="outer_refit", candidate=best["candidate"], epoch=epoch,
                            train_loss=loss, val_loss="", val_auc=""))
    refit_seconds = perf_counter() - refit_start
    test_start = perf_counter()
    model.eval()
    with torch.no_grad():
        X_test = outer_scaler.transform(X[indices["outer_test"]])
        test_tensor = torch.tensor(X_test, dtype=torch.float32)
        logits = model(test_tensor)
        assert torch.isfinite(logits).all()
        scores = torch.softmax(logits, dim=1).numpy()
        predicted = classes[scores.argmax(axis=1)]
    test_metrics = classification_metrics(y[indices["outer_test"]], predicted,
                                          scores, classes, "probability")
    common = {"dataset": name, "model": "mlp", "fold": fold_number}
    metric = {
        **common,
        "seed": SEED,
        "n_inner_train": len(indices["inner_train"]),
        "n_inner_val": len(indices["inner_val"]),
        "n_train": len(indices["outer_train"]),
        "n_test": len(indices["outer_test"]),
        "input_dim": X.shape[1],
        **best,
        "dropout": 0.3,
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "batch_size": 32,
        "loss": "CrossEntropyLoss",
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        **test_metrics,
        "inner_seconds": sum(row["seconds"] for row in candidates),
        "refit_seconds": refit_seconds,
        "test_seconds": perf_counter() - test_start,
        "total_seconds": perf_counter() - start,
        "device": "cpu",
        "torch_version": torch.__version__,
        "reused": False,
        "source_result_dir": "",
        "index_hash": index_hash(*indices.values()),
        "this_run_seconds": perf_counter() - start,
    }
    predictions = prediction_rows(common, data, indices["outer_test"], predicted, scores,
                                  classes, "probability")
    score_text = " | ".join(
        f"{key}={metric[key]:.4f}"
        for key in ["auc", "f1", "accuracy", "precision", "recall"]
    )
    print(f"{name} | 第{fold_number}折 | 选中候选{best['candidate']}，"
          f"重训{best['best_epoch']}轮 | {score_text}", flush=True)
    return (
        metric,
        add_context(candidates, name, fold_number, None, False),
        add_context(history, name, fold_number, None, False),
        add_context(predictions, name, fold_number, None, False),
    )


def run_mlp(dataset_names, fold_numbers):
    """五套数据每折独立训练；只使用已有内层索引，不重划分。"""
    start = perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    run_name = datetime.now().strftime("mlp_auc_%Y%m%d_%H%M%S_%f")
    output = PROJECT_DIR / "results" / run_name
    output.mkdir(parents=True, exist_ok=False)
    metrics, candidates, history, predictions = [], [], [], []
    for name in dataset_names:
        data = load_dataset(name)
        with np.load(INNER_DIR / f"{name}.npz", allow_pickle=False) as file:
            splits = {key: file[key] for key in file.files}
        check_indices(name, data, splits)
        X = make_features(data["X"], data["data_type"])
        if X.ndim != 2 or not np.isfinite(X).all():
            raise ValueError(f"{name} 特征必须是有限二维数组")
        classes = np.array(sorted(data["label_mapping"].values()), dtype=np.int64)
        if not np.array_equal(classes, np.arange(len(classes))):
            raise ValueError(f"{name} 的标签必须从 0 连续编码")
        for fold_number in fold_numbers:
            metric, one_candidates, one_history, one_predictions = run_one_fold(
                name, fold_number, data, X, splits, output,
            )
            metrics.append(metric)
            candidates.extend(one_candidates)
            history.extend(one_history)
            predictions.extend(one_predictions)
            save_progress(output, metrics, candidates, history, predictions)
    print(f"已完成{len(metrics)}折，总耗时={perf_counter() - start:.2f}秒；结果：{output}", flush=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=list(DATASETS),
                        default=list(DATASETS))
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6),
                        default=list(range(1, 6)))
    args = parser.parse_args()
    run_mlp(args.datasets, args.folds)
