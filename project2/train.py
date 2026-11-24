"""训练入口：uv run python -m project2.train。"""

import argparse
import csv
import hashlib
import json
import pickle
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evaluation import classification_metrics, prediction_rows, summarize_metrics
from . import settings
from .data import load_dataset_features, load_fold_indices, prepare_fold
from .model import NumericPromptClassifier


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def save_csv(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def print_summary(rows):
    """将汇总指标打印为表格；单折没有标准差时只显示均值。"""
    headers = ["Dataset", "Model", "Folds", "AUC", "F1", "Accuracy", "Precision", "Recall"]
    table = [headers]
    for row in rows:
        cells = [row["dataset"], row["model"], str(row["n_folds"])]
        for metric in ("auc", "f1", "accuracy", "precision", "recall"):
            value = f"{float(row[f'{metric}_mean']):.3f}"
            std = row[f"{metric}_std"]
            if std != "" and std is not None:
                value += f" ± {float(std):.3f}"
            cells.append(value)
        table.append(cells)
    widths = [max(len(row[i]) for row in table) for i in range(len(headers))]
    print("\n指标汇总（均值 ± 标准差）", flush=True)
    for i, row in enumerate(table):
        print(" | ".join(cell.ljust(width) for cell, width in zip(row, widths)), flush=True)
        if i == 0:
            print("-+-".join("-" * width for width in widths), flush=True)


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def set_seed():
    random.seed(settings.SEED)
    np.random.seed(settings.SEED)
    torch.manual_seed(settings.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(settings.SEED)


def make_loader(part, classes, batch_size, shuffle=False):
    labels = np.searchsorted(classes, part.y)
    dataset = TensorDataset(torch.from_numpy(part.X), torch.from_numpy(labels).long())
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def make_model(input_dim, classes, args, device):
    model = NumericPromptClassifier(
        input_dim, len(classes), prompt_length=args.prompt_length, model_dir=args.model_dir,
    ).to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.learning_rate, weight_decay=args.weight_decay,
    )
    return model, optimizer


def train_epoch(model, optimizer, loader, device):
    model.train()
    total = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x), y)
        if not torch.isfinite(loss):
            raise ValueError("训练损失出现非有限值")
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
    return total / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, classes, device):
    model.eval()
    probabilities, labels = [], []
    for x, y in loader:
        probabilities.append(model(x.to(device)).softmax(dim=1).cpu().numpy())
        labels.append(y.numpy())
    scores = np.concatenate(probabilities)
    predicted = classes[scores.argmax(axis=1)]
    metrics = classification_metrics(
        classes[np.concatenate(labels)], predicted, scores, classes, "probability",
    )
    return metrics, predicted, scores


def run_fold(data, indices, args, device, folder, expected):
    classes = data["classes"]
    common = dict(dataset=expected["dataset"], model="bert_soft_prompt" if args.prompt_length else "bert_no_prompt",
                  fold=expected["fold"], selection_metric="auc")
    history = []
    set_seed()
    _, parts = prepare_fold(data, indices, "inner", args.pca_components)
    train_loader = make_loader(parts["train"], classes, args.batch_size, shuffle=True)
    val_loader = make_loader(parts["val"], classes, args.batch_size)
    model, optimizer = make_model(parts["train"].X.shape[1], classes, args, device)
    best_auc, best_epoch, stale = -float("inf"), 0, 0
    for epoch in range(1, args.max_epochs + 1):
        loss = train_epoch(model, optimizer, train_loader, device)
        validation, _, _ = evaluate(model, val_loader, classes, device)
        history.append(dict(stage="inner_selection", epoch=epoch, train_loss=loss, val_auc=validation["auc"]))
        save_csv(folder / "history.csv", history)
        print(f"{common['dataset']} fold={common['fold']} inner epoch={epoch} loss={loss:.5f} val_auc={validation['auc']:.5f}", flush=True)
        if validation["auc"] > best_auc:
            best_auc, best_epoch, stale = validation["auc"], epoch, 0
        else:
            stale += 1
        if stale >= args.patience:
            break

    # 丢弃内层模型；测试数据仅在选定轮数后才进入外层流程。
    del model, optimizer, parts, train_loader, val_loader
    set_seed()
    preprocessor, parts = prepare_fold(data, indices, "outer", args.pca_components)
    train_loader = make_loader(parts["train"], classes, args.batch_size, shuffle=True)
    model, optimizer = make_model(parts["train"].X.shape[1], classes, args, device)
    for epoch in range(1, best_epoch + 1):
        loss = train_epoch(model, optimizer, train_loader, device)
        history.append(dict(stage="outer_refit", epoch=epoch, train_loss=loss, val_auc=""))
        save_csv(folder / "history.csv", history)
        print(f"{common['dataset']} fold={common['fold']} outer epoch={epoch}/{best_epoch} loss={loss:.5f}", flush=True)

    metrics, predicted, scores = evaluate(
        model, make_loader(parts["test"], classes, args.batch_size), classes, device,
    )
    row = dict(**common, **metrics, selected_epochs=best_epoch, best_val_auc=best_auc,
               seed=settings.SEED, device=str(device), model_id=settings.MODEL_ID,
               smoke=args.smoke, n_train=len(indices["outer_train"]), n_test=len(indices["outer_test"]))
    predictions = prediction_rows(common, data, indices["outer_test"], predicted, scores, classes, "probability")
    save_csv(folder / "metrics.csv", [row])
    save_csv(folder / "predictions.csv", predictions)
    save_json(folder / "config.json", dict(expected, selected_epochs=best_epoch, best_val_auc=best_auc))
    # checkpoint 包含最终模型全部权重；预处理器和类别顺序与之配套。
    torch.save(dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                    input_dim=model.input_dim, num_classes=len(classes), classes=classes.tolist(),
                    prompt_length=args.prompt_length, bert_config=model.bert.config.to_dict(),
                    selected_epochs=best_epoch, run_config=expected), folder / "checkpoint.pt")
    with (folder / "preprocessor.pkl").open("wb") as stream:
        pickle.dump(preprocessor, stream)
    files = ("config.json", "history.csv", "metrics.csv", "predictions.csv", "checkpoint.pt", "preprocessor.pkl")
    # 最后写完成标记；中断留下的不完整折不会被跳过。
    save_json(folder / "completed.json", dict(
        expected=expected, files={name: file_hash(folder / name) for name in files}, metrics=row,
    ))
    return row, predictions, [dict(common, **entry) for entry in history]


def completed_fold(folder, expected):
    config_path = folder / "expected.json"
    if config_path.exists() and read_json(config_path) != expected:
        raise ValueError(f"配置或数据划分不匹配，拒绝复用：{folder}")
    marker = folder / "completed.json"
    if not marker.exists():
        return None
    try:
        record = read_json(marker)
        if record["expected"] != expected:
            raise ValueError(f"完成记录配置不匹配：{folder}")
        required = {"config.json", "history.csv", "metrics.csv", "predictions.csv", "checkpoint.pt", "preprocessor.pkl"}
        if set(record["files"]) != required:
            return None
        if not all((folder / name).is_file() and file_hash(folder / name) == digest
                   for name, digest in record["files"].items()):
            return None
        return record["metrics"]
    except (KeyError, json.JSONDecodeError):
        return None


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    torch.set_num_threads(args.num_threads)
    model_dir = Path(args.model_dir).resolve()
    if not (model_dir / "config.json").is_file() or not (model_dir / "model.safetensors").is_file():
        raise FileNotFoundError("缺少本地 BERT 权重；请单独执行 uv run python -m project2.download_model")
    args.model_dir = model_dir
    config = dict(
        datasets=args.datasets, folds=args.folds, device=str(device), seed=settings.SEED,
        model_id=settings.MODEL_ID, model_dir=str(model_dir), smoke=args.smoke,
        prompt_length=args.prompt_length, max_epochs=args.max_epochs, patience=args.patience,
        batch_size=args.batch_size, learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        pca_components=args.pca_components, num_threads=args.num_threads,
        torch_version=str(torch.__version__), numpy_version=np.__version__,
        model_files={name: file_hash(model_dir / name) for name in ("config.json", "model.safetensors")},
    )
    if args.resume:
        output = Path(args.resume).resolve()
        if not (output / "config.json").is_file() or read_json(output / "config.json") != config:
            raise ValueError("恢复目录配置与本次运行不一致；请使用原参数或创建新结果目录")
    else:
        label = "project2_smoke" if args.smoke else "project2"
        output = settings.PROJECT_DIR / "results" / f"{label}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "config.json", config)
    print(f"结果目录：{output}", flush=True)
    metrics, predictions, history = [], [], []
    for name in args.datasets:
        data = load_dataset_features(name)
        for fold in args.folds:
            indices = load_fold_indices(name, data, fold)
            # 直接记录已有索引供恢复匹配，不扫描数据内容或重新验证划分。
            expected = dict(run=config, dataset=name, fold=fold,
                            split_indices={key: value.tolist() for key, value in indices.items()},
                            feature_shape=list(data["X"].shape), classes=data["classes"].tolist())
            folder = output / name / f"fold_{fold}"
            folder.mkdir(parents=True, exist_ok=True)
            row = completed_fold(folder, expected)
            if row is not None:
                print(f"跳过已完成折：{name} fold={fold}", flush=True)
                with (folder / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
                    fold_predictions = list(csv.DictReader(stream))
                with (folder / "history.csv").open(encoding="utf-8-sig", newline="") as stream:
                    fold_history = [dict(dataset=name, model=row["model"], fold=fold, selection_metric="auc", **entry)
                                    for entry in csv.DictReader(stream)]
            else:
                (folder / "completed.json").unlink(missing_ok=True)
                save_json(folder / "expected.json", expected)
                row, fold_predictions, fold_history = run_fold(data, indices, args, device, folder, expected)
            metrics.append(row)
            predictions.extend(fold_predictions)
            history.extend(fold_history)
            save_csv(output / "metrics.csv", metrics)
            save_csv(output / "predictions.csv", predictions)
            save_csv(output / "history.csv", history)
            save_csv(output / "summary.csv", summarize_metrics(metrics))
    print_summary(summarize_metrics(metrics))
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=list(settings.DATASETS), default=list(settings.DATASETS))
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6)))
    parser.add_argument("--device", default="auto", help="auto、cpu 或 cuda[:编号]")
    parser.add_argument("--model-dir", type=Path, default=settings.MODEL_DIR)
    parser.add_argument("--prompt-length", type=int, default=settings.PROMPT_LENGTH)
    parser.add_argument("--max-epochs", type=int, default=settings.MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=settings.PATIENCE)
    parser.add_argument("--batch-size", type=int, default=settings.BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=settings.LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=settings.WEIGHT_DECAY)
    parser.add_argument("--pca-components", type=int, default=settings.PCA_MAX_COMPONENTS)
    parser.add_argument("--num-threads", type=int, default=1, help="CPU线程数，小模型默认1")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke", action="store_true", help="仅一个数据集一折、最多2轮，结果标记smoke")
    args = parser.parse_args(argv)
    if min(args.max_epochs, args.patience, args.batch_size, args.pca_components, args.num_threads) < 1 or args.prompt_length < 0:
        parser.error("轮数、patience、batch_size、PCA维数和线程数须为正数；Prompt长度须非负")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("学习率须为正数，weight_decay须非负")
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.folds)) != len(args.folds):
        parser.error("数据集与折编号不能重复")
    if args.smoke and (len(args.datasets) != 1 or len(args.folds) != 1 or args.max_epochs > 2):
        parser.error("--smoke 必须显式指定一个数据集、一折，并设置 --max-epochs 不超过2")
    return args


if __name__ == "__main__":
    run(parse_args())
