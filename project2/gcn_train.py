"""无 PCA 的 fMRI 图分类对照：uv run python -m project2.gcn_train。"""

import argparse
import csv
import math
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from config import load_dataset
from evaluation import classification_metrics, prediction_rows, summarize_metrics
from . import settings
from .data import load_fold_indices
from .gcn import FMriGraphPreprocessor, SmallGCN
from .train import save_json, save_csv, read_json, file_hash, completed_fold, print_summary
from .tune import set_seed, encode_labels, label_mapping, make_loss


FMRI_DATASETS = [name for name, config in settings.DATASETS.items() if config["data_type"] == "fmri"]


def make_graph_loader(features, adjacency, labels, rows, classes, args, shuffle=False):
    tensors = (torch.from_numpy(features[rows]), torch.from_numpy(adjacency[rows]),
               torch.from_numpy(encode_labels(labels[rows], classes)).long())
    return DataLoader(TensorDataset(*tensors), batch_size=args.batch_size, shuffle=shuffle)


def new_model(classes, args, device):
    model = SmallGCN(90, len(classes), args.hidden_dim, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    return model, optimizer


def train_epoch(model, optimizer, loader, criterion, device):
    model.train()
    total, denominator = 0.0, 0.0
    for x, adjacency, y in loader:
        x, adjacency, y = x.to(device), adjacency.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x, adjacency), y)
        if not torch.isfinite(loss):
            raise ValueError("GCN 训练损失出现非有限值")
        loss.backward()
        optimizer.step()
        normalizer = len(y) if criterion.weight is None else criterion.weight[y].sum().item()
        total += loss.item() * normalizer
        denominator += normalizer
    return total / denominator


@torch.no_grad()
def evaluate(model, loader, criterion, classes, device):
    """eval 模式下统一计算损失和既有五项指标；类别权重只来自训练集。"""
    model.eval()
    probabilities, labels = [], []
    total, denominator = 0.0, 0.0
    for x, adjacency, y in loader:
        y = y.to(device)
        logits = model(x.to(device), adjacency.to(device))
        loss = criterion(logits, y)
        if not torch.isfinite(loss):
            raise ValueError("GCN 评估损失出现非有限值")
        normalizer = len(y) if criterion.weight is None else criterion.weight[y].sum().item()
        total += loss.item() * normalizer
        denominator += normalizer
        probabilities.append(logits.softmax(dim=1).cpu().numpy())
        labels.append(y.cpu().numpy())
    scores = np.concatenate(probabilities)
    predicted = classes[scores.argmax(axis=1)]
    metrics = classification_metrics(classes[np.concatenate(labels)], predicted, scores, classes, "probability")
    return total / denominator, metrics, predicted, scores


def run_fold(data, features, adjacency, preprocessor, indices, args, device, folder, expected):
    classes = data["classes"]
    common = dict(dataset=expected["dataset"], model="gcn_no_pca", fold=expected["fold"], selection_metric="auc")
    def loader(part, shuffle=False):
        return make_graph_loader(features, adjacency, data["y"], indices[part], classes, args, shuffle)

    set_seed()
    model, optimizer = new_model(classes, args, device)
    criterion, inner_loss = make_loss(data["y"][indices["inner_train"]], classes, args.class_weight)
    criterion = criterion.to(device)
    train_loader, train_eval, val_loader = loader("inner_train", True), loader("inner_train"), loader("inner_val")
    best_auc, best_epoch, stale = -math.inf, 0, 0
    history = []
    save_json(folder / "config.json", dict(expected, loss=dict(inner_selection=inner_loss)))
    for epoch in range(1, args.max_epochs + 1):
        optimization_loss = train_epoch(model, optimizer, train_loader, criterion, device)
        train_loss, train_metrics, _, _ = evaluate(model, train_eval, criterion, classes, device)
        val_loss, validation, _, _ = evaluate(model, val_loader, criterion, classes, device)
        history.append(dict(stage="inner_selection", epoch=epoch, optimization_loss=optimization_loss,
                            train_loss=train_loss, val_loss=val_loss,
                            train_auc=train_metrics["auc"], val_auc=validation["auc"]))
        save_csv(folder / "history.csv", history)
        print(f"{common['dataset']} fold={common['fold']} inner epoch={epoch} "
              f"train_loss={train_loss:.5f} val_loss={val_loss:.5f} val_auc={validation['auc']:.5f}", flush=True)
        if validation["auc"] > best_auc:
            best_auc, best_epoch, stale = validation["auc"], epoch, 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    selected = dict(candidate_id=1, learning_rate=args.learning_rate, top_k=args.top_k,
                    hidden_dim=args.hidden_dim, dropout=args.dropout,
                    best_val_auc=best_auc, selected_epochs=best_epoch, selected=True)
    save_csv(folder / "candidates.csv", [selected])

    # 仅在选定轮数后重新初始化，使用完整外层训练集重训；测试集只在最后评估。
    set_seed()
    model, optimizer = new_model(classes, args, device)
    criterion, outer_loss = make_loss(data["y"][indices["outer_train"]], classes, args.class_weight)
    criterion = criterion.to(device)
    train_loader, train_eval = loader("outer_train", True), loader("outer_train")
    for epoch in range(1, best_epoch + 1):
        optimization_loss = train_epoch(model, optimizer, train_loader, criterion, device)
        train_loss, train_metrics, _, _ = evaluate(model, train_eval, criterion, classes, device)
        history.append(dict(stage="outer_refit", epoch=epoch, optimization_loss=optimization_loss,
                            train_loss=train_loss, val_loss="", train_auc=train_metrics["auc"], val_auc=""))
        save_csv(folder / "history.csv", history)
    test_loss, metrics, predicted, scores = evaluate(model, loader("outer_test"), criterion, classes, device)
    row = dict(common, **metrics, selected_epochs=best_epoch, best_val_auc=best_auc,
               test_loss=test_loss, pca=False, top_k=args.top_k, hidden_dim=args.hidden_dim,
               seed=settings.SEED, device=str(device), class_weight=args.class_weight,
               smoke=args.smoke, n_train=len(indices["outer_train"]), n_test=len(indices["outer_test"]))
    predictions = prediction_rows(common, data, indices["outer_test"], predicted, scores, classes, "probability")
    save_csv(folder / "metrics.csv", [row])
    save_csv(folder / "predictions.csv", predictions)
    losses = dict(inner_selection=inner_loss, outer_refit=outer_loss)
    save_json(folder / "config.json", dict(expected, loss=losses, selected_config=selected))
    torch.save(dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                    model_type="gcn_no_pca", input_dim=90, num_classes=len(classes),
                    classes=classes.tolist(), hidden_dim=args.hidden_dim, dropout=args.dropout,
                    selected_config=selected, run_config=expected, loss=losses), folder / "checkpoint.pt")
    with (folder / "preprocessor.pkl").open("wb") as stream:
        pickle.dump(preprocessor, stream)
    files = ("config.json", "history.csv", "candidates.csv", "metrics.csv", "predictions.csv", "checkpoint.pt", "preprocessor.pkl")
    save_json(folder / "completed.json", dict(expected=expected,
              files={name: file_hash(folder / name) for name in files}, metrics=row))
    print(f"{common['dataset']} fold={common['fold']} completed epochs={best_epoch} test_auc={metrics['auc']:.5f}", flush=True)
    return row, predictions, history


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    torch.set_num_threads(args.num_threads)
    config = dict(model="gcn_no_pca", pca=False, graph_protocol="signed_correlation_features_positive_topk_union_selfloop_symmetric_norm_v1",
                  datasets=args.datasets, folds=args.folds, device=str(device), seed=settings.SEED,
                  top_k=args.top_k, hidden_dim=args.hidden_dim, dropout=args.dropout,
                  max_epochs=args.max_epochs, patience=args.patience, batch_size=args.batch_size,
                  learning_rate=args.learning_rate, weight_decay=args.weight_decay,
                  class_weight=args.class_weight, num_threads=args.num_threads, smoke=args.smoke,
                  torch_version=str(torch.__version__), numpy_version=np.__version__)
    if args.resume:
        output = args.resume.resolve()
        if read_json(output / "config.json") != config:
            raise ValueError("恢复目录配置与本次 GCN 运行不一致")
    else:
        label = "project2_smoke_gcn" if args.smoke else "project2_gcn"
        output = settings.PROJECT_DIR / "results" / f"{label}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "config.json", config)
    print(f"结果目录：{output}", flush=True)
    all_metrics, all_predictions, all_history = [], [], []
    preprocessor = FMriGraphPreprocessor(args.top_k)
    for name in args.datasets:
        data = load_dataset(name)
        data["classes"] = np.array(sorted(data["label_mapping"].values()), dtype=np.int64)
        # 各受试者构图相互独立，无跨样本拟合，也没有跨受试者边。
        features, adjacency = preprocessor.transform(data["X"])
        for fold in args.folds:
            indices = load_fold_indices(name, data, fold)
            expected = dict(run=config, dataset=name, fold=fold, raw_shape=list(data["X"].shape),
                            split_indices={key: value.tolist() for key, value in indices.items()},
                            classes=data["classes"].tolist(), label_to_index=label_mapping(data["classes"]))
            folder = output / name / f"fold_{fold}"
            folder.mkdir(parents=True, exist_ok=True)
            row = completed_fold(folder, expected)
            if row is None:
                (folder / "completed.json").unlink(missing_ok=True)
                save_json(folder / "expected.json", expected)
                row, predictions, history = run_fold(data, features, adjacency, preprocessor,
                                                     indices, args, device, folder, expected)
            else:
                print(f"跳过已完成折：{name} fold={fold}", flush=True)
                def read_csv(filename):
                    with (folder / filename).open(encoding="utf-8-sig", newline="") as stream:
                        return list(csv.DictReader(stream))
                predictions, history = read_csv("predictions.csv"), read_csv("history.csv")
            common = dict(dataset=name, model="gcn_no_pca", fold=fold, selection_metric="auc")
            all_metrics.append(row)
            all_predictions.extend(predictions)
            all_history.extend(dict(common, **entry) for entry in history)
            for filename, rows in (("metrics.csv", all_metrics), ("predictions.csv", all_predictions),
                                   ("history.csv", all_history), ("summary.csv", summarize_metrics(all_metrics))):
                save_csv(output / filename, rows)
    print_summary(summarize_metrics(all_metrics))
    return output


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=FMRI_DATASETS, default=FMRI_DATASETS)
    parser.add_argument("--folds", nargs="+", type=int, choices=range(1, 6), default=list(range(1, 6)))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--max-epochs", type=int, default=settings.MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=settings.PATIENCE)
    parser.add_argument("--batch-size", type=int, default=settings.BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=settings.LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=settings.WEIGHT_DECAY)
    parser.add_argument("--class-weight", choices=("none", "balanced"), default="none")
    parser.add_argument("--num-threads", type=int, default=1)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if min(args.hidden_dim, args.max_epochs, args.patience, args.batch_size, args.num_threads) < 1:
        parser.error("维数、轮数、patience、batch_size 和线程数须为正整数")
    if not 1 <= args.top_k < 90 or not 0 <= args.dropout < 1:
        parser.error("top-k 须为 1 到 89；dropout 须在 [0, 1)")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        parser.error("学习率须为有限正数；weight_decay 须为有限非负数")
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.folds)) != len(args.folds):
        parser.error("数据集和折编号不能重复")
    if args.smoke and (len(args.datasets) != 1 or len(args.folds) != 1 or args.max_epochs > 2):
        parser.error("smoke 须显式指定一个数据集、一折且 max-epochs 不超过 2")
    return args


if __name__ == "__main__":
    run(parse_args())
