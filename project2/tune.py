"""内层选轮数、参数搜索及共用训练工具；入口为 project2.train。"""

import argparse
import math
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from evaluation import classification_metrics
from . import settings
from .data import prepare_fold
from .model import build_model


def select_config(candidates, evaluate_candidate):
    """回调返回 (最佳验证 AUC, 对应轮数)，返回选中记录及全部记录。

    平分时优先低 PCA 维数，其次保持候选顺序；不访问训练或测试模块。
    """
    records = []
    for number, candidate in enumerate(candidates, 1):
        auc, epochs = evaluate_candidate(candidate)
        if not math.isfinite(auc) or epochs < 1:
            raise ValueError("候选须提供有限的验证 AUC 和正整数训练轮数")
        records.append(dict(candidate, candidate_id=number, best_val_auc=float(auc),
                            selected_epochs=int(epochs), selected=False))
    if not records:
        raise ValueError("候选列表不能为空")
    selected = max(records, key=lambda row: (row["best_val_auc"], -row["pca_components"], -row["candidate_id"]))
    selected["selected"] = True
    return selected.copy(), records


def set_seed():
    random.seed(settings.SEED)
    np.random.seed(settings.SEED)
    torch.manual_seed(settings.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(settings.SEED)


def encode_labels(labels, classes):
    """复用固定 classes 的列顺序，不对各分区单独编号。"""
    if not np.isin(labels, classes).all():
        raise ValueError("标签不在数据集定义的 classes 中")
    return np.searchsorted(classes, labels)


def label_mapping(classes):
    """JSON 键使用字符串；值即分类头输出列索引。"""
    return {str(int(label)): index for index, label in enumerate(classes)}


def make_loss(train_labels, classes, mode):
    """仅接收当前训练部分标签；计数、权重均按 classes 顺序。"""
    counts = np.bincount(encode_labels(train_labels, classes), minlength=len(classes))
    if (counts == 0).any():
        raise ValueError(f"训练部分缺少类别：{classes[counts == 0].tolist()}")
    weights = len(train_labels) / (len(classes) * counts) if mode == "balanced" else None
    criterion = nn.CrossEntropyLoss(
        weight=None if weights is None else torch.tensor(weights, dtype=torch.float32),
    )
    record = dict(class_weight=mode, classes=classes.tolist(), label_to_index=label_mapping(classes),
                  counts=counts.tolist(), weights=None if weights is None else weights.tolist())
    return criterion, record


def make_loader(part, classes, batch_size, shuffle=False):
    labels = encode_labels(part.y, classes)
    dataset = TensorDataset(torch.from_numpy(part.X), torch.from_numpy(labels).long())
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def make_model(input_shape, classes, args, device):
    if isinstance(input_shape, int):
        input_shape = (input_shape,)
    if args.model == "linear":
        model = nn.Linear(input_shape[0], len(classes)).to(device)
    else:
        model = build_model(input_shape, len(classes), args.prompt_length, args.model_dir).to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.learning_rate, weight_decay=args.weight_decay,
    )
    return model, optimizer


def train_epoch(model, optimizer, loader, device, criterion):
    model.train()
    total, denominator = 0.0, 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        criterion.to(device=logits.device, dtype=logits.dtype)
        loss = criterion(logits, y)
        if not torch.isfinite(loss):
            raise ValueError("训练损失出现非有限值")
        loss.backward()
        optimizer.step()
        normalizer = len(y) if criterion.weight is None else criterion.weight[y].sum().item()
        total += loss.item() * normalizer
        denominator += normalizer
    return total / denominator


@torch.no_grad()
def evaluate(model, loader, classes, device, criterion=None):
    model.eval()
    probabilities, labels = [], []
    total, denominator = 0.0, 0.0
    for x, y in loader:
        logits = model(x.to(device))
        if criterion is not None:
            criterion.to(device=logits.device, dtype=logits.dtype)
            target = y.to(device)
            loss = criterion(logits, target)
            normalizer = len(y) if criterion.weight is None else criterion.weight[target].sum().item()
            total += loss.item() * normalizer
            denominator += normalizer
        probabilities.append(logits.softmax(dim=1).cpu().numpy())
        labels.append(y.numpy())
    scores = np.concatenate(probabilities)
    predicted = classes[scores.argmax(axis=1)]
    metrics = classification_metrics(
        classes[np.concatenate(labels)], predicted, scores, classes, "probability",
    )
    result = metrics, predicted, scores
    return (total / denominator, *result) if criterion is not None else result


def select_epochs(data, indices, args, device, candidate_id=1, progress=None):
    """仅使用内层训练/验证部分，返回最佳验证 AUC、轮数和历史。"""
    classes = data["classes"]
    history = []
    set_seed()
    _, parts = prepare_fold(data, indices, "inner", args.pca_components, pca=args.pca)
    train_loader = make_loader(parts["train"], classes, args.batch_size, shuffle=True)
    val_loader = make_loader(parts["val"], classes, args.batch_size)
    model, optimizer = make_model(parts["train"].X.shape[1:], classes, args, device)
    criterion, _ = make_loss(parts["train"].y, classes, args.class_weight)
    train_eval = make_loader(parts["train"], classes, args.batch_size) if not args.pca else None
    best_auc, best_epoch, stale = -float("inf"), 0, 0
    for epoch in range(1, args.max_epochs + 1):
        loss = train_epoch(model, optimizer, train_loader, device, criterion)
        training = evaluate(model, train_eval, classes, device, criterion) if train_eval is not None else None
        val_loss, validation = "", None
        if args.pca:
            validation, _, _ = evaluate(model, val_loader, classes, device)
        else:
            val_loss, validation, _, _ = evaluate(model, val_loader, classes, device, criterion)
        history.append(dict(stage="inner_selection", candidate_id=candidate_id,
                            pca_components=args.pca_components, learning_rate=args.learning_rate,
                            effective_pca_components=parts["train"].X.shape[1] if args.pca else None,
                            epoch=epoch, train_loss=training[0] if training else loss, val_auc=validation["auc"],
                            optimization_loss=loss, train_auc=training[1]["auc"] if training else "", val_loss=val_loss))
        if progress is not None:
            progress(history)
        print(f"candidate={candidate_id} pca={args.pca_components} lr={args.learning_rate:g} "
              f"inner epoch={epoch} loss={loss:.5f} val_auc={validation['auc']:.5f}", flush=True)
        if validation["auc"] > best_auc:
            best_auc, best_epoch, stale = validation["auc"], epoch, 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    return best_auc, best_epoch, history


def select_parameters(data, indices, args, device, folder, *, context, save_csv):
    """统一固定参数/网格搜索，保存候选记录，返回配置、参数及内层历史。"""
    history, candidate_records = [], []
    def evaluate_candidate(candidate):
        candidate_id = len(candidate_records) + 1
        candidate_args = argparse.Namespace(**{**vars(args), **candidate})
        print(f"{context} candidate={candidate_id}", flush=True)
        auc, epochs, candidate_history = select_epochs(
            data, indices, candidate_args, device, candidate_id,
            progress=lambda current: save_csv(folder / "history.csv", history + current),
        )
        history.extend(candidate_history)
        candidate_records.append(dict(candidate, candidate_id=candidate_id, best_val_auc=auc,
                                      selected_epochs=epochs, selected=False))
        save_csv(folder / "candidates.csv", candidate_records)
        return auc, epochs

    if args.tune:
        candidates = [dict(pca_components=pca, learning_rate=lr)
                      for pca in args.pca_grid for lr in args.lr_grid]
        selected, candidate_records = select_config(candidates, evaluate_candidate)
    else:
        candidate = dict(pca_components=args.pca_components if args.pca else None, learning_rate=args.learning_rate)
        auc, epochs = evaluate_candidate(candidate)
        candidate_records[0]["selected"] = True
        selected = candidate_records[0].copy()
    save_csv(folder / "candidates.csv", candidate_records)
    selected_args = argparse.Namespace(**{**vars(args), **{key: selected[key] for key in ("pca_components", "learning_rate")}})
    print(f"{context} selected={selected}", flush=True)

    return selected, selected_args, history


def add_tuning_arguments(parser):
    """调参专用选项；train.py 保持唯一 CLI 入口。"""
    parser.add_argument("--tune", action="store_true", help="仅根据内层验证 AUC 选择 PCA 维数和学习率")
    parser.add_argument("--pca-grid", nargs="+", type=int, default=[16, 32, 64])
    parser.add_argument("--lr-grid", nargs="+", type=float, default=[0.0003, 0.001])


def validate_tuning_args(args, parser):
    if any(pca < 1 for pca in args.pca_grid) or any(not np.isfinite(lr) or lr <= 0 for lr in args.lr_grid):
        parser.error("PCA 候选须为正整数，学习率候选须为有限正数")
    if len(set(args.pca_grid)) != len(args.pca_grid) or len(set(args.lr_grid)) != len(args.lr_grid):
        parser.error("候选网格不能包含重复值")
