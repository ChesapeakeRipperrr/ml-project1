"""训练入口：uv run python -m project2.train。"""

import argparse
import csv
import hashlib
import json
import pickle
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from evaluation import prediction_rows, summarize_metrics
from . import settings
from .data import load_dataset_features, load_fold_indices, prepare_fold
from .tune import (
    add_tuning_arguments, validate_tuning_args, select_parameters,
    set_seed, encode_labels, label_mapping, make_loss, make_loader,
    make_model, train_epoch, evaluate,
)


def replace_file(temporary, path):
    """Windows 扫描或短暂文件占用时，有限重试原子替换。"""
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.2 * (attempt + 1))


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    replace_file(temporary, path)


def save_csv(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    replace_file(temporary, path)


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


def run_fold(data, indices, args, device, folder, expected):
    classes = data["classes"]
    model_name = "linear" if args.model == "linear" else ("bert_soft_prompt" if args.prompt_length else "bert_no_prompt")
    if not args.pca:
        model_name += "_no_pca"
    common = dict(dataset=expected["dataset"], model=model_name,
                  fold=expected["fold"], selection_metric="auc")
    _, inner_loss = make_loss(data["y"][indices["inner_train"]], classes, args.class_weight)
    loss_records = dict(inner_selection=inner_loss)
    save_json(folder / "config.json", dict(expected, loss=loss_records))

    selected, selected_args, history = select_parameters(
        data, indices, args, device, folder,
        context=f"{common['dataset']} fold={common['fold']}", save_csv=save_csv,
    )
    best_auc, best_epoch = selected["best_val_auc"], selected["selected_epochs"]

    # 所有候选结束后才进入外层阶段；重新初始化，不复用内层模型。
    set_seed()
    preprocessor, parts = prepare_fold(data, indices, "outer", selected_args.pca_components, pca=args.pca)
    train_loader = make_loader(parts["train"], classes, args.batch_size, shuffle=True)
    model, optimizer = make_model(parts["train"].X.shape[1:], classes, selected_args, device)
    criterion, outer_loss = make_loss(parts["train"].y, classes, args.class_weight)
    train_eval = make_loader(parts["train"], classes, args.batch_size) if not args.pca else None
    loss_records["outer_refit"] = outer_loss
    save_json(folder / "config.json", dict(expected, loss=loss_records, selected_config=selected, selected_epochs=best_epoch,
                                           best_val_auc=best_auc))
    for epoch in range(1, best_epoch + 1):
        loss = train_epoch(model, optimizer, train_loader, device, criterion)
        training = evaluate(model, train_eval, classes, device, criterion) if train_eval is not None else None
        history.append(dict(stage="outer_refit", candidate_id=selected["candidate_id"],
                            pca_components=selected_args.pca_components, learning_rate=selected_args.learning_rate,
                            effective_pca_components=parts["train"].X.shape[1] if args.pca else None,
                            epoch=epoch, train_loss=training[0] if training else loss, val_auc="",
                            optimization_loss=loss, train_auc=training[1]["auc"] if training else "", val_loss=""))
        save_csv(folder / "history.csv", history)
        print(f"{common['dataset']} fold={common['fold']} outer epoch={epoch}/{best_epoch} loss={loss:.5f}", flush=True)

    test_loader = make_loader(parts["test"], classes, args.batch_size)
    test_loss = ""
    if args.pca:
        metrics, predicted, scores = evaluate(model, test_loader, classes, device)
    else:
        test_loss, metrics, predicted, scores = evaluate(model, test_loader, classes, device, criterion)
    row = dict(**common, **metrics, selected_epochs=best_epoch, best_val_auc=best_auc,
               pca_components=selected_args.pca_components, learning_rate=selected_args.learning_rate,
               effective_pca_components=parts["train"].X.shape[1] if args.pca else None,
               pca=args.pca, encoding=expected["encoding"], data_token_count=parts["train"].X.shape[1], test_loss=test_loss,
               seed=settings.SEED, device=str(device), model_id=expected["run"]["model_id"], class_weight=args.class_weight,
               smoke=args.smoke, n_train=len(indices["outer_train"]), n_test=len(indices["outer_test"]))
    predictions = prediction_rows(common, data, indices["outer_test"], predicted, scores, classes, "probability")
    save_csv(folder / "metrics.csv", [row])
    save_csv(folder / "predictions.csv", predictions)
    save_json(folder / "config.json", dict(expected, loss=loss_records, selected_config=selected,
                                           selected_epochs=best_epoch, best_val_auc=best_auc))
    # checkpoint 包含最终模型全部权重；预处理器和类别顺序与之配套。
    torch.save(dict(state_dict={k: v.cpu() for k, v in model.state_dict().items()},
                    model_type=args.model, input_dim=parts["train"].X.shape[1],
                    input_shape=list(parts["train"].X.shape[1:]), data_type=data["data_type"],
                    pca=args.pca, encoding=expected["encoding"],
                    num_classes=len(classes), classes=classes.tolist(),
                    prompt_length=args.prompt_length,
                    bert_config=model.bert.config.to_dict() if args.model == "bert" else None,
                    selected_config=selected, selected_epochs=best_epoch,
                    run_config=expected, loss=loss_records), folder / "checkpoint.pt")
    with (folder / "preprocessor.pkl").open("wb") as stream:
        pickle.dump(preprocessor, stream)
    files = ("config.json", "history.csv", "candidates.csv", "metrics.csv", "predictions.csv", "checkpoint.pt", "preprocessor.pkl")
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
        required = {"config.json", "history.csv", "candidates.csv", "metrics.csv", "predictions.csv", "checkpoint.pt", "preprocessor.pkl"}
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
    if args.model == "bert" and (not (model_dir / "config.json").is_file() or not (model_dir / "model.safetensors").is_file()):
        raise FileNotFoundError("缺少本地 BERT 权重；请单独执行 uv run python -m project2.download_model")
    args.model_dir = model_dir
    config = dict(
        datasets=args.datasets, folds=args.folds, device=str(device), seed=settings.SEED,
        model_id=settings.MODEL_ID if args.model == "bert" else "linear",
        model_dir=str(model_dir) if args.model == "bert" else None, smoke=args.smoke,
        prompt_length=args.prompt_length, max_epochs=args.max_epochs, patience=args.patience,
        batch_size=args.batch_size, learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        pca=args.pca, pca_components=args.pca_components if args.pca else None,
        num_threads=args.num_threads, class_weight=args.class_weight,
        tune=args.tune, pca_grid=args.pca_grid if args.pca else [], lr_grid=args.lr_grid if args.tune else [],
        torch_version=str(torch.__version__), numpy_version=np.__version__,
        model_files={name: file_hash(model_dir / name) for name in ("config.json", "model.safetensors")}
                    if args.model == "bert" else {},
    )
    if args.resume:
        output = Path(args.resume).resolve()
        if not (output / "config.json").is_file() or read_json(output / "config.json") != config:
            raise ValueError("恢复目录配置与本次运行不一致；请使用原参数或创建新结果目录")
    else:
        label = "project2_smoke" if args.smoke else "project2"
        if args.model == "linear":
            label += "_linear"
        if not args.pca:
            label += "_bert_no_pca"
        if args.tune:
            label += "_tune"
        output = settings.PROJECT_DIR / "results" / f"{label}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        output.mkdir(parents=True, exist_ok=False)
        save_json(output / "config.json", config)
    print(f"结果目录：{output}", flush=True)
    metrics, predictions, history = [], [], []
    for name in args.datasets:
        data = load_dataset_features(name, pca=args.pca)
        for fold in args.folds:
            indices = load_fold_indices(name, data, fold)
            # 直接记录已有索引供恢复匹配，不扫描数据内容或重新验证划分。
            expected = dict(run=config, dataset=name, fold=fold,
                            split_indices={key: value.tolist() for key, value in indices.items()},
                            feature_shape=list(data["X"].shape), classes=data["classes"].tolist(),
                            raw_shape=data["raw_shape"],
                            encoding="region_shared_linear" if not args.pca and data["data_type"] == "fmri" else "scalar_affine",
                            label_to_index=label_mapping(data["classes"]))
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
    parser.add_argument("--model", choices=("bert", "linear"), default="bert",
                        help="bert：冻结 BERT；linear：预处理后直接线性分类")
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
    parser.add_argument("--class-weight", choices=("none", "balanced"), default="none")
    parser.add_argument("--pca-components", type=int, default=settings.PCA_MAX_COMPONENTS)
    parser.add_argument("--pca", action=argparse.BooleanOptionalAction, default=True,
                        help="默认启用 PCA；--no-pca 使用原表格/90个脑区 token（仅 BERT 固定参数）")
    add_tuning_arguments(parser)
    parser.add_argument("--num-threads", type=int, default=1, help="CPU线程数，小模型默认1")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke", action="store_true", help="仅一个数据集一折、最多2轮，结果标记smoke")
    args = parser.parse_args(argv)
    if args.model == "linear":
        args.prompt_length = 0
    if min(args.max_epochs, args.patience, args.batch_size, args.pca_components, args.num_threads) < 1 or args.prompt_length < 0:
        parser.error("轮数、patience、batch_size、PCA维数和线程数须为正数；Prompt长度须非负")
    if args.learning_rate <= 0 or args.weight_decay < 0:
        parser.error("学习率须为正数，weight_decay须非负")
    validate_tuning_args(args, parser)
    if not args.pca and (args.model != "bert" or args.tune):
        parser.error("--no-pca 当前仅支持 --model bert 的固定参数训练，不能与 --tune 混用")
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.folds)) != len(args.folds):
        parser.error("数据集与折编号不能重复")
    if args.smoke and (len(args.datasets) != 1 or len(args.folds) != 1 or args.max_epochs > 2):
        parser.error("--smoke 必须显式指定一个数据集、一折，并设置 --max-epochs 不超过2")
    return args


if __name__ == "__main__":
    run(parse_args())
