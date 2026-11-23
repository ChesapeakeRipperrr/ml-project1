"""统一五项指标、连续预测分数和外层折汇总；不训练模型。"""

import json

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score


METRICS = ("auc", "f1", "accuracy", "precision", "recall")


def classification_metrics(y_true, y_pred, scores, classes, score_type):
    """二分类以1为正类；多分类逐类计算OvR-AUC后宏平均。"""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    classes, scores = np.asarray(classes), np.asarray(scores, dtype=np.float64)
    if classes.ndim != 1 or len(classes) < 2 or len(np.unique(classes)) != len(classes):
        raise ValueError("类别顺序必须是一维、不重复且至少含两个类别")
    if y_true.ndim != 1 or y_pred.shape != y_true.shape or len(y_true) == 0:
        raise ValueError("真实标签与预测标签必须是一维且长度相同、非空")
    if set(np.unique(y_true)) != set(classes):
        raise ValueError("评估集缺少必要类别，或含未知类别，无法按约定计算AUC")
    if not np.isin(y_pred, classes).all():
        raise ValueError("预测标签含未知类别")
    if scores.shape != (len(y_true), len(classes)) or not np.isfinite(scores).all():
        raise ValueError("连续分数必须为有限的（样本数，类别数）矩阵")
    if score_type not in ("decision_function", "probability"):
        raise ValueError("分数类型必须为 decision_function 或 probability")
    if score_type == "probability":
        if (scores < 0).any() or (scores > 1).any() or not np.allclose(scores.sum(axis=1), 1, atol=1e-6):
            raise ValueError("概率必须在0到1内，且每条记录各类概率之和为1")

    binary = len(classes) == 2
    if binary:
        if set(classes) != {0, 1}:
            raise ValueError("本项目二分类标签应为0和1，正类固定为1")
        positive_column = int(np.flatnonzero(classes == 1)[0])
        auc = roc_auc_score(y_true, scores[:, positive_column])
    else:
        # 按列做二分类AUC，也允许SVM未归一化的OvR决策分数。
        auc = np.mean([roc_auc_score(y_true == label, scores[:, i])
                       for i, label in enumerate(classes)])
    average = "binary" if binary else "macro"
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, average=average, pos_label=1, zero_division=0,
    )
    return dict(auc=float(auc), f1=float(f1), accuracy=float(accuracy_score(y_true, y_pred)),
                precision=float(precision), recall=float(recall),
                class_order=json.dumps(classes.astype(int).tolist()),
                metric_average=average, auc_average="binary" if binary else "macro_ovr",
                positive_label=1 if binary else "", score_type=score_type)


def model_scores(model, X, model_name, classes):
    """读取传统模型分数，并按指定类别顺序排列列。"""
    actual = np.asarray(model.classes_)
    if set(actual) != set(classes):
        raise ValueError("模型类别与任务类别不一致")
    if model_name == "svm":
        values = model.decision_function(X)
        # 二分类margin朝向classes_[1]，展开后与多分类使用相同保存格式。
        scores = np.column_stack([-values, values]) if values.ndim == 1 else values
        score_type = "decision_function"
    elif model_name == "random_forest":
        scores, score_type = model.predict_proba(X), "probability"
    else:
        raise ValueError(f"未知传统模型：{model_name}")
    columns = [int(np.flatnonzero(actual == label)[0]) for label in classes]
    return scores[:, columns], score_type


def prediction_rows(common, data, indices, predicted, scores, classes, score_type):
    """固定score_0到score_3，方便五套任务共用CSV；不存在的类别留空。"""
    rows = []
    for position, (index, label) in enumerate(zip(indices, predicted)):
        row = dict(common, sample_id=data["sample_id"][index],
                   y_true=int(data["y"][index]), y_pred=int(label), score_type=score_type,
                   class_order=json.dumps([int(c) for c in classes]),
                   **{f"score_{i}": "" for i in range(4)})
        for column, category in enumerate(classes):
            row[f"score_{category}"] = float(scores[position, column])
        rows.append(row)
    return rows


def summarize_metrics(rows):
    """各外层折等权平均；样本标准差ddof=1，只有一折时标准差留空。"""
    summary = []
    for dataset, model in dict.fromkeys((r["dataset"], r["model"]) for r in rows):
        group = [r for r in rows if (r["dataset"], r["model"]) == (dataset, model)]
        row = dict(dataset=dataset, model=model, n_folds=len(group),
                   aggregation="unweighted_outer_fold_mean", std_ddof=1)
        for key in ("selection_metric", "class_order", "metric_average", "auc_average", "positive_label", "score_type"):
            row[key] = group[0][key]
        for metric in METRICS:
            values = [float(r[metric]) for r in group]
            row[f"{metric}_mean"] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else ""
        summary.append(row)
    return summary
