"""构建分类模型，只返回模型，不训练或调参。"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_model(name, seed=42):
    """按名称返回新模型：svm 或 random_forest。

    后续调用 fit 时，SVM 的标准化参数只从传入的训练数据中学习。
    """
    name = name.lower()

    if name == "svm":
        # 将标准化和分类放在同一流程中，避免提前在全体数据上拟合。
        return Pipeline([
            ("scaler", StandardScaler()),
            ("svc", SVC(C=1, kernel="rbf", gamma="scale", random_state=seed,
                        decision_function_shape="ovr", probability=False)),
        ])

    if name == "random_forest":
        # 随机森林直接使用特征，不进行标准化；其余参数保持默认。
        return RandomForestClassifier(
            n_estimators=200,
            random_state=seed,
            n_jobs=4,  # 同时使用4个并行任务
        )
    raise ValueError(f"未知模型：{name}，应为 svm 或 random_forest")


def build_mlp(input_dim, n_classes, hidden_layers):
    """两个隐藏层均使用 Linear → ReLU → Dropout，输出原始分类分数。"""
    from torch import nn

    layers = []
    for width in hidden_layers:
        layers.extend([nn.Linear(input_dim, width), nn.ReLU(), nn.Dropout(0.3)])
        input_dim = width
    layers.append(nn.Linear(input_dim, n_classes))
    return nn.Sequential(*layers)
