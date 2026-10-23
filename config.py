"""配置并读取已有预处理结果，不重新处理数据或划分五折。"""

from pathlib import Path
import json

import numpy as np


# 相对于本文件定位结果，从其他工作目录运行也可以正确读取。
PROJECT_DIR = Path(__file__).resolve().parent
RUN_DIR = PROJECT_DIR / "preprocessing" / "run_20261018_155058_857116"

# path 指向每套数据的结果目录；data_type 区分表格和脑区时序数据。
DATASETS = {
    "ADNI_3class": {
        "path": RUN_DIR / "ADNI_3class",
        "data_type": "tabular",
    },
    "ADNI_90_120_fMRI": {
        "path": RUN_DIR / "ADNI_90_120_fMRI",
        "data_type": "fmri",
    },
    "FTD_90_200_fMRI": {
        "path": RUN_DIR / "FTD_90_200_fMRI",
        "data_type": "fmri",
    },
    "OCD_90_200_fMRI": {
        "path": RUN_DIR / "OCD_90_200_fMRI",
        "data_type": "fmri",
    },
    "PPMI": {
        "path": RUN_DIR / "PPMI",
        "data_type": "tabular",
    },
}


def load_dataset(name):
    """按配置名称读取一套数据，返回包含数组、标签、五折和重复组的字典。

    folds[0] 是第1折，依此类推；索引均指向完整 X 的行号。
    """
    config = DATASETS[name]
    folder = config["path"]
    label_mapping = json.loads(
        (folder / "label_mapping.json").read_text(encoding="utf-8")
    )

    # 直接读取已保存的三分类标签和 OCD 重复组，不生成新标签或新划分。
    with np.load(folder / "data.npz", allow_pickle=False) as saved:
        folds = []
        for fold in range(1, 6):
            folds.append({
                "outer_train_idx": saved[f"fold_{fold}_outer_train_idx"],
                "outer_test_idx": saved[f"fold_{fold}_outer_test_idx"],
            })

        data = {
            "X": saved["X"],
            "y": saved["y"],
            "sample_id": saved["sample_id"],
            "label_mapping": label_mapping,
            "folds": folds,
            "duplicate_group_id": saved["duplicate_group_id"],
            "data_type": config["data_type"],
        }
    return data


if __name__ == "__main__":
    # 只打印形状和各类别记录数，验证五套数据均可读取。
    for name in DATASETS:
        data = load_dataset(name)
        class_counts = {}
        for label, value in data["label_mapping"].items():
            class_counts[label] = int(np.count_nonzero(data["y"] == value))
        print(
            f"{name}：X形状={data['X'].shape}，"
            f"y形状={data['y'].shape}，类别数量={class_counts}"
        )
