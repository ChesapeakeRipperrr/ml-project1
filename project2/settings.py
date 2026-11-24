"""Project 2 的路径和固定默认配置；导入时不加载数据或模型。"""

from pathlib import Path

# 根目录 config.py 提供 Project 1 共用的数据集定义。
from config import DATASETS

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "google/bert_uncased_L-2_H-128_A-2"
MODEL_DIR = PROJECT_DIR / "pretrained" / "bert-tiny"

SEED = 42
# PCA 实际维数还需受特征数量和训练样本数量限制。
PCA_MAX_COMPONENTS = 32
PROMPT_LENGTH = 8
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS = 100
PATIENCE = 15
