"""数值编码、Soft Prompt、冻结 BERT 与线性分类头。"""

from pathlib import Path

import torch
from torch import nn

from .settings import MODEL_DIR, PROMPT_LENGTH


def load_frozen_bert(model_dir=MODEL_DIR):
    """加载本地权重，不触发下载；保留梯度向后续输入的回传路径。"""
    model_dir = Path(model_dir)
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(
            f"Local model not found: {model_dir}. "
            "Run: uv run python -m project2.download_model"
        )

    from transformers import AutoModel

    bert = AutoModel.from_pretrained(
        model_dir, local_files_only=True, use_safetensors=True,
    )
    bert.requires_grad_(False)
    bert.eval()
    return bert


class NumericPromptClassifier(nn.Module):
    """输入 [batch, input_dim]，输出未归一化的 [batch, num_classes] logits。

    默认从本地加载 BERT；bert 参数可用于注入本地构造的模型。
    """

    def __init__(
        self, input_dim, num_classes, prompt_length=PROMPT_LENGTH,
        model_dir=MODEL_DIR, *, bert=None,
    ):
        super().__init__()
        if input_dim < 1 or num_classes < 2 or prompt_length < 0:
            raise ValueError("要求 input_dim >= 1、num_classes >= 2、prompt_length >= 0")

        self.bert = load_frozen_bert(model_dir) if bert is None else bert
        if input_dim + prompt_length > self.bert.config.max_position_embeddings:
            raise ValueError("数据 token 与 Prompt 总长度超过 BERT 位置编码上限")
        self.bert.requires_grad_(False)
        self.bert.eval()
        self.input_dim = input_dim
        self.prompt_length = prompt_length
        hidden_size = self.bert.config.hidden_size

        # 每一维使用独立参数，保留特征位置身份。
        self.value_weight = nn.Parameter(torch.empty(input_dim, hidden_size))
        self.value_bias = nn.Parameter(torch.empty(input_dim, hidden_size))
        self.prompt = nn.Parameter(torch.empty(prompt_length, hidden_size))
        for parameter in (self.value_weight, self.value_bias, self.prompt):
            nn.init.normal_(parameter, mean=0.0, std=0.02)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def train(self, mode=True):
        """编码器与分类头跟随 mode，冻结 BERT 始终关闭 dropout。"""
        super().train(mode)
        self.bert.eval()
        return self

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(f"输入形状必须为 [batch, {self.input_dim}]")
        data_tokens = x.unsqueeze(-1) * self.value_weight + self.value_bias
        prompt_tokens = self.prompt.unsqueeze(0).expand(x.shape[0], -1, -1)
        tokens = torch.cat((prompt_tokens, data_tokens), dim=1)
        attention_mask = torch.ones(
            tokens.shape[:2], dtype=torch.long, device=tokens.device,
        )
        # 冻结参数但保留计算图，让梯度回传到数值编码与 Prompt。
        output = self.bert(inputs_embeds=tokens, attention_mask=attention_mask)
        pooled = output.last_hidden_state[:, self.prompt_length:, :].mean(dim=1)
        return self.classifier(pooled)
