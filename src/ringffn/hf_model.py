from __future__ import annotations

from typing import Optional

import torch
from transformers import PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutput

from .ffn import FFNSpec
from .model import ModelConfig, RingFFNModel


class RingFFNConfig(PretrainedConfig):
    model_type = "ringffn"

    def __init__(
        self,
        vocab_size: int = 32_000,
        d_model: int = 768,
        n_layers: int = 12,
        n_heads: int = 12,
        max_seq_len: int = 1024,
        norm_eps: float = 1e-5,
        rope_theta: float = 10_000.0,
        tie_word_embeddings: bool = True,
        ffn: dict | None = None,
        **kwargs,
    ):
        kwargs.pop("max_position_embeddings", None)
        super().__init__(
            vocab_size=vocab_size,
            max_position_embeddings=max_seq_len,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len
        self.norm_eps = norm_eps
        self.rope_theta = rope_theta
        self.ffn = ffn or {
            "kind": "ring_block",
            "d_ff": 3072,
            "window": 384,
            "step": 192,
            "rank": 232,
            "seed": 0,
        }

    def to_model_config(self) -> ModelConfig:
        return ModelConfig(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            max_seq_len=self.max_seq_len,
            norm_eps=self.norm_eps,
            rope_theta=self.rope_theta,
            tie_word_embeddings=self.tie_word_embeddings,
            ffn=FFNSpec(**self.ffn),
        )


class RingFFNForCausalLM(PreTrainedModel):
    config_class = RingFFNConfig
    base_model_prefix = "model"
    main_input_name = "input_ids"
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: RingFFNConfig):
        super().__init__(config)
        self.model = RingFFNModel(config.to_model_config())
        self.lm_head = self.model.lm_head
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.model.lm_head

    def set_output_embeddings(self, value):
        self.model.lm_head = value

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_dict: bool = True,
        **kwargs,
    ):
        logits, loss = self.model(
            input_ids=input_ids,
            labels=labels,
            attention_mask=attention_mask,
        )
        if not return_dict:
            return (logits,) if loss is None else (logits, loss)
        return CausalLMOutput(
            loss=loss,
            logits=logits,
        )
