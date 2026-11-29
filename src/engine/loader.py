"""Load a local Qwen2 checkpoint (config.json and model.safetensors) into our model."""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from src.engine.decoder import ModelConfig
from src.engine.model import LlamaModel


def config_from_hf(hf: dict) -> ModelConfig:
    """Translate a Qwen2 ``config.json``. Raise ValueError for features we lack."""
    if hf["model_type"] != "qwen2":
        raise ValueError(f"only model_type 'qwen2' is supported, got {hf['model_type']!r}")
    if hf["hidden_act"] != "silu":
        raise ValueError(f"only the silu activation is supported, got {hf['hidden_act']!r}")
    if hf.get("use_sliding_window", False):
        raise ValueError("sliding-window attention is not supported")
    # Newer transformers versions save RoPE settings as a "rope_parameters" dict.
    rope = hf.get("rope_parameters") or {"rope_theta": hf.get("rope_theta")}
    if hf.get("rope_scaling") or rope.get("rope_type", "default") != "default":
        raise ValueError("RoPE scaling is not supported")
    return ModelConfig(
        vocab_size=hf["vocab_size"],
        hidden_size=hf["hidden_size"],
        intermediate_size=hf["intermediate_size"],
        num_layers=hf["num_hidden_layers"],
        num_heads=hf["num_attention_heads"],
        num_kv_heads=hf["num_key_value_heads"],
        head_dim=hf.get("head_dim") or hf["hidden_size"] // hf["num_attention_heads"],
        rms_eps=hf["rms_norm_eps"],
        rope_theta=rope["rope_theta"],
        # Not a config.json key: the Qwen2 architecture always has q/k/v biases.
        qkv_bias=True,
        tie_word_embeddings=hf["tie_word_embeddings"],
    )


def load_model(directory: str | Path) -> LlamaModel:
    """Build the model and attach the checkpoint's tensors, in their stored dtype.

    The tensors stay memory-mapped from model.safetensors (no copy), so don't
    change that file while the model is in use. Sharded checkpoints are not
    supported.
    """
    directory = Path(directory)
    config = config_from_hf(json.loads((directory / "config.json").read_text()))
    with torch.device("meta"):  # shapes only: no weight memory is allocated
        model = LlamaModel(config)

    stored = load_file(directory / "model.safetensors")
    weights = {name.removeprefix("model."): tensor for name, tensor in stored.items()}
    if config.tie_word_embeddings:
        if "lm_head.weight" in weights:
            raise ValueError("config ties the embeddings, but lm_head.weight is stored too")
        weights["lm_head.weight"] = weights["embed_tokens.weight"]
    # strict: every name must match. assign: use these tensors instead of copying.
    model.load_state_dict(weights, strict=True, assign=True)
    model.tie_weights()  # assign=True creates separate parameters, so tie again
    return model.eval()
