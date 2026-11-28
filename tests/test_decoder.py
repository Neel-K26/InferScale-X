"""Decoder block tests. Reference: Hugging Face LlamaDecoderLayer (eager) with the same weights.
Check: |out - ref| <= atol + rtol * |ref|. fp32: 1e-5, 1e-5. bf16: exact."""

import pytest
import torch
from transformers import DynamicCache, LlamaConfig
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

from src.engine.attention import rope_tables
from src.engine.decoder import DecoderLayer, ModelConfig
from tests.test_rope import assert_close

TOL = {torch.float32: (1e-5, 1e-5), torch.bfloat16: (0.0, 0.0)}
DTYPES = pytest.mark.parametrize("dtype", TOL, ids=["fp32", "bf16"])
KV_HEADS = pytest.mark.parametrize("kv_heads", [4, 2, 1], ids=["mha", "gqa", "k1"])


def hf_config(c: ModelConfig) -> LlamaConfig:
    return LlamaConfig(
        vocab_size=c.vocab_size, hidden_size=c.hidden_size, intermediate_size=c.intermediate_size,
        num_hidden_layers=c.num_layers, num_attention_heads=c.num_heads,
        num_key_value_heads=c.num_kv_heads, head_dim=c.head_dim, rms_norm_eps=c.rms_eps,
        rope_parameters={"rope_type": "default", "rope_theta": c.rope_theta},
        attention_bias=False, mlp_bias=False, tie_word_embeddings=False, attn_implementation="eager")


def randomise(module):
    """Non-unit norm weights, so a skipped or swapped norm weight is detected."""
    with torch.no_grad():
        for p in module.parameters():
            p.normal_(0, 0.2) if p.ndim > 1 else p.uniform_(0.5, 1.5)


@KV_HEADS
@DTYPES
def test_matches_hf_decoder_layer_over_cached_chunks(dtype, kv_heads):
    torch.manual_seed(0)
    config = ModelConfig(num_kv_heads=kv_heads)
    ours = DecoderLayer(config)
    randomise(ours)
    reference = LlamaDecoderLayer(hf_config(config), layer_idx=0)
    reference.load_state_dict(ours.state_dict(), strict=True)
    ours.to(dtype), reference.to(dtype).eval()

    x = torch.randn(2, 11, config.hidden_size).to(dtype)
    hf_cache, past, start = DynamicCache(), None, 0
    with torch.no_grad():
        for n in (6, 1, 1, 3):
            chunk, positions = x[:, start:start + n], torch.arange(start, start + n)
            cos, sin = rope_tables(positions, config.head_dim, config.rope_theta, dtype)
            S = start + n
            visible = torch.arange(S) <= start + torch.arange(n)[:, None]
            mask = torch.zeros(n, S, dtype=dtype).masked_fill(~visible, torch.finfo(dtype).min)
            ref = reference(chunk, attention_mask=mask[None, None], cache=hf_cache,
                            position_embeddings=(cos[None], sin[None]))
            out, past = ours(chunk, cos, sin, past)
            assert_close(out, ref, TOL[dtype])
            start = S
            assert past[0].shape == (2, kv_heads, S, config.head_dim)


@DTYPES
def test_input_is_not_modified(dtype):
    torch.manual_seed(0)
    config = ModelConfig()
    layer = DecoderLayer(config).to(dtype)
    x = torch.randn(2, 5, config.hidden_size).to(dtype)
    before = x.clone()
    with torch.no_grad():
        layer(x, *rope_tables(torch.arange(5), config.head_dim, config.rope_theta, dtype))
    assert torch.equal(x, before)
