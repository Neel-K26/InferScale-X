"""Fast tests for Qwen2 support: QKV bias, tied embeddings and the loader. No downloads.
Reference: HF Qwen2ForCausalLM (eager) with tiny random weights.
Logits: |out - ref| <= atol + rtol * |ref|. fp32: 1e-5, 1e-5. bf16: exact."""

import json

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.engine.kv_cache import KVCache
from src.engine.loader import config_from_hf, load_model
from tests.test_decoder import DTYPES, TOL
from tests.test_rope import assert_close


def save_tiny_qwen(directory, dtype, tied):
    """A tiny random HF Qwen2 checkpoint with non-zero biases, written to disk."""
    torch.manual_seed(0)
    model = Qwen2ForCausalLM(Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=tied,
        rms_norm_eps=1e-6, rope_parameters={"rope_type": "default", "rope_theta": 1e6}))
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(".bias"):  # HF initialises them to zero, which would hide a bug
                p.normal_(0, 0.5)
    model.to(dtype).save_pretrained(directory)


@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
@DTYPES
def test_loaded_model_matches_hf(tmp_path, dtype, tied):
    save_tiny_qwen(tmp_path, dtype, tied)
    ours = load_model(tmp_path)
    reference = Qwen2ForCausalLM.from_pretrained(tmp_path, dtype=dtype, attn_implementation="eager")
    ids = torch.randint(0, 128, (2, 9), generator=torch.Generator().manual_seed(1))
    cache = KVCache(2)
    with torch.no_grad():
        ref = reference(ids, use_cache=False).logits
        assert_close(ours(ids), ref, TOL[dtype])
        chunked = torch.cat([ours(ids[:, a:b], cache) for a, b in ((0, 6), (6, 7), (7, 9))], dim=1)
    if dtype == torch.float32:  # bf16 chunks need not equal one full pass
        assert_close(chunked, ref, TOL[dtype])


@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_dtype_tying_and_bias(tmp_path, tied):
    save_tiny_qwen(tmp_path, torch.bfloat16, tied)
    model = load_model(tmp_path)
    assert all(p.dtype == torch.bfloat16 and not p.is_meta for p in model.parameters())
    attention = model.layers[0].self_attn
    assert all(m.bias is not None for m in (attention.q_proj, attention.k_proj, attention.v_proj))
    assert attention.o_proj.bias is None and model.layers[0].mlp.up_proj.bias is None
    assert (model.lm_head.weight is model.embed_tokens.weight) == tied
    model.to(torch.float32)  # the real-weight test upcasts in place: tying must survive
    assert (model.lm_head.weight is model.embed_tokens.weight) == tied


QWEN = dict(model_type="qwen2", hidden_act="silu", use_sliding_window=False, vocab_size=151936,
            hidden_size=896, intermediate_size=4864, num_hidden_layers=24, num_attention_heads=14,
            num_key_value_heads=2, rms_norm_eps=1e-6, rope_theta=1e6, tie_word_embeddings=True)


def test_config_translation():
    config = config_from_hf(QWEN)
    assert (config.head_dim, config.num_layers, config.num_kv_heads) == (64, 24, 2)
    assert (config.rope_theta, config.rms_eps) == (1e6, 1e-6)
    assert config.qkv_bias and config.tie_word_embeddings


@pytest.mark.parametrize("change", [
    {"model_type": "llama"}, {"hidden_act": "gelu"}, {"use_sliding_window": True},
    {"rope_scaling": {"type": "linear", "factor": 2.0}},
    {"rope_parameters": {"rope_type": "yarn", "rope_theta": 1e6}},
], ids=["model_type", "activation", "sliding", "rope_scaling", "rope_type"])
def test_config_rejects_unsupported(change):
    pytest.raises(ValueError, config_from_hf, QWEN | change)


def test_tied_config_with_stored_head_is_rejected(tmp_path):
    save_tiny_qwen(tmp_path, torch.float32, tied=False)  # stores lm_head.weight
    path = tmp_path / "config.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"tie_word_embeddings": True}))
    pytest.raises(ValueError, load_model, tmp_path)
