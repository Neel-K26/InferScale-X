"""A tiny, randomly initialised Llama-style language model and greedy decoding."""

import torch
from torch import nn

from src.engine.attention import rope_tables
from src.engine.decoder import DecoderLayer, ModelConfig, RMSNorm
from src.engine.kv_cache import KVCache


class LlamaModel(nn.Module):
    """Token embedding, decoder layers, final norm and an untied LM head."""

    def __init__(self, config: ModelConfig, seed: int = 0) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(DecoderLayer(config) for _ in range(config.num_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.tie_weights()
        self._init_weights(seed)

    def tie_weights(self) -> None:
        """If the config asks for it, make lm_head use the embedding's parameter."""
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    def _init_weights(self, seed: int) -> None:
        """Matrices from N(0, 0.02**2), biases zero; norm weights stay at one."""
        if self.embed_tokens.weight.is_meta:
            return  # built without storage; the loader supplies every weight
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            for name, parameter in self.named_parameters():
                if parameter.ndim > 1:
                    parameter.normal_(0.0, 0.02, generator=generator)
                elif name.endswith(".bias"):
                    parameter.zero_()

    def forward(self, input_ids: torch.Tensor, cache: KVCache | None = None) -> torch.Tensor:
        """Return logits ``(B, T, vocab)`` for token IDs ``(B, T)``.

        With a cache, ``input_ids`` holds only the new tokens; the cache is
        updated layer by layer. If a call fails part way, reset the cache.
        """
        past_length = 0 if cache is None else cache.seq_len(0)
        positions = past_length + torch.arange(input_ids.shape[1], device=input_ids.device)
        hidden = self.embed_tokens(input_ids)  # (B, T, hidden)
        cos, sin = rope_tables(
            positions, self.config.head_dim, self.config.rope_theta, hidden.dtype
        )  # each (T, d), shared by all layers

        for index, layer in enumerate(self.layers):
            past_kv = None if cache is None else cache.get(index)
            hidden, present_kv = layer(hidden, cos, sin, past_kv)
            if cache is not None:
                cache.update(index, *present_kv)

        return self.lm_head(self.norm(hidden))  # (B, T, vocab)


@torch.no_grad()
def greedy_decode(
    model: LlamaModel, input_ids: torch.Tensor, max_new_tokens: int, use_cache: bool = True,
    cache=None,
) -> torch.Tensor:
    """Return the prompt ``(B, T)`` followed by ``max_new_tokens`` greedy tokens.

    Every prompt in the batch has the same length. There is no EOS stopping.
    ``cache`` is an empty object with the KVCache interface (default: a new KVCache).
    """
    if cache is not None and (not use_cache or cache.seq_len(0) != 0):
        raise ValueError("a supplied cache must be empty and needs use_cache=True")
    if cache is None and use_cache:
        cache = KVCache(len(model.layers))
    tokens = step_input = input_ids
    for _ in range(max_new_tokens):
        logits = model(step_input, cache)
        next_token = logits[:, -1].argmax(dim=-1, keepdim=True)  # (B, 1)
        tokens = torch.cat((tokens, next_token), dim=1)
        # Cached: feed only the new token. Uncached: feed the whole sequence again.
        step_input = next_token if use_cache else tokens
    return tokens
