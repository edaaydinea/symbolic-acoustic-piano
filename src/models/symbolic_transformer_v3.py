from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ComposerV3Config:
    vocab_size: int
    base_vocab_size: int
    block_size: int = 1024
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 8
    dropout: float = 0.15
    rope_theta: float = 10000.0


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    """First-principles Rotary Positional Embedding (RoPE) for relative distance awareness."""

    def __init__(self, head_dim: int, max_seq_len: int = 2048, theta: float = 10000.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "RoPE requires an even head_dim"
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    def apply_rotary(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = q.size(2)
        cos = self.cos_cached[:, :, :seq_len, :].to(dtype=q.dtype)
        sin = self.sin_cached[:, :, :seq_len, :].to(dtype=q.dtype)
        q_rot = (q * cos) + (rotate_half(q) * sin)
        k_rot = (k * cos) + (rotate_half(k) * sin)
        return q_rot, k_rot


class CausalSelfAttentionRoPE(nn.Module):
    def __init__(self, cfg: ComposerV3Config, rope: RotaryEmbedding) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout
        self.rope = rope

        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        q, k = self.rope.apply_rotary(q, k)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.resid_drop(self.proj(y))


class TransformerBlockV3(nn.Module):
    def __init__(self, cfg: ComposerV3Config, rope: RotaryEmbedding) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttentionRoPE(cfg, rope)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model),
            nn.GELU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class SymbolicPianoTransformerV3(nn.Module):
    """RoPE Causal Decoder Transformer with periodic control-token conditioning."""

    def __init__(self, cfg: ComposerV3Config) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.rope = RotaryEmbedding(
            head_dim=cfg.d_model // cfg.n_heads,
            max_seq_len=max(2048, cfg.block_size),
            theta=cfg.rope_theta,
        )
        self.blocks = nn.ModuleList([TransformerBlockV3(cfg, self.rope) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Weight tying
        self.lm_head.weight = self.token_emb.weight
        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        b, t = idx.shape
        if t > self.cfg.block_size:
            raise ValueError(f"Sequence length {t} exceeds block_size {self.cfg.block_size}")

        x = self.drop(self.token_emb(idx))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def sample_next_token(
        self,
        idx: torch.Tensor,
        temperature: float = 0.96,
        top_p: float = 0.92,
        min_p: float = 0.02,
        rep_penalty: float = 1.03,
        rep_window: int = 16,
        penalize_token_ids: set[int] | None = None,
        recent_pitches: list[int] | None = None,
        pitch_ngram_n: int = 4,
        pitch_ngram_window: int = 48,
        pitch_ngram_max_repeats: int = 2,
        pitch_ngram_penalty: float = 2.5,
        suppress_control_tokens: bool = True,
        suppress_eos: bool = False,
        eos_id: int = 2,
    ) -> int:
        idx_cond = idx[:, -self.cfg.block_size :]
        logits, _ = self(idx_cond)
        logits = logits[:, -1, :].float()

        # Prevent model from self-generating control tokens; the director injects them cleanly
        if suppress_control_tokens and self.cfg.base_vocab_size < self.cfg.vocab_size:
            logits[:, self.cfg.base_vocab_size :] = float("-inf")
        if suppress_eos:
            logits[:, eos_id] = float("-inf")

        # 1. Mild local token penalty (prevents immediate note stutter)
        if rep_penalty > 1.0 and penalize_token_ids:
            recent = idx[0, -rep_window:].tolist()
            for tok in set(recent):
                if tok in penalize_token_ids:
                    if logits[0, tok] > 0:
                        logits[0, tok] /= rep_penalty
                    else:
                        logits[0, tok] *= rep_penalty

        # 2. Phrase-level pitch n-gram anti-loop penalty (allows motif echo, breaks ostinato lock)
        if (
            pitch_ngram_penalty > 0.0
            and recent_pitches
            and len(recent_pitches) >= pitch_ngram_n
        ):
            hist = recent_pitches[-pitch_ngram_window:]
            prefix_len = pitch_ngram_n - 1
            prefix = hist[-prefix_len:]
            counts: dict[int, int] = {}
            for i in range(len(hist) - prefix_len):
                if hist[i : i + prefix_len] == prefix:
                    cand = hist[i + prefix_len]
                    counts[cand] = counts.get(cand, 0) + 1
            for cand_tok, cnt in counts.items():
                if cnt >= pitch_ngram_max_repeats:
                    excess = cnt - pitch_ngram_max_repeats + 1
                    logits[0, cand_tok] -= pitch_ngram_penalty * excess

        logits = logits / max(temperature, 1e-5)

        if min_p > 0.0:
            probs = F.softmax(logits, dim=-1)
            max_prob = probs.max(dim=-1, keepdim=True).values
            min_mask = probs < (min_p * max_prob)
            top_idx = probs.argmax(dim=-1, keepdim=True)
            min_mask.scatter_(-1, top_idx, False)
            logits = logits.masked_fill(min_mask, float("-inf"))

        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            mask = cum_probs > top_p
            mask[..., 1:] = mask[..., :-1].clone()
            mask[..., 0] = False
            sorted_logits = sorted_logits.masked_fill(mask, float("-inf"))
            probs = F.softmax(sorted_logits, dim=-1)
            next_sorted = torch.multinomial(probs, num_samples=1)
            next_token = torch.gather(sorted_idx, -1, next_sorted)
        else:
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        return int(next_token.item())
