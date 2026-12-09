from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ComposerConfig:
    vocab_size: int
    block_size: int = 512     # Context window in TSD tokens (~15-25s of dense piano)
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 6
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ComposerConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout

        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(b, t, c)
        return self.resid_drop(self.proj(y))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ComposerConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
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


class SymbolicPianoTransformer(nn.Module):
    """Autoregressive Causal Decoder Transformer for symbolic piano composition."""

    def __init__(self, cfg: ComposerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.block_size, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        # Weight tying between input embeddings and output projection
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

        pos = torch.arange(0, t, device=idx.device, dtype=torch.long)
        x = self.drop(self.token_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 800,
        temperature: float = 0.90,
        top_p: float = 0.92,
        min_p: float = 0.0,
        rep_penalty: float = 1.06,
        rep_window: int = 24,
        penalize_token_ids: set[int] | None = None,
        scale_token_ids: set[int] | None = None,
        scale_bias: float = 0.0,
    ) -> torch.Tensor:
        self.eval()
        idx = prompt_ids

        # Precompute vectorized soft scale bias once before the autoregressive loop
        bias_vec = None
        if scale_bias != 0.0 and scale_token_ids:
            bias_vec = torch.zeros(self.cfg.vocab_size, device=idx.device, dtype=torch.float32)
            bias_vec[list(scale_token_ids)] = scale_bias

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :].float()

            # 1. Pitch-only repetition penalty
            if rep_penalty > 1.0 and penalize_token_ids:
                recent = idx[0, -rep_window:].tolist()
                for tok in set(recent):
                    if tok in penalize_token_ids:
                        if logits[0, tok] > 0:
                            logits[0, tok] /= rep_penalty
                        else:
                            logits[0, tok] *= rep_penalty

            # 2. Soft tonal anchor (gentle logit boost to in-scale pitches)
            if bias_vec is not None:
                logits = logits + bias_vec

            # 3. Temperature scaling
            logits = logits / max(temperature, 1e-5)

            # 4. Min-p filtering: adaptive cutoff relative to top token probability
            if min_p > 0.0:
                probs = F.softmax(logits, dim=-1)
                max_prob = probs.max(dim=-1, keepdim=True).values
                min_mask = probs < (min_p * max_prob)
                # Always keep the single most probable token unmasked
                top_idx = probs.argmax(dim=-1, keepdim=True)
                min_mask.scatter_(-1, top_idx, False)
                logits = logits.masked_fill(min_mask, float("-inf"))

            # 5. Top-p (Nucleus) filtering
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

            idx = torch.cat([idx, next_token], dim=1)
        return idx