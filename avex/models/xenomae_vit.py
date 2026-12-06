"""XenoMAE (ESP bioacoustic-ssl, a.k.a. BirdMAE v2) ViT-B/16 encoder and mel front-end, as plain torch.

A transcription of the published ``hf_model`` code (github.com/earthspecies/bioacoustic-ssl,
``hf_model/modeling_xenomae.py`` and ``feature_extraction_xenomae.py``) with the same parameter names, so the
``model.safetensors`` of the exported ``base`` artifact loads with a strict key match. Only torch and torchaudio
are imported (no transformers), and outputs are bit-identical to the published model in float32 at eval time
(scripts/perch2/check_xenomae_backbone.py checks this). Additions, all off by default: stochastic depth
(``drop_path``, training only) and per-block gradient checkpointing.

Input contract (from the model card): a 5 s, 32 kHz clip, peak-normalised, 128-bin power mel (1024-point FFT,
320 hop, 50 Hz floor), dB with an 80 dB per-sample floor, rescaled ``2 * (dB + 80) / 80 - 1``, padded to
512 frames. The encoder has a fixed (8 x 32) patch grid; longer audio must be cut into 5 s chunks.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.transforms as T
from torch.utils.checkpoint import checkpoint

SAMPLE_RATE = 32000
CLIP_SAMPLES = 160000
N_MELS, N_FRAMES, PATCH = 128, 512, 16
GRID = (N_MELS // PATCH, N_FRAMES // PATCH)  # (8, 32)


def sincos_pos_embed(dim: int, gh: int, gw: int) -> torch.Tensor:
    """Fixed 2-D sincos table with a zero CLS row (overwritten by the checkpoint's own buffer).

    Returns
    -------
    torch.Tensor
        ``(1 + gh * gw, dim)``.
    """

    def one(d: int, pos: torch.Tensor) -> torch.Tensor:
        omega = torch.arange(d // 2, dtype=torch.float32)
        omega /= d / 2.0
        omega = 1.0 / 10000**omega
        out = torch.einsum("m,d->md", pos.reshape(-1), omega)
        return torch.cat([torch.sin(out), torch.cos(out)], dim=1)

    grid = torch.stack(
        torch.meshgrid(torch.arange(gw, dtype=torch.float32), torch.arange(gh, dtype=torch.float32), indexing="xy"),
        dim=0,
    ).reshape(2, 1, gh, gw)
    emb = torch.cat([one(dim // 2, grid[0]), one(dim // 2, grid[1])], dim=1)
    return torch.cat([torch.zeros(1, dim), emb], dim=0)


class XenoMAEFrontend(nn.Module):
    """Waveform chunks (N, 160000) at 32 kHz -> (N, 1, 128, 512) scaled log-mel, in float32."""

    def __init__(self) -> None:
        super().__init__()
        self.mel = T.MelSpectrogram(
            sample_rate=SAMPLE_RATE, n_fft=1024, win_length=1024, hop_length=320, n_mels=N_MELS, f_min=50.0,
            f_max=None, power=2.0,
        )
        self.db = T.AmplitudeToDB(stype="power", top_db=80.0)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:  # noqa: D102
        wav = wav.float()
        peak = wav.abs().amax(dim=-1, keepdim=True)
        wav = torch.where(peak > 0, wav / torch.where(peak > 0, peak, torch.ones_like(peak)), wav)
        wav = wav[..., :CLIP_SAMPLES]
        if wav.size(-1) < CLIP_SAMPLES:
            wav = F.pad(wav, (0, CLIP_SAMPLES - wav.size(-1)))
        spec = self.db(self.mel(wav).unsqueeze(1))  # channel axis first: per-sample top_db floor
        spec = 2 * (spec + 80.0) / 80.0 - 1
        spec = spec[..., :N_MELS, :N_FRAMES]
        return F.pad(spec, (0, N_FRAMES - spec.size(-1), 0, N_MELS - spec.size(-2)))


class PatchEmbed(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(1, dim, kernel_size=PATCH, stride=PATCH)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.proj(x).flatten(2).transpose(1, 2)


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.num_heads = heads
        hd = dim // heads
        self.scale = hd**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)
        self.q_norm = nn.LayerNorm(hd)  # default eps, as published
        self.k_norm = nn.LayerNorm(hd)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, c // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = self.q_norm(q), self.k_norm(k)
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, scale=self.scale)
        return self.proj(x.transpose(1, 2).reshape(b, n, c))


class Mlp(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim * 4)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, drop_path: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim)
        self.drop_path = float(drop_path)

    def _dp(self, y: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_path <= 0:
            return y
        keep = 1.0 - self.drop_path
        mask = y.new_empty(y.size(0), 1, 1).bernoulli_(keep)
        return y * mask / keep

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        x = x + self._dp(self.attn(self.norm1(x)))
        return x + self._dp(self.mlp(self.norm2(x)))


class XenoMAEEncoder(nn.Module):
    """ViT-B/16 encoder; state-dict compatible with the published ``XenoMAEModel``."""

    def __init__(self, dim: int = 768, depth: int = 12, heads: int = 12, drop_path: float = 0.0) -> None:
        super().__init__()
        self.depth = depth
        self.patch_embed = PatchEmbed(dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.register_buffer("pos_embed", sincos_pos_embed(dim, *GRID).unsqueeze(0))
        dpr = [drop_path * i / max(1, depth - 1) for i in range(depth)]  # linear stochastic-depth ramp
        self.blocks = nn.ModuleList([Block(dim, heads, dpr[i]) for i in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.grad_ckpt = False

    def _joint_pos(self, k: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Position table for k chunks laid side by side in time: chunk c takes time columns 32c .. 32c + 31.

        The sincos table depends only on the integer (row, column) coordinates, so the first chunk's rows are
        exactly the pretrained table and later chunks continue the time axis. Returns (k * 256, dim), chunk-major,
        each chunk in the encoder's own (row-major 8 x 32) token order.
        """
        cache = self.__dict__.setdefault("_joint_pos_cache", {})
        key = (k, device, dtype)
        if key not in cache:
            gh, gw = GRID
            dim = self.pos_embed.shape[-1]
            full = sincos_pos_embed(dim, gh, gw * k)[1:]  # (gh * gw * k, dim), index h * (gw * k) + w
            idx = torch.tensor([h * gw * k + c * gw + w for c in range(k) for h in range(gh) for w in range(gw)])
            cache[key] = full[idx].to(device=device, dtype=dtype)
        return cache[key]

    def forward(
        self, spec: torch.Tensor, return_hidden: bool = False, joint_chunks: int = 1
    ) -> Tuple[torch.Tensor, Optional[List[torch.Tensor]]]:
        """(N, 1, 128, 512) -> final normed tokens (N, 257, dim), CLS first; optionally every raw block output.

        ``joint_chunks = k > 1``: the N = B * k chunks (chunk-major per clip) are encoded as ONE sequence per clip
        of 1 + k * 256 tokens (attention across chunks; time positions continue across chunks), returning
        (B, 1 + k * 256, dim). k = 1 is the published model unchanged.

        Returns
        -------
        tuple[torch.Tensor, list[torch.Tensor] | None]
            Normed last-layer tokens and (if requested) the 12 raw block outputs.
        """
        if joint_chunks > 1:
            k = joint_chunks
            x = self.patch_embed(spec)  # (B * k, 256, dim)
            x = x.reshape(spec.shape[0] // k, k * x.shape[1], x.shape[2])
            x = x + self._joint_pos(k, x.device, x.dtype).unsqueeze(0)
            cls = self.cls_token + self.pos_embed[:, :1, :]
            x = torch.cat([cls.expand(x.shape[0], -1, -1), x], dim=1)
        else:
            x = self.patch_embed(spec) + self.pos_embed[:, 1:, :]
            cls = self.cls_token + self.pos_embed[:, :1, :]
            x = torch.cat([cls.expand(spec.shape[0], -1, -1), x], dim=1)
        hidden: Optional[List[torch.Tensor]] = [] if return_hidden else None
        for blk in self.blocks:
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
            if hidden is not None:
                hidden.append(x)
        return self.norm(x), hidden

    def forward_masked(
        self, spec: torch.Tensor, mask_ratio: float, noise: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """MAE forward of their ViTEncoder (commit 6c3c6fd): random masking AFTER the position embedding, CLS
        prepended, kept tokens through the blocks, final norm. ``noise`` (N, 256) defaults to ``torch.rand``, drawn
        exactly where theirs draws it, so a fixed seed gives the same mask.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
            latent (N, 1 + len_keep, dim), mask (N, 256; 1 = masked), ids_restore (N, 256).
        """
        x = self.patch_embed(spec) + self.pos_embed[:, 1:, :]
        n, length, d = x.shape
        len_keep = int(length * (1 - mask_ratio))
        if noise is None:
            noise = torch.rand(n, length, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)
        ids_keep = ids_shuffle[:, :len_keep]
        x = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).expand(-1, -1, d))
        mask = torch.ones(n, length, device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)
        cls = self.cls_token + self.pos_embed[:, :1, :]
        x = torch.cat([cls.expand(n, -1, -1), x], dim=1)
        for blk in self.blocks:
            if self.grad_ckpt and self.training and torch.is_grad_enabled():
                x = checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.norm(x), mask, ids_restore

    def layer_id(self, name: str) -> int:
        """Layer index for layer-wise LR decay: 0 = patch / position / CLS, i + 1 = block i, depth + 1 = final norm.

        Returns
        -------
        int
            The layer index of parameter ``name`` (relative to this module).
        """
        if name.startswith(("patch_embed", "cls_token", "pos_embed")):
            return 0
        if name.startswith("blocks."):
            return int(name.split(".")[1]) + 1
        return self.depth + 1


def layer_decay_scales(encoder: XenoMAEEncoder, decay: float, top_scale: float = 1.0) -> dict:
    """``{param name: lr scale}``: ``top_scale * decay ** (depth + 1 - layer_id)``.

    Returns
    -------
    dict[str, float]
        Learning-rate multiplier of every encoder parameter.
    """
    top = encoder.depth + 1
    return {n: float(top_scale * math.pow(decay, top - encoder.layer_id(n))) for n, _ in encoder.named_parameters()}


class XenoMAEDecoder(nn.Module):
    """Their MAE ViTDecoder (commit 6c3c6fd, configs/module/model/mae.yaml: 512 dim, 8 blocks, 16 heads, QK-norm,
    sincos positions); state-dict compatible with the ``decoder.*`` keys of the pretraining checkpoint."""

    def __init__(self, encoder_dim: int = 768, dim: int = 512, depth: int = 8, heads: int = 16) -> None:
        super().__init__()
        self.embed = nn.Linear(encoder_dim, dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.register_buffer("pos_embed", sincos_pos_embed(dim, *GRID).unsqueeze(0))
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, PATCH * PATCH)

    def forward(self, x: torch.Tensor, ids_restore: torch.Tensor) -> torch.Tensor:  # noqa: D102
        x = self.embed(x)
        mask_tokens = self.mask_token.expand(x.shape[0], ids_restore.shape[1] + 1 - x.shape[1], -1)
        x_ = torch.cat([x[:, 1:, :], mask_tokens.to(x.dtype)], dim=1)
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).expand(-1, -1, x_.shape[2]))
        x = torch.cat([x[:, :1, :], x_], dim=1) + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.norm(x))[:, 1:, :]


def mae_loss(spec: torch.Tensor, pred: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Their MAE loss: per-patch normalised targets (norm_pix_loss, unbiased variance + 1e-4), mean squared error
    over the masked patches. ``spec`` (N, 1, 128, 512), ``pred`` (N, 256, 256), ``mask`` (N, 256)."""
    n = spec.shape[0]
    h, w = spec.shape[2] // PATCH, spec.shape[3] // PATCH
    target = spec.reshape(n, 1, h, PATCH, w, PATCH)
    target = torch.einsum("nchpwq->nhwpqc", target).reshape(n, h * w, PATCH * PATCH)
    mean = target.mean(dim=-1, keepdim=True)
    var = target.var(dim=-1, keepdim=True)
    target = (target - mean) / (var + 1.0e-4) ** 0.5
    loss = ((pred.float() - target) ** 2).mean(dim=-1)
    return (loss * mask).sum() / mask.sum()
