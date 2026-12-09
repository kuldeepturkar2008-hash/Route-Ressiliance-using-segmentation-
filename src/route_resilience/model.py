"""Phase II: RoadExtractionModelV3 (MiT-B2 Encoder + Double-DSC/CBAM Decoder + Detached Occlusion Gate)."""

import os
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_ch: int, embed_dim: int, patch_size: int, stride: int, padding: int):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, embed_dim, kernel_size=patch_size, stride=stride, padding=padding)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor):
        x = self.proj(x)
        b, c, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        return x, (h, w)


class EfficientSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, sr_ratio: int = 1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.sr_ratio = sr_ratio

        self.q = nn.Linear(dim, dim, bias=True)
        self.kv = nn.Linear(dim, dim * 2, bias=True)
        self.proj = nn.Linear(dim, dim)

        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.norm = nn.LayerNorm(dim)
        else:
            self.sr = None
            self.norm = None

    def forward(self, x: torch.Tensor, h: int, w: int):
        b, n, c = x.shape
        q = self.q(x).reshape(b, n, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        if self.sr is not None:
            x_spatial = x.permute(0, 2, 1).reshape(b, c, h, w)
            x_reduced = self.sr(x_spatial).reshape(b, c, -1).permute(0, 2, 1)
            x_reduced = self.norm(x_reduced)
            kv = self.kv(x_reduced).reshape(b, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        else:
            kv = self.kv(x).reshape(b, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)

        k, v = kv[0], kv[1]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)

        out = (attn @ v).transpose(1, 2).reshape(b, n, c)
        return self.proj(out)


class MixFFN(nn.Module):
    def __init__(self, in_features: int, hidden_features: int):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.dwconv = nn.Conv2d(
            hidden_features,
            hidden_features,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=hidden_features,
            bias=True,
        )
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x: torch.Tensor, h: int, w: int):
        b, n, c = x.shape
        x = self.fc1(x)
        x = x.transpose(1, 2).view(b, -1, h, w)
        x = self.dwconv(x)
        x = self.act(x)
        x = x.flatten(2).transpose(1, 2)
        return self.fc2(x)


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, sr_ratio: int = 1, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = EfficientSelfAttention(dim, num_heads=num_heads, sr_ratio=sr_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = MixFFN(dim, hidden_features=int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor, h: int, w: int):
        x = x + self.attn(self.norm1(x), h, w)
        x = x + self.ffn(self.norm2(x), h, w)
        return x


class MiTB2Backbone(nn.Module):
    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.patch_embed1 = OverlapPatchEmbed(in_channels, 64, 7, 4, 3)
        self.block1 = nn.ModuleList([TransformerBlock(64, 1, 8) for _ in range(3)])
        self.norm1 = nn.LayerNorm(64)

        self.patch_embed2 = OverlapPatchEmbed(64, 128, 3, 2, 1)
        self.block2 = nn.ModuleList([TransformerBlock(128, 2, 4) for _ in range(4)])
        self.norm2 = nn.LayerNorm(128)

        self.patch_embed3 = OverlapPatchEmbed(128, 320, 3, 2, 1)
        self.block3 = nn.ModuleList([TransformerBlock(320, 5, 2) for _ in range(6)])
        self.norm3 = nn.LayerNorm(320)

        self.patch_embed4 = OverlapPatchEmbed(320, 512, 3, 2, 1)
        self.block4 = nn.ModuleList([TransformerBlock(512, 8, 1) for _ in range(3)])
        self.norm4 = nn.LayerNorm(512)

    def forward(self, x: torch.Tensor):
        b = x.shape[0]
        x, (h1, w1) = self.patch_embed1(x)
        for blk in self.block1:
            x = blk(x, h1, w1)
        e1 = self.norm1(x).transpose(1, 2).view(b, 64, h1, w1)

        x, (h2, w2) = self.patch_embed2(e1)
        for blk in self.block2:
            x = blk(x, h2, w2)
        e2 = self.norm2(x).transpose(1, 2).view(b, 128, h2, w2)

        x, (h3, w3) = self.patch_embed3(e2)
        for blk in self.block3:
            x = blk(x, h3, w3)
        e3 = self.norm3(x).transpose(1, 2).view(b, 320, h3, w3)

        x, (h4, w4) = self.patch_embed4(e3)
        for blk in self.block4:
            x = blk(x, h4, w4)
        e4 = self.norm4(x).transpose(1, 2).view(b, 512, h4, w4)
        return [e1, e2, e3, e4]


class MiTB2Encoder(nn.Module):
    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.backbone = MiTB2Backbone(in_channels=in_channels)

    def forward(self, x):
        return self.backbone(x)


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, kernel_size, padding=padding, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.bn(self.pw(self.dw(x))))


class DoubleDSCBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.c1 = DepthwiseSeparableConv(in_ch, out_ch)
        self.c2 = DepthwiseSeparableConv(out_ch, out_ch)

    def forward(self, x):
        return self.c2(self.c1(x))


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        bot = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, bot, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(bot, channels, 1, bias=False),
        )

    def forward(self, x):
        avg_pool = F.adaptive_avg_pool2d(x, 1)
        max_pool = F.adaptive_max_pool2d(x, 1)
        w = torch.sigmoid(self.mlp(avg_pool) + self.mlp(max_pool))
        return x * w


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg_p = x.mean(dim=1, keepdim=True)
        max_p, _ = x.max(dim=1, keepdim=True)
        w = torch.sigmoid(self.conv(torch.cat([avg_p, max_p], dim=1)))
        return x * w


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.ch = ChannelAttention(channels, reduction)
        self.sp = SpatialAttention()

    def forward(self, x):
        return self.sp(self.ch(x))


class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.block = DoubleDSCBlock(in_ch + skip_ch, out_ch)
        self.cbam = CBAM(out_ch)

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None:
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.cbam(self.block(x))


class Decoder(nn.Module):
    def __init__(self, enc_ch=(64, 128, 320, 512)):
        super().__init__()
        e1, e2, e3, e4 = enc_ch
        self.dec4 = DecoderBlock(e4, e3, 256)
        self.dec3 = DecoderBlock(256, e2, 128)
        self.dec2 = DecoderBlock(128, e1, 64)
        self.dec1 = DecoderBlock(64, 0, 32)
        self.final_up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)

    def forward(self, feats):
        e1, e2, e3, e4 = feats
        d4 = self.dec4(e4, skip=e3)
        d3 = self.dec3(d4, skip=e2)
        d2 = self.dec2(d3, skip=e1)
        d1 = self.dec1(d2, skip=None)
        return self.final_up(d1)


class RoadExtractionModelV3(nn.Module):
    """Hybrid MiT-B2 Transformer + Double-DSC/CBAM Decoder with detached occlusion gating."""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.encoder = MiTB2Encoder(in_channels=in_channels)
        self.decoder = Decoder()
        self.road_head = nn.Conv2d(32, 1, kernel_size=1)
        self.occlusion_head = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.Conv2d(16, 1, 1),
        )
        self.orientation_head = nn.Sequential(
            nn.Conv2d(32, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 37, 1),
        )

    def lock_bn_stats(self) -> None:
        """Lock BatchNorm2d running stats during small-batch fine-tuning."""
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

    def forward(self, x: torch.Tensor):
        if x.shape[1] > self.in_channels:
            x = x[:, : self.in_channels]
        enc_feats = self.encoder(x)
        dec_feats = self.decoder(enc_feats)
        occl_logits = self.occlusion_head(dec_feats)
        gate = torch.sigmoid(occl_logits.detach())
        gated = dec_feats * (1.0 + 0.5 * gate)
        road_logits = self.road_head(gated)
        orient_logits = self.orientation_head(dec_feats)
        return road_logits, occl_logits, orient_logits


def smart_load_checkpoint(
    model: nn.Module,
    pretrained_path: Optional[str],
    device: torch.device,
) -> Tuple[nn.Module, Optional[dict]]:
    """Smart 420/420 layer checkpoint loader with exact, suffix, and shape fallback matching."""
    if not pretrained_path or not os.path.exists(pretrained_path):
        print("No pretrained checkpoint found. Initializing fresh model.")
        return model.to(device), None

    print(f"Loading checkpoint from: {pretrained_path}")
    try:
        ckpt = torch.load(pretrained_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(pretrained_path, map_location="cpu")

    sd = ckpt.get("model_state_dict", ckpt.get("full_state_dict", ckpt.get("state_dict", ckpt)))
    model_sd = model.state_dict()
    new_sd = {}
    used_ckpt_keys = set()

    for k, m_val in model_sd.items():
        if k in sd:
            c_val = sd[k]
            if c_val.shape == m_val.shape:
                new_sd[k] = c_val
                used_ckpt_keys.add(k)
            elif (
                c_val.ndim == 4
                and m_val.ndim == 4
                and c_val.shape[0] == m_val.shape[0]
                and c_val.shape[2:] == m_val.shape[2:]
                and c_val.shape[1] == 5
                and m_val.shape[1] == 3
            ):
                new_sd[k] = c_val[:, :3, :, :].clone()
                used_ckpt_keys.add(k)

    exact_count = len(new_sd)
    missing_keys = [k for k in model_sd.keys() if k not in new_sd]
    unexpected_keys = [k for k in sd.keys() if k not in used_ckpt_keys]

    for m_key in list(missing_keys):
        m_shape = model_sd[m_key].shape
        m_tail = ".".join(m_key.split(".")[-2:])
        for u_key in list(unexpected_keys):
            u_tail = ".".join(u_key.split(".")[-2:])
            if sd[u_key].shape == m_shape and m_tail == u_tail:
                new_sd[m_key] = sd[u_key]
                used_ckpt_keys.add(u_key)
                missing_keys.remove(m_key)
                unexpected_keys.remove(u_key)
                break

    for m_key in list(missing_keys):
        m_val = model_sd[m_key]
        for u_key in list(unexpected_keys):
            u_val = sd[u_key]
            if u_val.shape == m_val.shape and u_val.dtype == m_val.dtype:
                new_sd[m_key] = u_val
                used_ckpt_keys.add(u_key)
                missing_keys.remove(m_key)
                unexpected_keys.remove(u_key)
                break

    model.load_state_dict(new_sd, strict=False)
    print(
        f"Smart Checkpoint Loaded: {len(new_sd)}/{len(model_sd)} layers matched "
        f"(Exact: {exact_count}, Remapped: {len(new_sd) - exact_count})"
    )
    return model.to(device), ckpt
