import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def _to_3d(inputs: torch.Tensor, dim: int = 1) -> torch.Tensor:
    if dim == 1:
        return rearrange(inputs, "b c h w -> (b h) w c")
    return rearrange(inputs, "b c h w -> b (h w) c")


def _to_4d(inputs: torch.Tensor, b: int, h: int, w: int = None, dim: int = 1) -> torch.Tensor:
    if dim == 1:
        return rearrange(inputs, "(b h) w c -> b c h w", b=b, h=h)
    return rearrange(inputs, "b (h w) c -> b c h w", h=h, w=w)


class PositionalEmbeddingCosine2D(nn.Module):
    def __init__(self, num_pos_feats: int = 128, temperature: int = 10000, normalize: bool = False, scale: float = None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and not normalize:
            raise ValueError("Normalize should be True if scale is passed.")
        self.scale = (2 * math.pi) if scale is None else scale

    def forward(self, feats: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if mask is None:
            mask = torch.zeros((feats.size(0), feats.size(2), feats.size(3)), device=feats.device, dtype=torch.bool)
        not_mask = ~mask

        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=feats.device)
        dim_t = self.temperature ** (2 * torch.div(dim_t, 2, rounding_mode="floor") / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        return torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)


class FeedForwardLayer(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, expansion: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(in_channels)
        self.in_conv = nn.Conv2d(in_channels, expansion * in_channels, kernel_size=1)
        self.act = nn.SiLU()
        self.out_conv = nn.Conv2d(expansion * in_channels, out_channels, kernel_size=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        b, _, h, _ = inputs.shape
        inputs = _to_4d(self.norm(_to_3d(inputs)), b, h)
        return self.out_conv(self.act(self.in_conv(inputs)))


class AttentionLayer(nn.Module):
    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_heads: int = 8,
        dropout: float = 0.0,
        eps: float = 1e-6,
    ):
        super().__init__()
        assert (hidden_channels % num_heads) == 0, "hidden_dim and num_heads are not divisible."
        self.eps = eps
        self.num_heads = num_heads
        self.scale = (hidden_channels // num_heads) ** -0.5

        self.norm = nn.LayerNorm(in_channels, eps=eps)
        self.norm_context = nn.LayerNorm(in_channels, eps=eps)
        self.to_q = nn.Conv2d(in_channels, hidden_channels, kernel_size=1, bias=True)
        self.to_kv = nn.Conv2d(in_channels, hidden_channels * 2, kernel_size=1, bias=True)
        self.to_out = nn.Conv2d(hidden_channels, out_channels, kernel_size=1)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, feats1: torch.Tensor, feats2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, _, h, _ = feats1.shape
        feats1 = _to_4d(self.norm(_to_3d(feats1)), b, h)
        feats2 = _to_4d(self.norm_context(_to_3d(feats2)), b, h)

        query = _to_3d(self.to_q(feats1))
        key, value = _to_3d(self.to_kv(feats2)).chunk(2, dim=-1)
        query, key, value = map(
            lambda t: rearrange(t, "bh w (n c) -> (bh n) w c", n=self.num_heads),
            (query, key, value),
        )

        similarity = torch.einsum("bid, bjd -> bij", query, key) * self.scale
        raw_attn = F.softmax(similarity, dim=-1) + self.eps
        raw_attn = raw_attn / torch.sum(raw_attn, dim=-1, keepdim=True)
        attn = self.dropout(raw_attn)

        out = torch.einsum("bij, bjd -> bid", attn, value)
        out = rearrange(out, "(bh n) w c -> bh w (n c)", n=self.num_heads)
        out = _to_3d(self.to_out(_to_4d(out, b, h)))
        out = _to_4d(out, b, h)
        return out, similarity


class TransformerBlock(nn.Module):
    def __init__(self, channels: int, num_heads: int):
        super().__init__()
        self.cross_attn = AttentionLayer(
            in_channels=channels,
            hidden_channels=channels,
            out_channels=channels,
            num_heads=num_heads,
            dropout=0.0,
        )
        self.feedforward = FeedForwardLayer(in_channels=channels, out_channels=channels)

    def forward(self, feats1: torch.Tensor, feats2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        cat_feats1 = torch.cat([feats1, feats2], dim=0)
        cat_feats2 = torch.cat([feats2, feats1], dim=0)
        update_cat_feats1, _ = self.cross_attn(cat_feats1.clone(), cat_feats2)
        cat_feats1 = cat_feats1 + update_cat_feats1
        cat_feats1 = cat_feats1 + self.feedforward(cat_feats1.clone())
        return cat_feats1.chunk(2, dim=0)


class TransformerFeatureRefiner(nn.Module):
    def __init__(self, channels: int, num_heads: int, depth: int):
        super().__init__()
        self.depth = depth
        self.layers = nn.ModuleList([TransformerBlock(channels, num_heads) for _ in range(depth)])

    def forward(self, feats1: torch.Tensor, feats2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        for layer in self.layers:
            feats1, feats2 = layer(feats1.float(), feats2.float())
        return feats1, feats2


class AdaptiveGlobalRefiner(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.pre_channel_agg = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, stride=1),
            nn.InstanceNorm2d(channels),
            nn.ReLU(),
        )

        self.sam_conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)
        self.cam_avgpool = nn.AdaptiveAvgPool2d(1)
        self.cam_maxpool = nn.AdaptiveMaxPool2d(1)
        self.cam_conv = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // 4, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

        self.small_reception_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, stride=1, bias=False),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.large_reception_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=5, padding=2, stride=1, bias=False),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.final_fusion = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, stride=1, bias=False),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1, padding=0, stride=1),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        residual_feats = feats
        feats = self.pre_channel_agg(feats)

        cam_out = self.cam_conv(self.cam_avgpool(feats)) + self.cam_conv(self.cam_maxpool(feats))
        feats = self.sigmoid(cam_out) * feats

        sam_avg = torch.mean(feats, dim=1, keepdim=True)
        sam_max, _ = torch.max(feats, dim=1, keepdim=True)
        attn_mask = self.sigmoid(self.sam_conv(torch.cat([sam_avg, sam_max], dim=1)))

        small_feats = self.small_reception_conv(feats)
        large_feats = self.large_reception_conv(feats)
        refined_feats = small_feats * attn_mask + large_feats * (1 - attn_mask)
        return self.final_fusion(residual_feats + refined_feats)
