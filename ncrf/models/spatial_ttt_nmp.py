import torch
import torch.nn as nn
from einops import rearrange
from timm.models.layers import Mlp, DropPath


class LowRankTTTLearner(nn.Module):
    def __init__(self, num_heads, head_dim, rank=8, use_diag=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.rank = rank
        self.use_diag = use_diag

        self.A = nn.Parameter(torch.randn(num_heads, head_dim, rank) * 0.02)
        self.B = nn.Parameter(torch.randn(num_heads, head_dim, rank) * 0.02)
        if use_diag:
            self.diag = nn.Parameter(torch.ones(num_heads, head_dim))
        else:
            self.register_parameter("diag", None)
        self.bias = nn.Parameter(torch.zeros(1, 1, num_heads, head_dim))

    def forward(self, x):
        low = torch.einsum("bnhd,hdr->bnhr", x, self.A)
        low = torch.einsum("bnhr,hdr->bnhd", low, self.B)
        if self.diag is not None:
            low = low + x * self.diag[None, None, :, :]
        low = low + self.bias
        return low


class SpatialStateFusion(nn.Module):
    def __init__(self, dim, kernels=(1, 3, 5)):
        super().__init__()
        self.convs = nn.ModuleList(
            [
                nn.Conv2d(
                    dim,
                    dim,
                    kernel_size=3,
                    padding=d,
                    dilation=d,
                    groups=dim,
                    bias=True,
                )
                for d in kernels
            ]
        )
        self.alpha = nn.Parameter(torch.ones(len(kernels)))

    def forward(self, x):
        weights = torch.softmax(self.alpha, dim=0)
        out = 0.0
        for w, conv in zip(weights, self.convs):
            out = out + w * conv(x)
        return out


class HardTokenRouter(nn.Module):
    def __init__(self, hard_token_ratio=0.5):
        super().__init__()
        self.hard_token_ratio = hard_token_ratio

    def forward(self, loss_token):
        score = loss_token.mean(dim=-1)  # [BHW, N]
        if self.hard_token_ratio >= 1.0:
            return torch.ones_like(score, dtype=torch.bool).unsqueeze(-1).unsqueeze(-1)
        flat = score.flatten()
        k = max(1, int(flat.numel() * self.hard_token_ratio))
        threshold = torch.topk(flat, k, largest=True).values[-1]
        mask = score >= threshold
        return mask.unsqueeze(-1).unsqueeze(-1)


class StereoContextProjector(nn.Module):
    def __init__(self, context_dim, out_dim, cost_group):
        super().__init__()
        self.left_proj = nn.Linear(context_dim, out_dim)
        self.right_proj = nn.Linear(context_dim, out_dim)
        self.corr_proj = nn.Linear(cost_group, out_dim)

    def forward(self, left_feat, right_feat, corr):
        left_embed = self.left_proj(left_feat)
        right_embed = self.right_proj(right_feat)
        corr_embed = self.corr_proj(corr)
        return left_embed, right_embed, corr_embed


class SpatialTTTNMP(nn.Module):
    def __init__(
        self,
        dim,
        qkv_dim,
        num_heads=4,
        rank=8,
        mini_batch_size=16,
        max_chunks=32,
        base_lr=1.0,
        hard_token_ratio=0.5,
        use_spatial_fusion=True,
        fusion_kernels=(1, 3, 5),
        dropout=0.0,
        mlp_ratio=4.0,
        normalize_before=True,
        target_mode="epipolar",
        stop_grad_target=True,
        use_confidence_weight=True,
        use_diag=True,
        drop_path=0.0,
        cost_group=32,
        context_dim=64,
        use_residual=True,
    ):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divisible by num_heads {num_heads}"
        self.dim = dim
        self.qkv_dim = qkv_dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.rank = rank
        self.mini_batch_size = mini_batch_size
        self.max_chunks = max_chunks
        self.base_lr = base_lr
        self.hard_token_ratio = hard_token_ratio
        self.use_spatial_fusion = use_spatial_fusion
        self.normalize_before = normalize_before
        self.target_mode = target_mode
        self.stop_grad_target = stop_grad_target
        self.use_confidence_weight = use_confidence_weight
        self.use_diag = use_diag
        self.use_residual = use_residual

        self.H = None
        self.W = None

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

        self.q_proj = nn.Linear(qkv_dim, dim)
        self.k_proj = nn.Linear(qkv_dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.lr_gate = nn.Linear(qkv_dim, num_heads)

        self.context_proj = StereoContextProjector(
            context_dim=context_dim,
            out_dim=dim,
            cost_group=cost_group,
        )
        self.corr_conf = nn.Sequential(
            nn.Linear(cost_group, dim),
            nn.GELU(),
            nn.Linear(dim, 1),
        )

        self.learner = LowRankTTTLearner(
            num_heads=num_heads,
            head_dim=self.head_dim,
            rank=rank,
            use_diag=use_diag,
        )

        if use_spatial_fusion:
            self.spatial_fusion = SpatialStateFusion(dim, kernels=fusion_kernels)
        else:
            self.spatial_fusion = None

        self.router = HardTokenRouter(hard_token_ratio)
        self.o_proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=int(dim * mlp_ratio),
            act_layer=nn.GELU,
            drop=dropout,
        )

    def _forward_impl(self, label_rep, abs_encoding, stereo_context=None):
        assert self.H is not None and self.W is not None
        BHW, N, C = label_rep.shape
        H, W = self.H, self.W
        B = BHW // (H * W)

        shortcut = label_rep
        x = self.norm1(label_rep) if self.normalize_before else label_rep
        qk_input = torch.cat([x, abs_encoding], dim=-1)

        q = self.q_proj(qk_input)
        k = self.k_proj(qk_input)
        v = self.v_proj(x)

        q = rearrange(q, "b n (h d) -> b n h d", h=self.num_heads)
        k = rearrange(k, "b n (h d) -> b n h d", h=self.num_heads)
        v = rearrange(v, "b n (h d) -> b n h d", h=self.num_heads)

        # Blend q/k so both projections are used during training.
        qk_state = 0.5 * (q + k)
        # Keep value projection in the graph for all target modes to avoid DDP unused-parameter errors.
        qk_state = qk_state + v * 0.0
        mb = max(1, int(self.mini_batch_size))
        # Prevent pathological slowdowns from too many tiny chunks.
        # Set max_chunks <= 0 to disable this guard and strictly follow mini_batch_size.
        max_chunks = int(self.max_chunks)
        if max_chunks > 0 and BHW > mb and ((BHW + mb - 1) // mb) > max_chunks:
            mb = (BHW + max_chunks - 1) // max_chunks
        if mb < BHW:
            pred_chunks = []
            eta_chunks = []
            for start in range(0, BHW, mb):
                end = min(BHW, start + mb)
                qk_chunk_state = qk_state[start:end]
                qk_chunk = qk_input[start:end]
                pred_chunks.append(self.learner(qk_chunk_state))
                eta_chunks.append(torch.sigmoid(self.lr_gate(qk_chunk)).view(end - start, N, self.num_heads, 1))
            pred = torch.cat(pred_chunks, dim=0)
            eta = torch.cat(eta_chunks, dim=0)
        else:
            pred = self.learner(qk_state)
            eta = torch.sigmoid(self.lr_gate(qk_input)).view(BHW, N, self.num_heads, 1)
        corr = None
        context_residual = 0.0
        if self.target_mode == "epipolar" and stereo_context is not None:
            left_feat = stereo_context["left_feat"]
            right_feat = stereo_context["right_feat"]
            corr = stereo_context.get("corr", None)
            if corr is None:
                corr_dim = self.context_proj.corr_proj.in_features
                corr = torch.zeros(BHW, N, corr_dim, device=x.device, dtype=x.dtype)
            left_embed, right_embed, corr_embed = self.context_proj(left_feat, right_feat, corr)
            target_full = right_embed - left_embed + corr_embed
            # Keep context projector parameters connected under all target modes.
            context_residual = (left_embed + right_embed + corr_embed) * 0.0
        else:
            target_full = rearrange(v - k, "b n h d -> b n (h d)")
            if stereo_context is not None:
                left_feat = stereo_context["left_feat"]
                right_feat = stereo_context["right_feat"]
                corr = stereo_context.get("corr", None)
                if corr is None:
                    corr_dim = self.context_proj.corr_proj.in_features
                    corr = torch.zeros(BHW, N, corr_dim, device=x.device, dtype=x.dtype)
                left_embed, right_embed, corr_embed = self.context_proj(left_feat, right_feat, corr)
                context_residual = (left_embed + right_embed + corr_embed) * 0.0

        if self.stop_grad_target:
            target_full = target_full.detach()
        target_full = target_full + context_residual
        target = rearrange(target_full, "b n (h d) -> b n h d", h=self.num_heads)

        err = pred - target
        loss_token = err.pow(2).mean(dim=-1)
        eta = eta * self.base_lr / float(self.head_dim)
        adapt = pred - eta * err

        if self.use_confidence_weight and corr is not None:
            # corr_conf ends with Linear(..., 1) -> [BHW, N, 1]; squeeze so
            # unsqueeze(-1)x2 yields [BHW, N, 1, 1] and broadcasts with adapt [BHW, N, H, D].
            conf = torch.sigmoid(self.corr_conf(corr)).squeeze(-1)
            adapt = adapt * conf.unsqueeze(-1).unsqueeze(-1)
            loss_token = loss_token * conf.unsqueeze(-1)

        hard_mask = self.router(loss_token)
        adapt = adapt * hard_mask.float()
        adapt = rearrange(adapt, "b n h d -> b n (h d)")

        if self.spatial_fusion is not None:
            adapt = rearrange(adapt, "(b h w) n c -> (b n) c h w", b=B, h=H, w=W)
            adapt = self.spatial_fusion(adapt)
            adapt = rearrange(adapt, "(b n) c h w -> (b h w) n c", b=B, n=N)

        msg = self.o_proj(adapt)
        if self.use_residual:
            out = shortcut + self.drop_path(self.proj_drop(msg))
        else:
            out = self.drop_path(self.proj_drop(msg))

        if self.normalize_before:
            out = out + self.drop_path(self.mlp(self.norm2(out)))
        else:
            out = self.norm1(out)
            out = out + self.drop_path(self.mlp(out))
            out = self.norm2(out)
        return out

    def forward(self, label_rep, abs_encoding, attn_mask=None, stereo_context=None):
        return self._forward_impl(label_rep, abs_encoding, stereo_context=stereo_context)
