"""Spatial-TTT v2: residual gate on message, per-pixel hard router, stereo-aware target, robust loss."""

import torch
import torch.nn as nn
from einops import rearrange

from ncrf.models.spatial_ttt_nmp import SpatialTTTNMP


class HardTokenRouterPerPixel(nn.Module):
    """Top-k along candidate dimension N independently for each spatial token (each row of [BHW, N])."""

    def __init__(self, hard_token_ratio=0.5):
        super().__init__()
        self.hard_token_ratio = hard_token_ratio

    def forward(self, loss_token):
        # loss_token: [BHW, N]
        score = loss_token
        BHW, N = score.shape
        if self.hard_token_ratio >= 1.0:
            return torch.ones(BHW, N, device=score.device, dtype=torch.bool).unsqueeze(-1).unsqueeze(-1)

        k = min(N, max(1, int(round(N * self.hard_token_ratio))))
        topk_vals, _ = torch.topk(score, k, dim=1, largest=True)
        threshold = topk_vals[:, -1:]  # [BHW, 1]
        mask = score >= threshold  # [BHW, N]
        return mask.unsqueeze(-1).unsqueeze(-1)


class SpatialTTTNMPv2(SpatialTTTNMP):
    """Epipolar target: ``right_feat`` is already disparity-warped per candidate (see NMP Inference).

    - ``split_ln``: T = LN(E_R - E_L) + λ LN(E_C) (recommended stereo-aware target).
    - ``sum_ln``: T = LN(E_R - E_L + E_C) (previous v2 behavior).

    Loss / update: ``l2`` uses err and MSE token score; ``smooth_l1`` uses Huber-style token score and
    derivative-shaped update direction (one quasi-gradient step on Smooth L1).
    """

    def __init__(
        self,
        *args,
        epipolar_target_style="split_ln",
        corr_lambda=0.5,
        ttt_loss_type="smooth_l1",
        smooth_l1_beta=1.0,
        router_loss_weight_conf=True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.epipolar_target_style = epipolar_target_style
        self.corr_lambda = float(corr_lambda)
        self.ttt_loss_type = ttt_loss_type
        self.smooth_l1_beta = float(smooth_l1_beta)
        self.router_loss_weight_conf = bool(router_loss_weight_conf)

        self.msg_gamma = nn.Parameter(torch.zeros(1))
        self.target_norm = nn.LayerNorm(self.dim)
        if epipolar_target_style == "split_ln":
            self.ln_diff = nn.LayerNorm(self.dim)
            self.ln_corr = nn.LayerNorm(self.dim)
        else:
            self.ln_diff = None
            self.ln_corr = None

        self.router = HardTokenRouterPerPixel(self.hard_token_ratio)

    def _ensure_corr_3d(self, corr, BHW, N, device, dtype):
        """Align stereo ``corr`` to ``[BHW, N, G]`` for context_proj / corr_conf (handles flat cost rows)."""
        G = self.context_proj.corr_proj.in_features
        if corr is None:
            return torch.zeros(BHW, N, G, device=device, dtype=dtype)
        if corr.dim() == 3:
            br, bn, bg = corr.shape
            if bg != G:
                raise ValueError(f"corr last dim {bg} != cost_group {G}")
            if br == BHW and bn == N:
                return corr
            if br * bn == BHW * N:
                return corr.reshape(BHW, N, G)
            if br == BHW:
                if bn > N:
                    return corr[:, :N, :].contiguous()
                if bn < N:
                    pad = torch.zeros(BHW, N - bn, G, device=device, dtype=dtype)
                    return torch.cat([corr, pad], dim=1)
            raise ValueError(
                f"corr 3D shape {tuple(corr.shape)} incompatible with label_rep ({BHW},{N},.)"
            )
        if corr.dim() == 2:
            nrow, ncol = corr.shape
            if ncol != G:
                raise ValueError(f"corr 2D last dim {ncol} != cost_group {G}")
            if nrow == BHW * N:
                return corr.view(BHW, N, G)
            if nrow % BHW == 0:
                bn = nrow // BHW
                c3 = corr.view(BHW, bn, G)
                if bn == N:
                    return c3
                if bn > N:
                    return c3[:, :N, :].contiguous()
                pad = torch.zeros(BHW, N - bn, G, device=device, dtype=dtype)
                return torch.cat([c3, pad], dim=1)
        raise ValueError(f"corr must be 2D or 3D, got shape {tuple(corr.shape)}")

    def _update_dir_and_loss_token(self, err):
        """err: [BHW,N,H,D]. loss_token: [BHW,N] (mean over heads & D); update_dir same shape as err."""
        if self.ttt_loss_type == "l2":
            loss_token = err.pow(2).mean(dim=(2, 3))
        else:
            beta = self.smooth_l1_beta
            abs_e = err.abs()
            sl1_elem = torch.where(abs_e < beta, 0.5 * (err**2) / beta, abs_e - 0.5 * beta)
            loss_token = sl1_elem.mean(dim=(2, 3))
        update_dir = err
        if self.ttt_loss_type != "l2":
            abs_e = err.abs()
            beta = self.smooth_l1_beta
            update_dir = torch.where(abs_e < beta, err / beta, torch.sign(err))
        return loss_token, update_dir

    def _confidence_from_corr(self, corr, BHW, N):
        """Return ``conf`` of shape ``[BHW, N]``. Always re-align ``corr`` (same rules as ``_ensure_corr_3d``)
        so ``corr_conf`` never sees a wrong ``[BHW, huge, G]`` layout (would yield conf ``[BHW, huge]``)."""
        corr = self._ensure_corr_3d(corr, BHW, N, corr.device, corr.dtype)
        logits = self.corr_conf(corr)
        return torch.sigmoid(logits[..., 0])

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

        qk_state = 0.5 * (q + k)
        qk_state = qk_state + v * 0.0
        mb = max(1, int(self.mini_batch_size))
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
        conf = None
        context_residual = 0.0
        if self.target_mode == "epipolar" and stereo_context is not None:
            left_feat = stereo_context["left_feat"]
            right_feat = stereo_context["right_feat"]
            corr = stereo_context.get("corr", None)
            corr = self._ensure_corr_3d(corr, BHW, N, x.device, x.dtype)
            left_embed, right_embed, corr_embed = self.context_proj(
                left_feat, right_feat, corr
            )
            if self.epipolar_target_style == "split_ln" and self.ln_diff is not None:
                diff = right_embed - left_embed
                target_full = self.ln_diff(diff) + self.corr_lambda * self.ln_corr(corr_embed)
            else:
                target_full = right_embed - left_embed + corr_embed
                target_full = self.target_norm(target_full)
            context_residual = (left_embed + right_embed + corr_embed) * 0.0
        else:
            target_full = rearrange(v - k, "b n h d -> b n (h d)")
            target_full = self.target_norm(target_full)
            if stereo_context is not None:
                left_feat = stereo_context["left_feat"]
                right_feat = stereo_context["right_feat"]
                corr = stereo_context.get("corr", None)
                corr = self._ensure_corr_3d(corr, BHW, N, x.device, x.dtype)
                left_embed, right_embed, corr_embed = self.context_proj(
                    left_feat, right_feat, corr
                )
                context_residual = (left_embed + right_embed + corr_embed) * 0.0

        if self.stop_grad_target:
            target_full = target_full.detach()
        target_full = target_full + context_residual
        target = rearrange(target_full, "b n (h d) -> b n h d", h=self.num_heads)

        err = pred - target
        loss_token, update_dir = self._update_dir_and_loss_token(err)
        eta = eta * self.base_lr / float(self.head_dim)

        if corr is not None and (self.use_confidence_weight or self.router_loss_weight_conf):
            conf = self._confidence_from_corr(corr, BHW, N)

        if self.use_confidence_weight and conf is not None:
            # conf [BHW,N] -> [BHW,N,1,1] so it broadcasts with eta [BHW,N,H,1] (not [BHW,N,1], which mis-aligns N vs H).
            eta = eta * (0.1 + 0.9 * conf.unsqueeze(-1).unsqueeze(-1))

        if self.router_loss_weight_conf and conf is not None:
            w = (0.1 + 0.9 * conf).detach()
            loss_token = loss_token * w

        adapt = pred - eta * update_dir

        hard_mask = self.router(loss_token)
        adapt = adapt * hard_mask.float()
        adapt = rearrange(adapt, "b n h d -> b n (h d)")

        if self.spatial_fusion is not None:
            adapt = rearrange(adapt, "(b h w) n c -> (b n) c h w", b=B, h=H, w=W)
            adapt = self.spatial_fusion(adapt)
            adapt = rearrange(adapt, "(b n) c h w -> (b h w) n c", b=B, n=N)

        msg = self.o_proj(adapt)
        if self.use_residual:
            out = shortcut + self.drop_path(self.proj_drop(self.msg_gamma * msg))
        else:
            out = self.drop_path(self.proj_drop(self.msg_gamma * msg))

        if self.normalize_before:
            out = out + self.drop_path(self.mlp(self.norm2(out)))
        else:
            out = self.norm1(out)
            out = out + self.drop_path(self.mlp(out))
            out = self.norm2(out)
        return out

    def forward(self, label_rep, abs_encoding, attn_mask=None, stereo_context=None):
        return self._forward_impl(label_rep, abs_encoding, stereo_context=stereo_context)
