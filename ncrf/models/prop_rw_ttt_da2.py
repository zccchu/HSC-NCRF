"""DA^2 RW-TTT for PROP.

Dual-Axis Absorbing Random-Walk Test-Time Transformer.

Compared with the original candidate-only RW-TTT, this version adds:
1) normalized candidate-axis graph with optional self-loop, band mask, and top-k sparsification;
2) learnable soft absorbing gate instead of fixed confidence restart;
3) optional spatial-axis random walk over local image neighborhoods;
4) uncertainty/reliability-aware low-rank TTT state adaptation;
5) three-way gated fusion over h0, h_rw, and h_ttt.

The default forward signature remains backward-compatible:
    out = block(h0, disp, seeds_cost, conf, cost_feat)

If spatial propagation is desired, pass spatial_shape=(B, H, W):
    out = block(h0, disp, seeds_cost, conf, cost_feat, spatial_shape=(B, H, W))
where h0 is flattened as [B*H*W, N, C].
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from ncrf.models.spatial_ttt_nmp import LowRankTTTLearner


# -----------------------------------------------------------------------------
# Utility
# -----------------------------------------------------------------------------


def _cfg_get(obj, name, default):
    """Safe getattr for config objects."""
    return getattr(obj, name, default)


# -----------------------------------------------------------------------------
# Candidate-axis graph
# -----------------------------------------------------------------------------


class CandidateGraphBuilder(nn.Module):
    """Build a row-stochastic transition matrix over N disparity candidates.

    The graph score is
        S_ij = cos(h_i, h_j) - lambda_d * norm(|d_i-d_j|)
                         - lambda_c * norm(|c_i-c_j|),
    followed by optional band masking, optional top-k sparsification, and softmax.

    Args:
        temp: softmax temperature.
        lambda_disp: disparity-distance penalty weight.
        lambda_cost: scalar-cost-distance penalty weight.
        use_learnable_lambda: whether lambda_disp/lambda_cost are learned by softplus.
        normalize_disp: normalize disparity distance by per-pixel disparity range.
        normalize_cost: normalize cost distance by per-pixel cost range.
        allow_self_loop: if True, diagonal entries are not hard-masked.
        self_loop_bias: constant bias added to diagonal entries when self-loop is enabled.
        band_radius: if not None, only allow edges with |d_i-d_j| <= band_radius.
        topk: if not None, keep only top-k outgoing transitions for each candidate.
    """

    def __init__(
        self,
        temp=0.1,
        lambda_disp=0.1,
        lambda_cost=0.0,
        use_learnable_lambda=False,
        normalize_disp=True,
        normalize_cost=True,
        allow_self_loop=True,
        self_loop_bias=0.0,
        band_radius=None,
        topk=None,
    ):
        super().__init__()
        self.temp = temp
        self.lambda_disp = lambda_disp
        self.lambda_cost = lambda_cost
        self.normalize_disp = normalize_disp
        self.normalize_cost = normalize_cost
        self.allow_self_loop = allow_self_loop
        self.self_loop_bias = self_loop_bias
        self.band_radius = band_radius
        self.topk = topk

        if use_learnable_lambda:
            self.log_lambda_disp = nn.Parameter(torch.tensor(float(lambda_disp)))
            self.log_lambda_cost = nn.Parameter(torch.tensor(float(lambda_cost)))
        else:
            self.register_parameter("log_lambda_disp", None)
            self.register_parameter("log_lambda_cost", None)

    def _lam_disp(self):
        if self.log_lambda_disp is None:
            return self.lambda_disp
        return F.softplus(self.log_lambda_disp)

    def _lam_cost(self):
        if self.log_lambda_cost is None:
            return self.lambda_cost
        return F.softplus(self.log_lambda_cost)

    @staticmethod
    def _normalize_pairwise_dist(dist, value):
        # dist:  [M, N, N]
        # value: [M, N]
        v_range = value.max(dim=-1, keepdim=True).values - value.min(dim=-1, keepdim=True).values
        return dist / (v_range.unsqueeze(-1) + 1e-6)

    @staticmethod
    def _apply_topk(score, k):
        if k is None or k <= 0 or k >= score.shape[-1]:
            return score
        topk_val, topk_idx = torch.topk(score, k=k, dim=-1)
        sparse = torch.full_like(score, float("-inf"))
        sparse.scatter_(dim=-1, index=topk_idx, src=topk_val)
        return sparse

    def forward(self, emb, disp, cost_scalar):
        """
        Args:
            emb:         [M, N, C], M=B*H*W.
            disp:        [M, N].
            cost_scalar: [M, N].
        Returns:
            P_d:         [M, N, N]. Row-stochastic candidate transition matrix.
        """
        m, n, _ = emb.shape

        emb_norm = F.normalize(emb, dim=-1)
        emb_sim = torch.bmm(emb_norm, emb_norm.transpose(1, 2))

        disp_dist_raw = (disp.unsqueeze(2) - disp.unsqueeze(1)).abs()
        cost_dist_raw = (cost_scalar.unsqueeze(2) - cost_scalar.unsqueeze(1)).abs()

        disp_dist = (
            self._normalize_pairwise_dist(disp_dist_raw, disp)
            if self.normalize_disp
            else disp_dist_raw
        )
        cost_dist = (
            self._normalize_pairwise_dist(cost_dist_raw, cost_scalar)
            if self.normalize_cost
            else cost_dist_raw
        )

        score = emb_sim - self._lam_disp() * disp_dist - self._lam_cost() * cost_dist

        eye = torch.eye(n, device=score.device, dtype=torch.bool).unsqueeze(0)
        if self.allow_self_loop:
            score = score.masked_fill(eye, self.self_loop_bias)
        else:
            score = score.masked_fill(eye, float("-inf"))

        if self.band_radius is not None and self.band_radius > 0:
            band_mask = disp_dist_raw <= float(self.band_radius)
            # Always keep self-loop if enabled.
            if self.allow_self_loop:
                band_mask = band_mask | eye
            score = score.masked_fill(~band_mask, float("-inf"))

        score = self._apply_topk(score, self.topk)
        P = F.softmax(score / max(float(self.temp), 1e-6), dim=-1)
        P = torch.nan_to_num(P, nan=0.0, posinf=0.0, neginf=0.0)
        return P


# -----------------------------------------------------------------------------
# Reliability and soft absorbing gate
# -----------------------------------------------------------------------------


class ReliabilityEstimator(nn.Module):
    """Estimate candidate reliability from feature, confidence, disparity, and cost."""

    def __init__(self, dim, hidden_ratio=0.25):
        super().__init__()
        hidden = max(8, int(dim * hidden_ratio))
        self.net = nn.Sequential(
            nn.Linear(dim + 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, h, conf, disp, cost):
        """
        Args:
            h:    [M, N, C]
            conf: [M, N]
            disp: [M, N]
            cost: [M, N]
        Returns:
            reliability: [M, N]
        """
        disp_n = disp / (disp.max(dim=-1, keepdim=True).values + 1e-6)
        cost_n = cost / (cost.abs().max(dim=-1, keepdim=True).values + 1e-6)
        x = torch.cat([h, conf.unsqueeze(-1), disp_n.unsqueeze(-1), cost_n.unsqueeze(-1)], dim=-1)
        return self.net(x).squeeze(-1)


class SoftAbsorptionGate(nn.Module):
    """Learnable absorbing probability for each candidate state."""

    def __init__(self, dim, hidden_ratio=0.25):
        super().__init__()
        hidden = max(8, int(dim * hidden_ratio))
        self.net = nn.Sequential(
            nn.Linear(dim + 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, state, conf, disp, cost):
        disp_n = disp / (disp.max(dim=-1, keepdim=True).values + 1e-6)
        cost_n = cost / (cost.abs().max(dim=-1, keepdim=True).values + 1e-6)
        x = torch.cat([state, conf.unsqueeze(-1), disp_n.unsqueeze(-1), cost_n.unsqueeze(-1)], dim=-1)
        return self.net(x)  # [M, N, 1]


# -----------------------------------------------------------------------------
# Optional spatial-axis propagation
# -----------------------------------------------------------------------------


class LocalSpatialPropagation(nn.Module):
    """Local spatial-axis propagation over flattened [B*H*W, N, C] states.

    This module does not construct a huge HW x HW matrix. Instead, it performs a
    lightweight depthwise-like local aggregation over image positions and then
    mixes the aggregated message with a learnable gate.

    Modes:
        full: 3x3 local neighborhood aggregation.
        cross: center + up/down/left/right aggregation, matching aerial/epipolar
               geometry better than isotropic full-window smoothing.
    """

    def __init__(self, dim, kernel_size=3, mode="cross", use_gate=True):
        super().__init__()
        assert kernel_size % 2 == 1, "kernel_size must be odd."
        assert mode in {"full", "cross", "none"}
        self.kernel_size = kernel_size
        self.mode = mode
        self.use_gate = use_gate
        if use_gate:
            self.gate = nn.Sequential(
                nn.Linear(dim * 2 + 1, dim),
                nn.Sigmoid(),
            )

    def _aggregate_cross(self, x):
        # x: [B*N, C, H, W]
        center = x
        up = F.pad(x[:, :, :-1, :], (0, 0, 1, 0))
        down = F.pad(x[:, :, 1:, :], (0, 0, 0, 1))
        left = F.pad(x[:, :, :, :-1], (1, 0, 0, 0))
        right = F.pad(x[:, :, :, 1:], (0, 1, 0, 0))
        return (center + up + down + left + right) / 5.0

    def _aggregate_full(self, x):
        return F.avg_pool2d(x, kernel_size=self.kernel_size, stride=1, padding=self.kernel_size // 2)

    def forward(self, state, conf, spatial_shape=None):
        """
        Args:
            state: [BHW, N, C]
            conf:  [BHW, N]
            spatial_shape: tuple (B, H, W). If None, return zeros.
        Returns:
            spatial_msg: [BHW, N, C]
        """
        if spatial_shape is None or self.mode == "none":
            return torch.zeros_like(state)

        b, h, w = spatial_shape
        bhw, n, c = state.shape
        assert bhw == b * h * w, f"spatial_shape {(b, h, w)} mismatches state length {bhw}."

        x = state.view(b, h, w, n, c).permute(0, 3, 4, 1, 2).reshape(b * n, c, h, w)
        if self.mode == "cross":
            msg = self._aggregate_cross(x)
        else:
            msg = self._aggregate_full(x)
        msg = msg.reshape(b, n, c, h, w).permute(0, 3, 4, 1, 2).reshape(bhw, n, c)

        if not self.use_gate:
            return msg

        gate_in = torch.cat([state, msg, conf.unsqueeze(-1)], dim=-1)
        gamma = self.gate(gate_in)
        return gamma * msg


# -----------------------------------------------------------------------------
# Dual-axis absorbing random walk
# -----------------------------------------------------------------------------


class DualAxisAbsorbingRandomWalk(nn.Module):
    """Soft absorbing random walk over candidate and optional spatial axes."""

    def __init__(
        self,
        dim,
        steps=5,
        layer_norm=True,
        spatial_mode="cross",
        spatial_kernel_size=3,
        use_spatial=True,
        init_candidate_weight=0.7,
    ):
        super().__init__()
        self.steps = steps
        self.layer_norm = layer_norm
        self.use_spatial = use_spatial
        self.absorb_gate = SoftAbsorptionGate(dim)
        self.spatial = LocalSpatialPropagation(
            dim=dim,
            kernel_size=spatial_kernel_size,
            mode=spatial_mode if use_spatial else "none",
            use_gate=True,
        )

        init_candidate_weight = float(init_candidate_weight)
        init_candidate_weight = min(max(init_candidate_weight, 1e-4), 1.0 - 1e-4)
        logit = torch.log(torch.tensor(init_candidate_weight / (1.0 - init_candidate_weight)))
        self.candidate_axis_logit = nn.Parameter(logit.clone().detach())

    def forward(self, h0, P_d, conf, disp, cost, spatial_shape=None):
        """
        Args:
            h0:            [BHW, N, C]
            P_d:           [BHW, N, N]
            conf:          [BHW, N]
            disp:          [BHW, N]
            cost:          [BHW, N]
            spatial_shape: optional (B, H, W)
        Returns:
            h_rw:          [BHW, N, C]
        """
        anchor = h0
        state = h0

        cand_w = torch.sigmoid(self.candidate_axis_logit)
        spatial_w = 1.0 - cand_w

        for _ in range(self.steps):
            msg_d = torch.bmm(P_d, state)
            msg_s = self.spatial(state, conf, spatial_shape) if self.use_spatial else torch.zeros_like(state)
            msg = cand_w * msg_d + spatial_w * msg_s

            absorb = self.absorb_gate(state, conf, disp, cost)
            state = absorb * anchor + (1.0 - absorb) * msg

            if self.layer_norm:
                state = F.layer_norm(state, state.shape[-1:])

        return state


# -----------------------------------------------------------------------------
# Uncertainty-aware low-rank TTT
# -----------------------------------------------------------------------------


class PropCostTTT(nn.Module):
    """Low-rank TTT-style feature-state adaptation with reliability weighting.

    This block updates the candidate state z rather than global model parameters.
    It is therefore better interpreted as test-time feature-state optimization.
    """

    def __init__(
        self,
        dim,
        num_heads=4,
        rank=8,
        steps=2,
        base_lr=1.0,
        stop_grad_target=True,
        use_reliability_weight=True,
        use_diag=True,
        residual_update=True,
    ):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} must be divisible by num_heads {num_heads}"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.steps = steps
        self.base_lr = base_lr
        self.stop_grad_target = stop_grad_target
        self.use_reliability_weight = use_reliability_weight
        self.residual_update = residual_update

        self.norm = nn.LayerNorm(dim)
        self.lr_gate = nn.Linear(dim, num_heads)
        self.learner = LowRankTTTLearner(
            num_heads=num_heads,
            head_dim=self.head_dim,
            rank=rank,
            use_diag=use_diag,
        )

    def forward(self, state, cost_feat, reliability):
        """
        Args:
            state:       [BHW, N, C]
            cost_feat:   [BHW, N, C]
            reliability: [BHW, N]
        Returns:
            z:           [BHW, N, C]
        """
        z = state
        target = cost_feat.detach() if self.stop_grad_target else cost_feat
        target_heads = rearrange(target, "b n (h d) -> b n h d", h=self.num_heads)

        rel = reliability.clamp(0.0, 1.0).unsqueeze(-1).unsqueeze(-1)

        for _ in range(self.steps):
            x = self.norm(z)
            z_heads = rearrange(x, "b n (h d) -> b n h d", h=self.num_heads)
            pred_heads = self.learner(z_heads)

            err_heads = pred_heads - target_heads
            eta = torch.sigmoid(self.lr_gate(x)).unsqueeze(-1) * self.base_lr / float(self.head_dim)

            if self.use_reliability_weight:
                # Keep a small floor so low-reliability candidates can still adapt slightly.
                eta = eta * (0.1 + 0.9 * rel)

            z_heads_next = z_heads - eta * err_heads
            z_next = rearrange(z_heads_next, "b n h d -> b n (h d)")

            if self.residual_update:
                # Residual state update improves stability when target cost features are noisy.
                z = z + (z_next - x)
            else:
                z = z_next

        return z


# -----------------------------------------------------------------------------
# Three-way gated fusion
# -----------------------------------------------------------------------------


class TripleGatedFusion(nn.Module):
    """Softmax fusion among original, random-walk, and TTT-adapted states."""

    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim * 3 + 2, dim),
            nn.GELU(),
            nn.Linear(dim, 3),
        )

    def forward(self, h0, h_rw, h_ttt, conf, reliability):
        gate_in = torch.cat(
            [h0, h_rw, h_ttt, conf.unsqueeze(-1), reliability.unsqueeze(-1)],
            dim=-1,
        )
        gamma = torch.softmax(self.gate(gate_in), dim=-1)
        return (
            gamma[..., 0:1] * h0
            + gamma[..., 1:2] * h_rw
            + gamma[..., 2:3] * h_ttt
        )


# -----------------------------------------------------------------------------
# Main block
# -----------------------------------------------------------------------------


class PropRWTTL(nn.Module):
    """DA^2 RW-TTT block for PROP.

    Pipeline:
        h0 -> candidate graph P_d
           -> dual-axis soft absorbing random walk h_rw
           -> uncertainty-aware cost-TTT h_ttt
           -> triple gated fusion h_out
    """

    def __init__(
        self,
        dim,
        graph_temp=0.1,
        lambda_disp=0.1,
        lambda_cost=0.0,
        use_learnable_lambda=False,
        graph_normalize_disp=True,
        graph_normalize_cost=True,
        graph_allow_self_loop=True,
        graph_self_loop_bias=0.0,
        graph_band_radius=None,
        graph_topk=None,
        rw_steps=5,
        rw_layer_norm=True,
        rw_use_spatial=True,
        rw_spatial_mode="cross",
        rw_spatial_kernel_size=3,
        rw_init_candidate_weight=0.7,
        conf_norm="clamp",
        detach_conf=True,
        ttt_steps=2,
        ttt_rank=8,
        ttt_num_heads=4,
        ttt_base_lr=1.0,
        ttt_stop_grad_target=True,
        ttt_use_reliability_weight=True,
        ttt_use_diag=True,
        ttt_residual_update=True,
        fusion="triple_gate",
        fusion_alpha=0.6,
    ):
        super().__init__()
        self.conf_norm = conf_norm
        self.detach_conf = detach_conf
        self.fusion = fusion
        self.fusion_alpha = fusion_alpha

        self.graph = CandidateGraphBuilder(
            temp=graph_temp,
            lambda_disp=lambda_disp,
            lambda_cost=lambda_cost,
            use_learnable_lambda=use_learnable_lambda,
            normalize_disp=graph_normalize_disp,
            normalize_cost=graph_normalize_cost,
            allow_self_loop=graph_allow_self_loop,
            self_loop_bias=graph_self_loop_bias,
            band_radius=graph_band_radius,
            topk=graph_topk,
        )

        self.reliability = ReliabilityEstimator(dim)

        self.arw = DualAxisAbsorbingRandomWalk(
            dim=dim,
            steps=rw_steps,
            layer_norm=rw_layer_norm,
            spatial_mode=rw_spatial_mode,
            spatial_kernel_size=rw_spatial_kernel_size,
            use_spatial=rw_use_spatial,
            init_candidate_weight=rw_init_candidate_weight,
        )

        self.ttt = PropCostTTT(
            dim=dim,
            num_heads=ttt_num_heads,
            rank=ttt_rank,
            steps=ttt_steps,
            base_lr=ttt_base_lr,
            stop_grad_target=ttt_stop_grad_target,
            use_reliability_weight=ttt_use_reliability_weight,
            use_diag=ttt_use_diag,
            residual_update=ttt_residual_update,
        )

        if fusion == "triple_gate":
            self.fusion_gate = TripleGatedFusion(dim)
        elif fusion == "fixed":
            self.register_buffer("alpha_buf", torch.tensor(float(fusion_alpha)))
        elif fusion == "residual":
            self.fusion_beta = nn.Parameter(torch.tensor(0.0))
        else:
            raise ValueError(f"Unknown fusion mode: {fusion}")

    @staticmethod
    def normalize_conf(conf, mode):
        if mode == "none":
            return conf
        if mode == "per_pixel":
            return conf / (conf.sum(dim=-1, keepdim=True) + 1e-6)
        if mode == "clamp":
            return conf.clamp(0.05, 0.95)
        if mode == "softmax":
            return F.softmax(conf, dim=-1)
        raise ValueError(f"Unknown conf_norm: {mode}")

    def fuse(self, h0, h_rw, h_ttt, conf, reliability):
        if self.fusion == "triple_gate":
            return self.fusion_gate(h0, h_rw, h_ttt, conf, reliability)
        if self.fusion == "fixed":
            alpha = self.alpha_buf
            return alpha * h_ttt + (1.0 - alpha) * h_rw
        # Safer residual: adapt from h0 towards h_ttt, rather than h_ttt - h_rw.
        beta = torch.sigmoid(self.fusion_beta)
        return h0 + beta * (h_ttt - h0)

    def forward(
        self,
        h0,
        disp,
        seeds_cost,
        conf,
        cost_feat,
        spatial_shape=None,
        return_aux=False,
    ):
        """
        Args:
            h0:            [BHW, N, C] initial candidate embedding.
            disp:          [BHW, N] disparity indices/values.
            seeds_cost:    [BHW, N] scalar cost per candidate.
            conf:          [BHW, N] seed confidence/probability.
            cost_feat:     [BHW, N, C] cost encoder output as TTT target.
            spatial_shape: optional tuple (B, H, W). If provided and spatial RW is
                           enabled, performs local spatial-axis propagation.
            return_aux:    if True, also return diagnostic tensors.
        Returns:
            out:           [BHW, N, C]
            aux optional:  dict containing P_d, reliability, h_rw, h_ttt.
        """
        if self.detach_conf:
            conf = conf.detach()
        conf = self.normalize_conf(conf, self.conf_norm)

        P_d = self.graph(h0, disp, seeds_cost)
        reliability = self.reliability(h0, conf, disp, seeds_cost)

        h_rw = self.arw(
            h0=h0,
            P_d=P_d,
            conf=conf,
            disp=disp,
            cost=seeds_cost,
            spatial_shape=spatial_shape,
        )
        h_ttt = self.ttt(h_rw, cost_feat, reliability)
        out = self.fuse(h0, h_rw, h_ttt, conf, reliability)

        if return_aux:
            return out, {
                "P_d": P_d,
                "reliability": reliability,
                "h_rw": h_rw,
                "h_ttt": h_ttt,
            }
        return out


# -----------------------------------------------------------------------------
# Config helpers
# -----------------------------------------------------------------------------


def prop_uses_rw_ttt(cfg):
    """True if PROP uses RW-TTT as the main block or as an add-on."""
    prop_type = getattr(cfg.NMP, "PROP_TYPE", "cswin")
    if prop_type in {"rw_ttt", "da2_rw_ttt"}:
        return True
    return bool(getattr(cfg.NMP, "RW_TTT_ENABLE", False))


def prop_rw_ttt_replaces_cswin(cfg):
    """True when RW-TTT fully replaces CSWin PropagationLayer."""
    return getattr(cfg.NMP, "PROP_TYPE", "cswin") in {"rw_ttt", "da2_rw_ttt"}


def build_prop_rw_ttt(cfg):
    """Build PropRWTTL from config, or return None if disabled.

    The function is backward-compatible with your old config. New options are
    read by getattr with safe defaults, so existing configs should still work.
    """
    if not prop_uses_rw_ttt(cfg):
        return None

    dim = cfg.NMP.PROP_EMBED_DIM
    return PropRWTTL(
        dim=dim,
        graph_temp=_cfg_get(cfg.NMP, "RW_TTT_GRAPH_TEMP", 0.1),
        lambda_disp=_cfg_get(cfg.NMP, "RW_TTT_LAMBDA_DISP", 0.1),
        lambda_cost=_cfg_get(cfg.NMP, "RW_TTT_LAMBDA_COST", 0.0),
        use_learnable_lambda=_cfg_get(cfg.NMP, "RW_TTT_USE_LEARNABLE_LAMBDA", False),
        graph_normalize_disp=_cfg_get(cfg.NMP, "RW_TTT_GRAPH_NORMALIZE_DISP", True),
        graph_normalize_cost=_cfg_get(cfg.NMP, "RW_TTT_GRAPH_NORMALIZE_COST", True),
        graph_allow_self_loop=_cfg_get(cfg.NMP, "RW_TTT_GRAPH_ALLOW_SELF_LOOP", True),
        graph_self_loop_bias=_cfg_get(cfg.NMP, "RW_TTT_GRAPH_SELF_LOOP_BIAS", 0.0),
        graph_band_radius=_cfg_get(cfg.NMP, "RW_TTT_GRAPH_BAND_RADIUS", None),
        graph_topk=_cfg_get(cfg.NMP, "RW_TTT_GRAPH_TOPK", None),
        rw_steps=_cfg_get(cfg.NMP, "RW_TTT_RW_STEPS", 5),
        rw_layer_norm=_cfg_get(cfg.NMP, "RW_TTT_RW_LAYER_NORM", True),
        rw_use_spatial=_cfg_get(cfg.NMP, "RW_TTT_USE_SPATIAL", True),
        rw_spatial_mode=_cfg_get(cfg.NMP, "RW_TTT_SPATIAL_MODE", "cross"),
        rw_spatial_kernel_size=_cfg_get(cfg.NMP, "RW_TTT_SPATIAL_KERNEL_SIZE", 3),
        rw_init_candidate_weight=_cfg_get(cfg.NMP, "RW_TTT_INIT_CANDIDATE_WEIGHT", 0.7),
        conf_norm=_cfg_get(cfg.NMP, "RW_TTT_CONF_NORM", "clamp"),
        detach_conf=_cfg_get(cfg.NMP, "RW_TTT_DETACH_CONF", True),
        ttt_steps=_cfg_get(cfg.NMP, "RW_TTT_TTT_STEPS", 2),
        ttt_rank=_cfg_get(cfg.NMP, "RW_TTT_TTT_RANK", 8),
        ttt_num_heads=_cfg_get(cfg.NMP, "RW_TTT_TTT_NUM_HEADS", 4),
        ttt_base_lr=_cfg_get(cfg.NMP, "RW_TTT_TTT_BASE_LR", 1.0),
        ttt_stop_grad_target=_cfg_get(cfg.NMP, "RW_TTT_TTT_STOP_GRAD_TARGET", True),
        ttt_use_reliability_weight=_cfg_get(cfg.NMP, "RW_TTT_TTT_USE_RELIABILITY_WEIGHT", True),
        ttt_use_diag=_cfg_get(cfg.NMP, "RW_TTT_TTT_USE_DIAG", True),
        ttt_residual_update=_cfg_get(cfg.NMP, "RW_TTT_TTT_RESIDUAL_UPDATE", True),
        fusion=_cfg_get(cfg.NMP, "RW_TTT_FUSION", "triple_gate"),
        fusion_alpha=_cfg_get(cfg.NMP, "RW_TTT_FUSION_ALPHA", 0.6),
    )
