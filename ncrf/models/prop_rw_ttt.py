"""PROP candidate-axis Random Walk + Test-Time Transformer (RW-TTT)."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from ncrf.models.spatial_ttt_nmp import LowRankTTTLearner


class CandidateGraphBuilder(nn.Module):
    """Build row-stochastic transition matrix P over N disparity candidates per pixel."""

    def __init__(
        self,
        temp=0.1,
        lambda_disp=0.1,
        lambda_cost=0.0,
        use_learnable_lambda=False,
    ):
        super().__init__()
        self.temp = temp
        self.lambda_disp = lambda_disp
        self.lambda_cost = lambda_cost
        if use_learnable_lambda:
            self.log_lambda_disp = nn.Parameter(torch.tensor(0.0))
            self.log_lambda_cost = nn.Parameter(torch.tensor(0.0))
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

    def forward(self, emb, disp, cost_scalar):
        """
        emb:          [BHW, N, C]
        disp:         [BHW, N]
        cost_scalar:  [BHW, N]
        Returns:
            P: [BHW, N, N]
        """
        emb_norm = F.normalize(emb, dim=-1)
        emb_sim = torch.bmm(emb_norm, emb_norm.transpose(1, 2))

        disp_dist = (disp.unsqueeze(2) - disp.unsqueeze(1)).abs()
        cost_dist = (cost_scalar.unsqueeze(2) - cost_scalar.unsqueeze(1)).abs()

        score = emb_sim - self._lam_disp() * disp_dist - self._lam_cost() * cost_dist
        eye = torch.eye(score.shape[1], device=score.device, dtype=torch.bool).unsqueeze(0)
        score = score.masked_fill(eye, float("-inf"))
        P = F.softmax(score / self.temp, dim=-1)
        return P


class AbsorbingRandomWalk(nn.Module):
    """Confidence-anchored absorbing random walk on the candidate graph."""

    def __init__(self, steps=5, layer_norm=True):
        super().__init__()
        self.steps = steps
        self.layer_norm = layer_norm

    def forward(self, emb, P, conf):
        """
        emb:  [BHW, N, C]
        P:    [BHW, N, N]
        conf: [BHW, N]
        """
        anchor = emb
        state = emb
        q = conf.unsqueeze(-1)

        for _ in range(self.steps):
            msg = torch.bmm(P, state)
            state = q * anchor + (1.0 - q) * msg
            if self.layer_norm:
                state = F.layer_norm(state, state.shape[-1:])
        return state


class PropCostTTT(nn.Module):
    """Low-rank TTT with cost_feat as self-supervised target."""

    def __init__(
        self,
        dim,
        num_heads=4,
        rank=8,
        steps=2,
        base_lr=1.0,
        stop_grad_target=True,
        use_conf_weight_eta=False,
        use_diag=True,
    ):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} must be divisible by num_heads {num_heads}"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.steps = steps
        self.base_lr = base_lr
        self.stop_grad_target = stop_grad_target
        self.use_conf_weight_eta = use_conf_weight_eta

        self.norm = nn.LayerNorm(dim)
        self.lr_gate = nn.Linear(dim, num_heads)
        self.learner = LowRankTTTLearner(
            num_heads=num_heads,
            head_dim=self.head_dim,
            rank=rank,
            use_diag=use_diag,
        )

    def forward(self, state, cost_feat, conf):
        """
        state:     [BHW, N, C]
        cost_feat: [BHW, N, C]
        conf:      [BHW, N]
        """
        z = state
        target = cost_feat.detach() if self.stop_grad_target else cost_feat

        target_heads = rearrange(target, "b n (h d) -> b n h d", h=self.num_heads)

        for _ in range(self.steps):
            x = self.norm(z)
            z_heads = rearrange(x, "b n (h d) -> b n h d", h=self.num_heads)
            pred_heads = self.learner(z_heads)

            err_heads = pred_heads - target_heads
            eta = torch.sigmoid(self.lr_gate(x)).unsqueeze(-1) * self.base_lr / float(self.head_dim)
            if self.use_conf_weight_eta:
                eta = eta * (0.1 + 0.9 * conf.unsqueeze(-1).unsqueeze(-1))

            z_heads = z_heads - eta * err_heads
            z = rearrange(z_heads, "b n h d -> b n (h d)")

        return z


class PropRWTTL(nn.Module):
    """RW-TTT block for PROP: graph -> ARW -> cost-TTT -> fusion."""

    def __init__(
        self,
        dim,
        graph_temp=0.1,
        lambda_disp=0.1,
        lambda_cost=0.0,
        use_learnable_lambda=False,
        rw_steps=5,
        rw_layer_norm=True,
        conf_norm="per_pixel",
        ttt_steps=2,
        ttt_rank=8,
        ttt_num_heads=4,
        ttt_base_lr=1.0,
        ttt_stop_grad_target=True,
        ttt_conf_weight_eta=False,
        ttt_use_diag=True,
        fusion="residual",
        fusion_alpha=0.6,
    ):
        super().__init__()
        self.conf_norm = conf_norm
        self.fusion = fusion
        self.fusion_alpha = fusion_alpha

        self.graph = CandidateGraphBuilder(
            temp=graph_temp,
            lambda_disp=lambda_disp,
            lambda_cost=lambda_cost,
            use_learnable_lambda=use_learnable_lambda,
        )
        self.arw = AbsorbingRandomWalk(steps=rw_steps, layer_norm=rw_layer_norm)
        self.ttt = PropCostTTT(
            dim=dim,
            num_heads=ttt_num_heads,
            rank=ttt_rank,
            steps=ttt_steps,
            base_lr=ttt_base_lr,
            stop_grad_target=ttt_stop_grad_target,
            use_conf_weight_eta=ttt_conf_weight_eta,
            use_diag=ttt_use_diag,
        )

        if fusion == "residual":
            self.fusion_beta = nn.Parameter(torch.tensor(0.0))
        elif fusion == "fixed":
            self.register_buffer("alpha_buf", torch.tensor(float(fusion_alpha)))
        elif fusion == "gate":
            self.gate = nn.Linear(dim * 2 + 1, dim)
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
        raise ValueError(f"Unknown conf_norm: {mode}")

    def fuse(self, h0, h_rw, h_ttt, conf):
        if self.fusion == "residual":
            beta = torch.sigmoid(self.fusion_beta)
            return h0 + beta * (h_ttt - h_rw)
        if self.fusion == "fixed":
            alpha = self.alpha_buf
            return alpha * h_ttt + (1.0 - alpha) * h_rw
        gate_in = torch.cat([h_rw, h_ttt, conf.unsqueeze(-1)], dim=-1)
        gamma = torch.sigmoid(self.gate(gate_in))
        return gamma * h_ttt + (1.0 - gamma) * h_rw

    def forward(self, h0, disp, seeds_cost, conf, cost_feat, spatial_shape=None, return_aux=False):
        """
        h0:         [BHW, N, C] initial sample embedding
        disp:       [BHW, N]    disparity indices (float)
        seeds_cost: [BHW, N]    scalar cost per candidate
        conf:       [BHW, N]    seed confidence from DPN prob
        cost_feat:  [BHW, N, C] cost encoder output (TTT target)
        spatial_shape: ignored in basic RW-TTT (API compatibility with da2).
        """
        conf = self.normalize_conf(conf.detach(), self.conf_norm)
        P = self.graph(h0, disp, seeds_cost)
        h_rw = self.arw(h0, P, conf)
        h_ttt = self.ttt(h_rw, cost_feat, conf)
        return self.fuse(h0, h_rw, h_ttt, conf)


_RW_TTT_REPLACE_TYPES = frozenset({"rw_ttt", "da2_rw_ttt"})


def prop_uses_rw_ttt(cfg):
    """True if PROP uses RW-TTT as the main block (replace CSWin) or as CSWin add-on."""
    prop_type = getattr(cfg.NMP, "PROP_TYPE", "cswin")
    if prop_type in _RW_TTT_REPLACE_TYPES:
        return True
    return bool(getattr(cfg.NMP, "RW_TTT_ENABLE", False))


def prop_rw_ttt_replaces_cswin(cfg):
    """True when RW-TTT fully replaces CSWin PropagationLayer (no stripe attention)."""
    return getattr(cfg.NMP, "PROP_TYPE", "cswin") in _RW_TTT_REPLACE_TYPES


def build_prop_rw_ttt(cfg):
    """Build PropRWTTL from config, or return None if disabled."""
    prop_type = getattr(cfg.NMP, "PROP_TYPE", "cswin")
    if prop_type == "da2_rw_ttt":
        from ncrf.models.prop_rw_ttt_da2 import build_prop_rw_ttt as build_da2
        return build_da2(cfg)
    if not prop_uses_rw_ttt(cfg):
        return None
    dim = cfg.NMP.PROP_EMBED_DIM
    return PropRWTTL(
        dim=dim,
        graph_temp=cfg.NMP.RW_TTT_GRAPH_TEMP,
        lambda_disp=cfg.NMP.RW_TTT_LAMBDA_DISP,
        lambda_cost=cfg.NMP.RW_TTT_LAMBDA_COST,
        use_learnable_lambda=cfg.NMP.RW_TTT_USE_LEARNABLE_LAMBDA,
        rw_steps=cfg.NMP.RW_TTT_RW_STEPS,
        rw_layer_norm=cfg.NMP.RW_TTT_RW_LAYER_NORM,
        conf_norm=cfg.NMP.RW_TTT_CONF_NORM,
        ttt_steps=cfg.NMP.RW_TTT_TTT_STEPS,
        ttt_rank=cfg.NMP.RW_TTT_TTT_RANK,
        ttt_num_heads=cfg.NMP.RW_TTT_TTT_NUM_HEADS,
        ttt_base_lr=cfg.NMP.RW_TTT_TTT_BASE_LR,
        ttt_stop_grad_target=cfg.NMP.RW_TTT_TTT_STOP_GRAD_TARGET,
        ttt_conf_weight_eta=cfg.NMP.RW_TTT_TTT_CONF_WEIGHT_ETA,
        ttt_use_diag=cfg.NMP.RW_TTT_TTT_USE_DIAG,
        fusion=cfg.NMP.RW_TTT_FUSION,
        fusion_alpha=cfg.NMP.RW_TTT_FUSION_ALPHA,
    )
