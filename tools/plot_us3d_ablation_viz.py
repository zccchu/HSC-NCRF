#!/usr/bin/env python3
"""Generate US3D Spatial-TTT ablation figures.

Panels
------
1) a5 (v1) vs a7_tttlr1 (v2): validation curves + optional qualitative error grids
2) hard-token-ratio and lambda_g ablation bar charts
3) split_ln (a7_tttlr1) vs sum_ln (a7_sumln) bars (+ optional curves)

Examples
--------
# metrics-only (CPU, fast)
python tools/plot_us3d_ablation_viz.py --out-dir study/us3d_ablation_viz

# also render qualitative error grids (needs GPU + checkpoint_best.pth)
python tools/plot_us3d_ablation_viz.py --out-dir study/us3d_ablation_viz --qualitative --num-samples 6
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CKPT = ROOT / "checkpoints"


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------


def load_metrics(exp: str) -> List[dict]:
    path = CKPT / exp / "metrics.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def val_series(rows: List[dict], key: str) -> Tuple[List[int], List[float]]:
    xs, ys = [], []
    for r in rows:
        if r.get("type") != "val" or key not in r:
            continue
        xs.append(int(r["step"]))
        ys.append(float(r[key]))
    return xs, ys


def best_val(rows: List[dict]) -> dict:
    best = None
    for r in rows:
        if r.get("type") != "val":
            continue
        epe = r.get("val_disp.epe", r.get("val_epe"))
        if epe is None:
            continue
        if best is None or float(epe) < float(best["epe"]):
            best = {
                "epe": float(epe),
                "d1": float(r.get("val_disp.d1", float("nan"))),
                "bad1": float(r.get("val_disp.bad 1.0", float("nan"))),
                "bad3": float(r.get("val_disp.bad 3.0", float("nan"))),
                "step": r.get("step"),
            }
    if best is None:
        raise RuntimeError("no val metrics found")
    return best


def moving_average(y: Sequence[float], w: int) -> np.ndarray:
    if len(y) == 0:
        return np.asarray(y, dtype=float)
    w = max(1, min(int(w), len(y)))
    kernel = np.ones(w, dtype=float) / w
    return np.convolve(np.asarray(y, dtype=float), kernel, mode="same")


def bar_values(labels: Sequence[str], values: Sequence[float], ylabel: str, title: str, out: Path):
    fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    x = np.arange(len(labels))
    bars = ax.bar(x, values, color="#4C78A8", edgecolor="none", width=0.62)
    ax.set_xticks(x)
    ax.set_xticklabels(list(labels))
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    ymin = min(values)
    ymax = max(values)
    pad = max(1e-3, 0.08 * (ymax - ymin + 1e-6))
    ax.set_ylim(ymin - pad, ymax + pad)
    for b, v in zip(bars, values):
        ax.text(
            b.get_x() + b.get_width() / 2,
            v + 0.15 * pad,
            f"{v:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[save] {out}")


def multi_metric_bars(
    group_labels: Sequence[str],
    metrics: Dict[str, Sequence[float]],
    title: str,
    out: Path,
):
    """Grouped bars for EPE / D1 / Bad1 / Bad3."""
    keys = list(metrics.keys())
    n_groups = len(group_labels)
    n_metrics = len(keys)
    x = np.arange(n_groups)
    width = min(0.8 / n_metrics, 0.22)

    fig, ax = plt.subplots(figsize=(8.5, 4.4), constrained_layout=True)
    colors = ["#4C78A8", "#F58518", "#54A24B", "#E45756"]
    for i, key in enumerate(keys):
        vals = list(metrics[key])
        offset = (i - (n_metrics - 1) / 2) * width
        ax.bar(x + offset, vals, width=width, label=key, color=colors[i % len(colors)])
    ax.set_xticks(x)
    ax.set_xticklabels(list(group_labels))
    ax.set_title(title)
    ax.legend(frameon=False, ncol=min(4, n_metrics))
    ax.grid(True, axis="y", alpha=0.3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[save] {out}")


# ---------------------------------------------------------------------------
# Panel 1: v1 vs v2 curves
# ---------------------------------------------------------------------------


def plot_v1_vs_v2_curves(out_dir: Path, smooth: int = 5):
    a5 = load_metrics("us3d_ablation_a5")
    a7 = load_metrics("us3d_ablation_a7_tttlr1")
    keys = [
        ("val_disp.epe", "EPE"),
        ("val_disp.d1", "D1"),
        ("val_disp.bad 1.0", "Bad 1.0"),
        ("val_disp.bad 3.0", "Bad 3.0"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for ax, (key, title) in zip(axes.ravel(), keys):
        x1, y1 = val_series(a5, key)
        x2, y2 = val_series(a7, key)
        if x1:
            ax.plot(x1, y1, color="#9ECAE9", linewidth=1.0, alpha=0.55)
            ax.plot(x1, moving_average(y1, smooth), color="#08519C", linewidth=2.0, label="a5 (v1)")
        if x2:
            ax.plot(x2, y2, color="#FDBB84", linewidth=1.0, alpha=0.55)
            ax.plot(x2, moving_average(y2, smooth), color="#D94701", linewidth=2.0, label="a7_tttlr1 (v2)")
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False, fontsize=9)
    out = out_dir / "01_a5_vs_a7_tttlr1_val_curves.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[save] {out}")

    # compact best-metric summary bars
    b5, b7 = best_val(a5), best_val(a7)
    multi_metric_bars(
        ["a5 (v1)", "a7_tttlr1 (v2)"],
        {
            "EPE": [b5["epe"], b7["epe"]],
            "D1": [b5["d1"], b7["d1"]],
            "Bad1": [b5["bad1"], b7["bad1"]],
            "Bad3": [b5["bad3"], b7["bad3"]],
        },
        "Best validation metrics: Spatial-TTT v1 vs v2",
        out_dir / "01_a5_vs_a7_tttlr1_best_bars.png",
    )


# ---------------------------------------------------------------------------
# Panel 2: hard ratio / lambda_g ablations
# ---------------------------------------------------------------------------


def plot_hard_ratio_and_lambda(out_dir: Path):
    hard_exps = [
        ("0.25", "us3d_ablation_a7_tttlr1_tttheard_ratio_0.25"),
        ("0.50", "us3d_ablation_a7_tttlr1"),
        ("0.75", "us3d_ablation_a7_tttlr1_tttheard_ratio_0.75"),
    ]
    lam_exps = [
        ("0.40", "us3d_ablation_a7_tttlr1_tttheard_ratio_0.5_corrlambda_0.4"),
        ("0.50", "us3d_ablation_a7_tttlr1"),
        ("0.75", "us3d_ablation_a7_tttlr1_tttheard_ratio_0.5_corrlambda_0.75"),
    ]

    hard_best = [best_val(load_metrics(e)) for _, e in hard_exps]
    lam_best = [best_val(load_metrics(e)) for _, e in lam_exps]

    bar_values(
        [x for x, _ in hard_exps],
        [b["epe"] for b in hard_best],
        "Best EPE",
        r"Ablation: $r$ (hard token ratio)",
        out_dir / "02_hard_token_ratio_epe.png",
    )
    multi_metric_bars(
        [x for x, _ in hard_exps],
        {
            "EPE": [b["epe"] for b in hard_best],
            "D1": [b["d1"] for b in hard_best],
            "Bad1": [b["bad1"] for b in hard_best],
            "Bad3": [b["bad3"] for b in hard_best],
        },
        r"Ablation: hard token ratio $r$",
        out_dir / "02_hard_token_ratio_metrics.png",
    )

    bar_values(
        [x for x, _ in lam_exps],
        [b["epe"] for b in lam_best],
        "Best EPE",
        r"Ablation: $\lambda_g$ (TTT_CORR_LAMBDA)",
        out_dir / "02_lambda_g_epe.png",
    )
    multi_metric_bars(
        [x for x, _ in lam_exps],
        {
            "EPE": [b["epe"] for b in lam_best],
            "D1": [b["d1"] for b in lam_best],
            "Bad1": [b["bad1"] for b in lam_best],
            "Bad3": [b["bad3"] for b in lam_best],
        },
        r"Ablation: $\lambda_g$",
        out_dir / "02_lambda_g_metrics.png",
    )


# ---------------------------------------------------------------------------
# Panel 3: split_ln vs sum_ln
# ---------------------------------------------------------------------------


def plot_split_vs_sum(out_dir: Path, smooth: int = 5):
    split = load_metrics("us3d_ablation_a7_tttlr1")
    sumln = load_metrics("us3d_ablation_a7_sumln")
    bs, bu = best_val(split), best_val(sumln)

    multi_metric_bars(
        ["split_ln", "sum_ln"],
        {
            "EPE": [bs["epe"], bu["epe"]],
            "D1": [bs["d1"], bu["d1"]],
            "Bad1": [bs["bad1"], bu["bad1"]],
            "Bad3": [bs["bad3"], bu["bad3"]],
        },
        "Epipolar target style: split_ln vs sum_ln",
        out_dir / "03_split_ln_vs_sum_ln_bars.png",
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), constrained_layout=True)
    for ax, key, title in zip(
        axes,
        ["val_disp.epe", "val_disp.d1"],
        ["EPE", "D1"],
    ):
        x1, y1 = val_series(split, key)
        x2, y2 = val_series(sumln, key)
        if x1:
            ax.plot(x1, moving_average(y1, smooth), color="#08519C", linewidth=2.0, label="split_ln")
        if x2:
            ax.plot(x2, moving_average(y2, smooth), color="#D94701", linewidth=2.0, label="sum_ln")
        ax.set_title(title)
        ax.set_xlabel("step")
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=False)
    out = out_dir / "03_split_ln_vs_sum_ln_curves.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[save] {out}")


# ---------------------------------------------------------------------------
# Qualitative: error grids
# ---------------------------------------------------------------------------


def _to_uint8_rgb(img_chw: "torch.Tensor") -> np.ndarray:
    import torch

    x = img_chw.detach().float().cpu()
    if x.min() < 0:  # ImageNet-normalized
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        x = x * std + mean
    x = x.clamp(0, 1).permute(1, 2, 0).numpy()
    return (x * 255.0).astype(np.uint8)


def _error_rgb(error: np.ndarray) -> np.ndarray:
    from ncrf.utils.visualization import gen_error_colormap

    cols = gen_error_colormap()
    e = error / 3.0
    out = np.zeros(error.shape + (3,), dtype=np.float32)
    for i in range(cols.shape[0]):
        m = (e >= cols[i, 0]) & (e < cols[i, 1])
        out[m] = cols[i, 2:]
    return out.astype(np.uint8)


def _disp_rgb(disp: np.ndarray, vmin: Optional[float] = None, vmax: Optional[float] = None) -> np.ndarray:
    d = disp.astype(np.float32)
    lo = np.nanmin(d) if vmin is None else vmin
    hi = np.nanmax(d) if vmax is None else vmax
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        lo, hi = -64.0, 64.0
    norm = np.clip((d - lo) / (hi - lo + 1e-6), 0, 1)
    cmap = plt.get_cmap("turbo")
    return (cmap(norm)[..., :3] * 255).astype(np.uint8)


def load_model(exp: str, device: str):
    import torch
    from ncrf.config import get_cfg
    from ncrf.models import build_model

    cfg_path = CKPT / exp / "config.yaml"
    ckpt_path = CKPT / exp / "checkpoint_best.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)

    cfg = get_cfg()
    cfg.merge_from_file(str(cfg_path))
    cfg.freeze()
    model = build_model(cfg)[0]
    model = model.to(device)
    weights = torch.load(ckpt_path, map_location=device)
    state = weights["model"] if isinstance(weights, dict) and "model" in weights else weights
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, cfg


def _center_crop_sample(sample: dict, crop_h: int, crop_w: int) -> dict:
    """Center-crop tensors so Spatial-TTT v1 full-res corr layout issues are avoided."""
    import torch

    _, h, w = sample["img1"].shape
    ch, cw = min(crop_h, h), min(crop_w, w)
    # keep multiples of 32 for NMRF / window sizes
    ch = max(32, ch - (ch % 32))
    cw = max(32, cw - (cw % 32))
    y0 = max(0, (h - ch) // 2)
    x0 = max(0, (w - cw) // 2)
    y1, x1 = y0 + ch, x0 + cw
    out = dict(sample)
    out["img1"] = sample["img1"][:, y0:y1, x0:x1].contiguous()
    out["img2"] = sample["img2"][:, y0:y1, x0:x1].contiguous()
    out["disp"] = sample["disp"][y0:y1, x0:x1].contiguous()
    out["valid"] = sample["valid"][y0:y1, x0:x1].contiguous()
    return out


def run_qualitative(
    out_dir: Path,
    split: str = "val",
    num_samples: int = 6,
    indices: Optional[Sequence[int]] = None,
    device: str = "cuda",
    pick_hardest: bool = True,
    crop_h: int = 768,
    crop_w: int = 768,
):
    import torch
    from ncrf.data.datasets import US3D

    exp_a = "us3d_ablation_a5"
    exp_b = "us3d_ablation_a7_tttlr1"

    print(f"[qual] loading models on {device} ...")
    model_a, cfg = load_model(exp_a, device)
    model_b, _ = load_model(exp_b, device)

    us3d_root = getattr(cfg.DATASETS, "US3D_ROOT", "") or "datasets/US3D"
    if not os.path.isabs(us3d_root):
        us3d_root = str(ROOT / us3d_root)
    dataset = US3D(root=us3d_root, split=split)
    min_d = float(cfg.TEST.EVAL_MIN_DISP[0])
    max_d = float(cfg.TEST.EVAL_MAX_DISP[0])

    def prepare(sample):
        return _center_crop_sample(sample, crop_h, crop_w)

    def predict(model, sample):
        inp = {"img1": sample["img1"][None].to(device), "img2": sample["img2"][None].to(device)}
        out = model(inp)
        return out["disp"][0].detach().float().cpu()

    def sample_epe(pred, gt, valid):
        mask = valid.bool() & (gt >= min_d) & (gt < max_d)
        if mask.any():
            return float((pred - gt).abs()[mask].mean())
        return float("inf")

    n = len(dataset)
    if indices is not None:
        idxs = list(indices)
    elif pick_hardest:
        # score by a5 EPE - a7 EPE on a probe subset, keep largest gaps
        probe = list(range(0, n, max(1, n // max(num_samples * 8, 1))))[: max(40, num_samples * 6)]
        scored = []
        print(f"[qual] probing {len(probe)} samples (center crop {crop_h}x{crop_w}) ...")
        for i in probe:
            sample = prepare(dataset[i])
            gt = sample["disp"]
            valid = sample["valid"]
            pa = predict(model_a, sample)
            pb = predict(model_b, sample)
            ea = sample_epe(pa, gt, valid)
            eb = sample_epe(pb, gt, valid)
            scored.append((ea - eb, i, ea, eb))
        scored.sort(reverse=True)
        idxs = [i for _, i, _, _ in scored[:num_samples]]
        print("[qual] selected indices:", idxs)
    else:
        idxs = list(range(min(num_samples, n)))

    qdir = out_dir / "01_qualitative_a5_vs_a7_tttlr1"
    qdir.mkdir(parents=True, exist_ok=True)

    for rank, idx in enumerate(idxs):
        sample = prepare(dataset[idx])
        rgb = _to_uint8_rgb(sample["img1"])
        gt = sample["disp"].float()
        valid = sample["valid"].bool() & (gt >= min_d) & (gt < max_d)

        pa = predict(model_a, sample)
        pb = predict(model_b, sample)
        ea = (pa - gt).abs().numpy()
        eb = (pb - gt).abs().numpy()
        ea[~valid.numpy()] = 0
        eb[~valid.numpy()] = 0

        # shared disp range for fair colormap
        vals = torch.cat([gt[valid], pa[valid], pb[valid]]) if valid.any() else gt.reshape(-1)
        vmin = float(vals.min())
        vmax = float(vals.max())

        panels = [
            ("Left", rgb),
            ("GT", _disp_rgb(gt.numpy(), vmin, vmax)),
            ("a5 pred", _disp_rgb(pa.numpy(), vmin, vmax)),
            ("a7_tttlr1 pred", _disp_rgb(pb.numpy(), vmin, vmax)),
            ("a5 error", _error_rgb(ea)),
            ("a7_tttlr1 error", _error_rgb(eb)),
        ]

        fig, axes = plt.subplots(2, 3, figsize=(12, 7.2), constrained_layout=True)
        for ax, (title, img) in zip(axes.ravel(), panels):
            ax.imshow(img)
            ax.set_title(title, fontsize=11)
            ax.axis("off")

        epe_a = sample_epe(pa, gt, valid)
        epe_b = sample_epe(pb, gt, valid)
        fig.suptitle(
            f"idx={idx} (crop {sample['disp'].shape[0]}x{sample['disp'].shape[1]})  "
            f"EPE: a5={epe_a:.3f} | a7_tttlr1={epe_b:.3f}",
            fontsize=12,
        )
        out = qdir / f"sample_{rank:02d}_idx{idx}.png"
        fig.savefig(out, dpi=180)
        plt.close(fig)
        print(f"[save] {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(description="US3D ablation visualization")
    p.add_argument(
        "--out-dir",
        default=str(ROOT / "study" / "us3d_ablation_viz"),
        help="directory to write figures",
    )
    p.add_argument("--smooth", type=int, default=5, help="moving-average window for curves")
    p.add_argument("--qualitative", action="store_true", help="also render a5 vs a7 error grids")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--num-samples", type=int, default=6)
    p.add_argument("--indices", type=int, nargs="*", default=None, help="fixed sample indices")
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-pick-hardest", action="store_true", help="use first N samples instead of largest gaps")
    p.add_argument("--crop-h", type=int, default=768, help="center-crop height for qualitative (multiple of 32)")
    p.add_argument("--crop-w", type=int, default=768, help="center-crop width for qualitative (multiple of 32)")
    p.add_argument(
        "--panels",
        nargs="+",
        default=["curves", "hard_lambda", "split_sum"],
        choices=["curves", "hard_lambda", "split_sum", "qualitative", "all"],
        help="which figure panels to generate",
    )
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    panels = set(args.panels)
    if "all" in panels:
        panels = {"curves", "hard_lambda", "split_sum", "qualitative"}
    if args.qualitative:
        panels.add("qualitative")

    if "curves" in panels:
        plot_v1_vs_v2_curves(out_dir, smooth=args.smooth)
    if "hard_lambda" in panels:
        plot_hard_ratio_and_lambda(out_dir)
    if "split_sum" in panels:
        plot_split_vs_sum(out_dir, smooth=args.smooth)
    if "qualitative" in panels:
        import torch

        with torch.no_grad():
            run_qualitative(
                out_dir,
                split=args.split,
                num_samples=args.num_samples,
                indices=args.indices,
                device=args.device,
                pick_hardest=not args.no_pick_hardest,
                crop_h=args.crop_h,
                crop_w=args.crop_w,
            )

    print(f"Done. Figures in: {out_dir}")


if __name__ == "__main__":
    main()
