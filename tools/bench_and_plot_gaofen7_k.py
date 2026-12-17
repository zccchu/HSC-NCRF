#!/usr/bin/env python3
"""Benchmark inference time and plot GaoFen7 NUM_PROPOSALS (K) ablation figures.

Reads best validation metrics from each ``checkpoints/gaofen7_k_ablation/k{K}/metrics.jsonl``,
times ``checkpoint_best.pth`` on GaoFen7 test images, then draws dual-axis plots similar to
the reference figure:

  left : Bad1.0 (%) + D1-all (%) vs Time (ms)
  right: Bad1.0 (%) + EPE-all (px) vs Time (ms)

Examples
--------
# after trainings finish
python tools/bench_and_plot_gaofen7_k.py

# only plot from an existing summary json
python tools/bench_and_plot_gaofen7_k.py --summary study/gaofen7_k_ablation/summary.json --skip-bench
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_best_metrics(exp_dir: Path) -> dict:
    path = exp_dir / "metrics.jsonl"
    if not path.is_file():
        raise FileNotFoundError(path)
    best = None
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("type") != "val":
                continue
            epe = r.get("val_disp.epe", r.get("val_epe"))
            if epe is None:
                continue
            epe = float(epe)
            if best is None or epe < best["epe"]:
                best = {
                    "epe": epe,
                    "d1": float(r.get("val_disp.d1", float("nan"))),
                    "bad1": float(r.get("val_disp.bad 1.0", float("nan"))),
                    "bad3": float(r.get("val_disp.bad 3.0", float("nan"))),
                    "step": r.get("step"),
                }
    if best is None:
        raise RuntimeError(f"no val metrics in {path}")
    return best


def load_model(exp_dir: Path, device: str):
    import torch
    from ncrf.config import get_cfg
    from ncrf.models import build_model

    cfg_path = exp_dir / "config.yaml"
    ckpt_path = exp_dir / "checkpoint_best.pth"
    if not ckpt_path.is_file():
        raise FileNotFoundError(ckpt_path)

    cfg = get_cfg()
    cfg.merge_from_file(str(cfg_path))
    cfg.freeze()
    model = build_model(cfg)[0].to(device)
    weights = torch.load(ckpt_path, map_location=device)
    state = weights["model"] if isinstance(weights, dict) and "model" in weights else weights
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, cfg


def benchmark_time_ms(
    exp_dir: Path,
    device: str = "cuda",
    warmup: int = 5,
    repeats: int = 20,
    max_images: int = 20,
    fixed_size: Optional[Sequence[int]] = (1024, 1024),
) -> float:
    """Return mean forward time in ms (CUDA event timing)."""
    import torch
    from ncrf.data.datasets import GaoFen7Stereo

    model, cfg = load_model(exp_dir, device)
    us3d_root = getattr(cfg.DATASETS, "GAOFEN7_ROOT", "") or "datasets/GaoFen7"
    if not os.path.isabs(us3d_root):
        us3d_root = str(ROOT / us3d_root)
    dataset = GaoFen7Stereo(root=us3d_root, split="test")
    n = min(len(dataset), max_images)

    def prepare(i: int):
        sample = dataset[i]
        img1 = sample["img1"]
        img2 = sample["img2"]
        if fixed_size is not None:
            th, tw = fixed_size
            _, h, w = img1.shape
            ch, cw = min(th, h), min(tw, w)
            ch = ch - (ch % 32)
            cw = cw - (cw % 32)
            y0 = (h - ch) // 2
            x0 = (w - cw) // 2
            img1 = img1[:, y0 : y0 + ch, x0 : x0 + cw].contiguous()
            img2 = img2[:, y0 : y0 + ch, x0 : x0 + cw].contiguous()
        return {
            "img1": img1[None].to(device, non_blocking=True),
            "img2": img2[None].to(device, non_blocking=True),
        }

    # warmup
    with torch.no_grad():
        for i in range(min(warmup, n)):
            _ = model(prepare(i % n))
    torch.cuda.synchronize()

    starter = torch.cuda.Event(enable_timing=True)
    ender = torch.cuda.Event(enable_timing=True)
    times = []
    with torch.no_grad():
        for r in range(repeats):
            inp = prepare(r % n)
            starter.record()
            _ = model(inp)
            ender.record()
            torch.cuda.synchronize()
            times.append(starter.elapsed_time(ender))  # ms

    mean_ms = float(np.mean(times))
    std_ms = float(np.std(times))
    print(f"[bench] {exp_dir.name}: {mean_ms:.2f} ± {std_ms:.2f} ms  (n={repeats})")
    del model
    torch.cuda.empty_cache()
    return mean_ms


def collect_summary(
    ckpt_root: Path,
    k_list: Sequence[int],
    device: str,
    skip_bench: bool,
    time_fallback: Optional[Dict[int, float]] = None,
) -> List[dict]:
    rows = []
    for k in k_list:
        exp_dir = ckpt_root / f"k{k}"
        metrics = load_best_metrics(exp_dir)
        if skip_bench:
            if time_fallback and k in time_fallback:
                t_ms = float(time_fallback[k])
            else:
                raise RuntimeError(f"skip-bench requires time for K={k}")
        else:
            t_ms = benchmark_time_ms(exp_dir, device=device)
        rows.append(
            {
                "K": int(k),
                "time_ms": t_ms,
                "epe": metrics["epe"],
                "d1": metrics["d1"],
                "bad1": metrics["bad1"],
                "bad3": metrics["bad3"],
                "best_step": metrics["step"],
                "exp_dir": str(exp_dir),
            }
        )
    rows.sort(key=lambda r: r["K"])
    return rows


def plot_k_ablation(rows: List[dict], out_path: Path):
    """Dual-axis figure matching the reference style."""
    xs = [r["time_ms"] for r in rows]
    bad1 = [r["bad1"] for r in rows]
    d1 = [r["d1"] for r in rows]
    epe = [r["epe"] for r in rows]
    ks = [r["K"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)

    # ---- left: Bad1 + D1 ----
    ax = axes[0]
    ax2 = ax.twinx()
    (l1,) = ax.plot(xs, bad1, color="#C0392B", marker="*", markersize=12, linewidth=1.8, label="Bad1.0 (%)")
    (l2,) = ax2.plot(xs, d1, color="#2471A3", marker="o", markersize=7, linewidth=1.6, label="D1-all (%)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Bad1.0 (%)", color="#C0392B")
    ax2.set_ylabel("D1-all (%)", color="#2471A3")
    ax.tick_params(axis="y", colors="#C0392B")
    ax2.tick_params(axis="y", colors="#2471A3")
    ax.grid(True, alpha=0.35)
    for x, y, k in zip(xs, bad1, ks):
        ax.annotate(f"K={k}", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9, color="#C0392B")
    ax.legend(handles=[l1, l2], loc="upper right", frameon=True, fontsize=9)

    # ---- right: Bad1 + EPE ----
    ax = axes[1]
    ax2 = ax.twinx()
    (l1,) = ax.plot(xs, bad1, color="#C0392B", marker="*", markersize=12, linewidth=1.8, label="Bad1.0 (%)")
    (l2,) = ax2.plot(xs, epe, color="#2471A3", marker="o", markersize=7, linewidth=1.6, label="EPE-all (px)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Bad1.0 (%)", color="#C0392B")
    ax2.set_ylabel("EPE-all (px)", color="#2471A3")
    ax.tick_params(axis="y", colors="#C0392B")
    ax2.tick_params(axis="y", colors="#2471A3")
    ax.grid(True, alpha=0.35)
    for x, y, k in zip(xs, bad1, ks):
        ax.annotate(f"K={k}", (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9, color="#C0392B")
    ax.legend(handles=[l1, l2], loc="upper right", frameon=True, fontsize=9)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"[save] {out_path}")


def plot_metric_vs_k(rows: List[dict], out_path: Path):
    ks = [r["K"] for r in rows]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), constrained_layout=True)
    for ax, key, title in zip(
        axes,
        ["epe", "d1", "bad1"],
        ["EPE (px)", "D1 (%)", "Bad1.0 (%)"],
    ):
        ys = [r[key] for r in rows]
        ax.plot(ks, ys, marker="o", color="#2C3E50", linewidth=1.8)
        for k, y in zip(ks, ys):
            ax.annotate(f"{y:.3f}", (k, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        ax.set_xlabel("K (NUM_PROPOSALS)")
        ax.set_ylabel(title)
        ax.set_xticks(ks)
        ax.grid(True, alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[save] {out_path}")


def parse_args():
    p = argparse.ArgumentParser(description="Bench + plot GaoFen7 K ablation")
    p.add_argument(
        "--ckpt-root",
        default=str(ROOT / "checkpoints" / "gaofen7_k_ablation"),
        help="root containing k1..k6 experiment dirs",
    )
    p.add_argument("--k-list", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    p.add_argument("--out-dir", default=str(ROOT / "study" / "gaofen7_k_ablation"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--skip-bench", action="store_true", help="reuse times from --summary if present")
    p.add_argument("--summary", default="", help="optional existing summary.json to load/merge")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--repeats", type=int, default=20)
    return p.parse_args()


def main():
    args = parse_args()
    ckpt_root = Path(args.ckpt_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    time_fallback = None
    if args.summary and Path(args.summary).is_file():
        prev = json.loads(Path(args.summary).read_text())
        time_fallback = {int(r["K"]): float(r["time_ms"]) for r in prev}

    # Allow --summary alone with --skip-bench to only replot
    if args.skip_bench and args.summary and Path(args.summary).is_file() and not any(
        (ckpt_root / f"k{k}" / "metrics.jsonl").is_file() for k in args.k_list
    ):
        rows = json.loads(Path(args.summary).read_text())
    else:
        rows = collect_summary(
            ckpt_root,
            args.k_list,
            device=args.device,
            skip_bench=args.skip_bench,
            time_fallback=time_fallback,
        )

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[save] {summary_path}")
    for r in rows:
        print(
            f"  K={r['K']}: time={r['time_ms']:.2f}ms  "
            f"EPE={r['epe']:.4f}  D1={r['d1']:.4f}  Bad1={r['bad1']:.4f}"
        )

    plot_k_ablation(rows, out_dir / "k_vs_time_dual_axis.png")
    plot_metric_vs_k(rows, out_dir / "metrics_vs_k.png")
    print(f"Done. Figures in {out_dir}")


if __name__ == "__main__":
    main()
