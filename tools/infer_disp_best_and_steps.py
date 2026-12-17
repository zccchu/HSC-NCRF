#!/usr/bin/env python3
"""Infer disparity maps with best + step checkpoints on four datasets.

For each dataset experiment directory, randomly pick ONE test/val image
(shared across all checkpoints of that dataset), then run inference with
``checkpoint_best.pth`` and every ``step_*.pth``, saving disparity maps as:

  {out_dir}/{dataset}/best/disp_color.png
  {out_dir}/{dataset}/step_010000/disp_color.png
  ...

Also writes ``sample.json``, ``left.png`` (and ``gt_disp.png`` if available)
under each dataset folder.

Examples
--------
# default: 4 best runs found earlier (random one image per dataset)
python tools/infer_disp_best_and_steps.py

# specify dataset + image index
python tools/infer_disp_best_and_steps.py --datasets us3d --image-index 10 --only-best

# specify dataset + left image path (must be in that dataset split)
python tools/infer_disp_best_and_steps.py \\
  --datasets gaofen7 \\
  --image datasets/GaoFen7/test/left/117_block_BW.tiff

# dry-run
python tools/infer_disp_best_and_steps.py --dry-run

# scan all test/val samples with best ckpt, keep top-3 lowest EPE (+ their step results)
python tools/infer_disp_best_and_steps.py --datasets gaofen7 --top-k-epe 3 --cmap turbo --colorbar
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# Default experiment dirs (lowest-EPE run per dataset group).
DEFAULT_EXPS: Dict[str, str] = {
    "gaofen7": "checkpoints/gaofen7_k_ablation/k2",
    "whu": "checkpoints/whu-da2-rwttt114",
    "whu_stereo": "checkpoints/whu-stereo-sea-ncrf2",
    "us3d": "checkpoints/us3d_ablation_a7_tttlr1",
}


def parse_args():
    p = argparse.ArgumentParser(description="Infer disp with best + step weights")
    p.add_argument(
        "--out-dir",
        default=str(ROOT / "study" / "disp_infer"),
        help="root output directory",
    )
    p.add_argument("--seed", type=int, default=0, help="RNG seed for random image sampling")
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_EXPS.keys()),
        choices=list(DEFAULT_EXPS.keys()),
        help="subset of datasets to run",
    )
    p.add_argument(
        "--image-index",
        type=int,
        default=None,
        help="use this dataset index instead of random sampling "
        "(requires a single --datasets entry)",
    )
    p.add_argument(
        "--image",
        default="",
        help="left image path (absolute or relative to repo root); "
        "matched against the dataset split. Requires a single --datasets entry",
    )
    p.add_argument(
        "--split",
        default="",
        help="dataset split override: gaofen7/whu/whu_stereo use train|test; "
        "us3d uses train|val|test. Empty = default eval split",
    )
    p.add_argument(
        "--exp",
        action="append",
        default=[],
        metavar="NAME=DIR",
        help="override experiment dir, e.g. --exp gaofen7=checkpoints/gaofen7-sea-ncrf",
    )
    p.add_argument(
        "--only-best",
        action="store_true",
        help="only run checkpoint_best.pth (skip step_*.pth)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="print plan without loading models / saving",
    )
    p.add_argument(
        "--save-npy",
        action="store_true",
        help="also save raw float disparity as disp.npy",
    )
    p.add_argument(
        "--cmap",
        default="turbo",
        help="matplotlib colormap for disparity colorization "
        "(default: turbo; also common: magma, inferno, jet)",
    )
    p.add_argument(
        "--colorbar",
        action="store_true",
        help="save an extra disp_colorbar.png with colorbar",
    )
    p.add_argument(
        "--no-error",
        action="store_true",
        help="do not save error maps even when GT is available",
    )
    p.add_argument(
        "--top-k-epe",
        type=int,
        default=0,
        help="if >0: infer ALL split samples with best ckpt, keep the K lowest-EPE "
        "samples, then also save step_* results for those samples "
        "(ignores --image / --image-index / random pick)",
    )
    p.add_argument(
        "--min-valid",
        type=int,
        default=1000,
        help="with --top-k-epe, ignore samples with fewer valid GT pixels "
        "(default: 1000; avoids nearly-empty tiles winning the ranking)",
    )
    return p.parse_args()


def resolve_exps(args) -> Dict[str, Path]:
    exps = {k: ROOT / DEFAULT_EXPS[k] for k in args.datasets}
    for item in args.exp:
        if "=" not in item:
            raise ValueError(f"--exp expects NAME=DIR, got {item}")
        name, path = item.split("=", 1)
        name = name.strip()
        if name not in DEFAULT_EXPS:
            raise ValueError(f"unknown dataset name for --exp: {name}")
        if name not in args.datasets:
            continue
        p = Path(path)
        if not p.is_absolute():
            p = ROOT / p
        exps[name] = p
    return exps


def list_checkpoints(exp_dir: Path, only_best: bool) -> List[Tuple[str, Path]]:
    """Return [(tag, path), ...] with best first, then step_* sorted by step."""
    out: List[Tuple[str, Path]] = []
    best = exp_dir / "checkpoint_best.pth"
    if best.is_file():
        out.append(("best", best))
    else:
        raise FileNotFoundError(f"missing {best}")

    if only_best:
        return out

    step_re = re.compile(r"^step_(\d+)\.pth$")
    steps = []
    for p in exp_dir.iterdir():
        m = step_re.match(p.name)
        if m:
            steps.append((int(m.group(1)), p))
    for step, p in sorted(steps, key=lambda x: x[0]):
        out.append((f"step_{step:06d}", p))
    return out


def load_cfg(exp_dir: Path):
    from ncrf.config import get_cfg

    cfg_path = exp_dir / "config.yaml"
    if not cfg_path.is_file():
        raise FileNotFoundError(cfg_path)
    cfg = get_cfg()
    cfg.merge_from_file(str(cfg_path))
    cfg.freeze()
    return cfg


def build_dataset(name: str, cfg, split: Optional[str] = None):
    from ncrf.data import datasets

    if name == "gaofen7":
        root = getattr(cfg.DATASETS, "GAOFEN7_ROOT", "") or "datasets/GaoFen7"
        if not os.path.isabs(root):
            root = str(ROOT / root)
        sp = split or "test"
        return datasets.GaoFen7Stereo(aug_params=None, root=root, split=sp)

    if name == "whu":
        root = cfg.DATASETS.WHU_ROOT or "datasets/WHU_stereo_dataset"
        if not os.path.isabs(root):
            root = str(ROOT / root)
        sp = split or "test"
        return datasets.WHUStereo(aug_params=None, root=root, split=sp)

    if name == "whu_stereo":
        root = cfg.DATASETS.WHU_ROOT or "datasets/WHU_stereo"
        if not os.path.isabs(root):
            root = str(ROOT / root)
        sp = split or "test"
        return datasets.WHUStereo(aug_params=None, root=root, split=sp)

    if name == "us3d":
        root = cfg.DATASETS.US3D_ROOT or "datasets/US3D"
        if not os.path.isabs(root):
            root = str(ROOT / root)
        if split:
            sp = split
        else:
            # match training TEST split when possible
            test_names = list(getattr(cfg.DATASETS, "TEST", []) or [])
            sp = "val"
            for t in test_names:
                if str(t).endswith("_test"):
                    sp = "test"
                    break
                if str(t).endswith("_val"):
                    sp = "val"
                    break
        return datasets.US3D(aug_params=None, root=root, split=sp)

    raise ValueError(f"unknown dataset {name}")


def pick_index(n: int, seed: int, dataset_name: str) -> int:
    # Stable across processes (avoid PYTHONHASHSEED-dependent hash()).
    import hashlib

    digest = hashlib.md5(dataset_name.encode("utf-8")).hexdigest()
    offset = int(digest[:8], 16) % 10007
    rng = np.random.RandomState(seed + offset)
    return int(rng.randint(0, n))


def resolve_image_index(dataset, image_index: Optional[int], image_path: str) -> int:
    """Resolve sample index from --image-index / --image, or raise."""
    n = len(dataset)
    if image_index is not None and image_path:
        raise ValueError("use only one of --image-index and --image")

    if image_index is not None:
        if image_index < 0 or image_index >= n:
            raise IndexError(f"--image-index {image_index} out of range [0, {n})")
        return int(image_index)

    if image_path:
        target = Path(image_path)
        if not target.is_absolute():
            target = (ROOT / target).resolve()
        else:
            target = target.resolve()
        target_s = str(target)
        target_name = target.name

        # 1) exact / resolved path match
        for i, (lf, _rf) in enumerate(dataset.image_list):
            if Path(lf).resolve() == target or lf == target_s or lf == image_path:
                return i
        # 2) basename match (unique)
        hits = [i for i, (lf, _) in enumerate(dataset.image_list) if Path(lf).name == target_name]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise ValueError(
                f"--image basename {target_name} matches {len(hits)} entries; "
                "pass a full unique path"
            )
        # 3) substring match (unique)
        hits = [i for i, (lf, _) in enumerate(dataset.image_list) if target_s in lf or image_path in lf]
        if len(hits) == 1:
            return hits[0]
        raise FileNotFoundError(
            f"--image not found in dataset split: {image_path}\n"
            f"example: {dataset.image_list[0][0]}"
        )

    return -1  # means: caller should random-sample


def to_uint8_rgb(img_chw: torch.Tensor) -> np.ndarray:
    """CHW float/uint tensor -> HWC uint8 RGB."""
    x = img_chw.detach().cpu()
    if x.dtype != torch.uint8:
        x = x.clamp(0, 255).byte()
    arr = x.permute(1, 2, 0).numpy()
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    return arr


def disp_display_range(
    disp: np.ndarray,
    valid: Optional[np.ndarray] = None,
    max_disp_hint: Optional[float] = None,
    min_valid_frac: float = 0.01,
) -> Optional[Tuple[float, float]]:
    """Robust [vmin, vmax] for colorizing disparity (supports signed disp).

    Returns ``None`` if too few valid pixels (caller should fall back).
    """
    x = np.asarray(disp, dtype=np.float32)
    if valid is None:
        valid = np.isfinite(x)
    else:
        valid = np.asarray(valid, dtype=bool) & np.isfinite(x)
    if not valid.any():
        return None
    vals = x[valid]
    # Enough coverage relative to the provided valid mask (not full image).
    if vals.size < 64:
        return None
    if valid.size > 0 and vals.size < min_valid_frac * int(valid.sum()):
        # valid already filtered; keep this soft check only for huge sparse masks
        pass
    vmin = float(np.percentile(vals, 1))
    vmax = float(np.percentile(vals, 99))
    if max_disp_hint is not None and max_disp_hint > 0:
        hint = float(max_disp_hint)
        vmin = max(vmin, -hint)
        vmax = min(vmax, hint)
    if vmax <= vmin:
        vmax = vmin + 1e-3
    # Ensure a readable span for near-constant maps.
    if (vmax - vmin) < 1e-3:
        mid = 0.5 * (vmin + vmax)
        vmin, vmax = mid - 5e-4, mid + 5e-4
    return vmin, vmax


def shared_disp_display_range(
    gt: Optional[np.ndarray],
    gt_valid: Optional[np.ndarray],
    preds: List[np.ndarray],
    max_disp_hint: Optional[float] = None,
) -> Tuple[float, float]:
    """One shared color scale for GT and all predictions."""
    parts: List[np.ndarray] = []
    if gt is not None and gt_valid is not None and np.asarray(gt_valid).any():
        gmask = np.asarray(gt_valid, dtype=bool) & np.isfinite(gt)
        parts.append(np.asarray(gt, dtype=np.float32)[gmask])
        for pred in preds:
            p = np.asarray(pred, dtype=np.float32)
            parts.append(p[gmask & np.isfinite(p)])
    else:
        for pred in preds:
            p = np.asarray(pred, dtype=np.float32)
            parts.append(p[np.isfinite(p)])
    if not parts:
        hint = float(max_disp_hint) if max_disp_hint and max_disp_hint > 0 else 1.0
        return 0.0, hint
    stacked = np.concatenate([p.ravel() for p in parts if p.size > 0], axis=0)
    rng = disp_display_range(stacked, max_disp_hint=max_disp_hint)
    if rng is None:
        hint = float(max_disp_hint) if max_disp_hint and max_disp_hint > 0 else 1.0
        return 0.0, hint
    return rng


def save_color_disp(
    path: Path,
    disp: np.ndarray,
    vmin: float,
    vmax: float,
    cmap: str = "turbo",
    valid: Optional[np.ndarray] = None,
    with_colorbar: bool = False,
):
    """Save disparity with a continuous colormap (default: turbo)."""
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.asarray(disp, dtype=np.float32).copy()
    if valid is None:
        valid = np.isfinite(x)
    else:
        valid = np.asarray(valid, dtype=bool) & np.isfinite(x)

    # Keep signed disparities; invalid -> NaN (dark/transparent background).
    vis = np.where(valid, x, np.nan)

    plt.imsave(str(path), vis, vmin=vmin, vmax=vmax, cmap=cmap)

    if with_colorbar:
        fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=160)
        im = ax.imshow(vis, vmin=vmin, vmax=vmax, cmap=cmap, interpolation="nearest")
        ax.set_axis_off()
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("disparity (px)")
        fig.tight_layout()
        bar_path = path.with_name(path.stem + "_colorbar.png")
        fig.savefig(bar_path, bbox_inches="tight", facecolor="white")
        plt.close(fig)


def eval_disp_bounds(cfg) -> Tuple[float, float]:
    """Return (min_disp, max_disp) used for valid GT evaluation."""
    try:
        dmin = float(cfg.TEST.EVAL_MIN_DISP[0])
    except Exception:
        dmin = 0.0
    try:
        dmax = float(cfg.TEST.EVAL_MAX_DISP[0])
    except Exception:
        dmax = float("inf")
    if dmax < 0:  # some configs use -max to mean unbounded upper
        dmax = abs(dmax) if abs(dmax) > 0 else float("inf")
    return dmin, dmax


def save_error_maps(
    tag_dir: Path,
    pred: np.ndarray,
    gt: np.ndarray,
    valid: np.ndarray,
    abs_thres: float = 3.0,
    rel_thres: float = 0.05,
    with_colorbar: bool = False,
) -> dict:
    """Save KITTI-style + absolute error visualizations. Return error stats."""
    import matplotlib.pyplot as plt
    from ncrf.utils.visualization import gen_error_colormap

    tag_dir.mkdir(parents=True, exist_ok=True)
    pred = np.asarray(pred, dtype=np.float32)
    gt = np.asarray(gt, dtype=np.float32)
    mask = np.asarray(valid, dtype=bool) & np.isfinite(gt) & np.isfinite(pred)

    abs_err = np.abs(pred - gt)
    abs_err_vis = abs_err.copy()
    abs_err_vis[~mask] = np.nan

    stats = {
        "n_valid": int(mask.sum()),
        "epe": float(abs_err[mask].mean()) if mask.any() else None,
        "bad1": float((abs_err[mask] > 1.0).mean() * 100.0) if mask.any() else None,
        "bad3": float((abs_err[mask] > 3.0).mean() * 100.0) if mask.any() else None,
    }

    # 1) continuous absolute error (turbo/hot)
    emax = float(np.percentile(abs_err[mask], 95)) if mask.any() else abs_thres
    emax = max(emax, 1e-3)
    plt.imsave(str(tag_dir / "error_abs.png"), abs_err_vis, vmin=0.0, vmax=emax, cmap="turbo")
    if with_colorbar:
        fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=160)
        im = ax.imshow(abs_err_vis, vmin=0.0, vmax=emax, cmap="turbo", interpolation="nearest")
        ax.set_axis_off()
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("|pred - gt| (px)")
        fig.tight_layout()
        fig.savefig(tag_dir / "error_abs_colorbar.png", bbox_inches="tight", facecolor="white")
        plt.close(fig)

    # 2) KITTI-style normalized error map (common in stereo papers)
    # error_norm = min(|e|/abs_thres, (|e|/gt)/rel_thres)
    error_norm = np.zeros_like(abs_err, dtype=np.float32)
    if mask.any():
        error_norm[mask] = np.minimum(
            abs_err[mask] / abs_thres,
            (abs_err[mask] / np.maximum(gt[mask], 1e-6)) / rel_thres,
        )
    cols = gen_error_colormap()
    error_image = np.zeros(pred.shape + (3,), dtype=np.float32)
    for i in range(cols.shape[0]):
        sel = (error_norm >= cols[i][0]) & (error_norm < cols[i][1])
        error_image[sel] = cols[i, 2:]
    error_image[~mask] = 0.0
    # legend strip
    for i in range(cols.shape[0]):
        distance = 20
        error_image[:10, i * distance : (i + 1) * distance, :] = cols[i, 2:]
    plt.imsave(str(tag_dir / "error_kitti.png"), error_image.astype(np.uint8))
    np.save(tag_dir / "error_abs.npy", abs_err.astype(np.float32))
    return stats


def load_model(cfg, ckpt_path: Path, device: str):
    from ncrf.models import build_model

    model = build_model(cfg)[0].to(device)
    ckpt = torch.load(str(ckpt_path), map_location=device)
    weights = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(weights, strict=bool(cfg.SOLVER.STRICT_RESUME))
    model.eval()
    return model


@torch.no_grad()
def infer_one(model, sample: dict, device: str) -> np.ndarray:
    inp = {
        "img1": sample["img1"][None].to(device, non_blocking=True),
        "img2": sample["img2"][None].to(device, non_blocking=True),
    }
    out = model(inp)
    disp = out["disp"][0].detach().float().cpu().numpy()
    return disp


def max_disp_from_cfg(cfg) -> float:
    md = getattr(cfg.DPN, "MAX_DISP", None)
    if md is None:
        md = getattr(cfg.SOLVER, "MAX_DISP", 64)
    try:
        return float(md)
    except Exception:
        return 64.0


def run_dataset(
    name: str,
    exp_dir: Path,
    out_root: Path,
    seed: int,
    device: str,
    only_best: bool,
    dry_run: bool,
    save_npy: bool,
    image_index: Optional[int] = None,
    image_path: str = "",
    cmap: str = "turbo",
    with_colorbar: bool = False,
    save_error: bool = True,
    split: str = "",
):
    print(f"\n==== {name}  exp={exp_dir} ====")
    if not exp_dir.is_dir():
        raise FileNotFoundError(exp_dir)

    ckpts = list_checkpoints(exp_dir, only_best=only_best)
    cfg = load_cfg(exp_dir)
    dataset = build_dataset(name, cfg, split=split or None)
    if len(dataset) == 0:
        raise RuntimeError(f"empty dataset for {name}")

    resolved = resolve_image_index(dataset, image_index, image_path)
    if resolved >= 0:
        idx = resolved
        pick_mode = "image-index" if image_index is not None else "image"
    else:
        idx = pick_index(len(dataset), seed=seed, dataset_name=name)
        pick_mode = "random"
    sample = dataset[idx]
    left_path = dataset.image_list[idx][0]
    right_path = dataset.image_list[idx][1]
    stem = Path(left_path).stem

    ds_out = out_root / name
    ds_out.mkdir(parents=True, exist_ok=True)

    meta = {
        "dataset": name,
        "exp_dir": str(exp_dir),
        "index": idx,
        "n_images": len(dataset),
        "seed": seed,
        "pick_mode": pick_mode,
        "left": left_path,
        "right": right_path,
        "stem": stem,
        "cmap": cmap,
        "save_error": save_error,
        "checkpoints": [{"tag": t, "path": str(p)} for t, p in ckpts],
    }
    (ds_out / "sample.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[sample] idx={idx}/{len(dataset)}  left={left_path}")
    print(f"[ckpts ] {[t for t, _ in ckpts]}")
    print(f"[cmap  ] {cmap}")

    if dry_run:
        return

    # save reference left / gt once
    from PIL import Image

    left_rgb = to_uint8_rgb(sample["img1"])
    Image.fromarray(left_rgb).save(ds_out / "left.png")

    max_disp_hint = max_disp_from_cfg(cfg)
    dmin, dmax = eval_disp_bounds(cfg)
    gt, gt_valid = gt_valid_from_sample(sample, dmin, dmax)

    preds = []
    for tag, ckpt_path in ckpts:
        print(f"  -> {tag}: {ckpt_path.name}")
        model = load_model(cfg, ckpt_path, device)
        try:
            disp = infer_one(model, sample, device)
        finally:
            del model
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        preds.append((tag, ckpt_path, disp))

    # Shared color scale for GT and all preds (supports signed disparity).
    vmin, vmax = shared_disp_display_range(
        gt, gt_valid, [p[2] for p in preds], max_disp_hint=max_disp_hint
    )

    print(f"[scale ] vmin={vmin:.3f}  vmax={vmax:.3f}  cmap={cmap}")
    meta["vmin"] = vmin
    meta["vmax"] = vmax
    (ds_out / "sample.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if gt is not None:
        save_color_disp(
            ds_out / "gt_disp.png",
            gt,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            valid=gt_valid,
            with_colorbar=with_colorbar,
        )

    for tag, ckpt_path, disp in preds:
        tag_dir = ds_out / tag
        tag_dir.mkdir(parents=True, exist_ok=True)
        save_color_disp(
            tag_dir / "disp_color.png",
            disp,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            with_colorbar=with_colorbar,
        )
        if save_npy:
            np.save(tag_dir / "disp.npy", disp.astype(np.float32))

        err_stats = None
        if save_error and gt is not None and gt_valid is not None and gt_valid.any():
            err_stats = save_error_maps(
                tag_dir,
                pred=disp,
                gt=gt,
                valid=gt_valid,
                with_colorbar=with_colorbar,
            )
            print(
                f"     error[{tag}]: EPE={err_stats['epe']:.4f}  "
                f"Bad1={err_stats['bad1']:.2f}%  Bad3={err_stats['bad3']:.2f}%  "
                f"n_valid={err_stats['n_valid']}"
            )
        elif save_error and (gt is None or gt_valid is None or not gt_valid.any()):
            print(f"     error[{tag}]: skipped (no valid GT)")

        meta_out = {
            "tag": tag,
            "ckpt": str(ckpt_path),
            "cmap": cmap,
            "vmin": vmin,
            "vmax": vmax,
            "disp_min": float(np.min(disp)),
            "disp_max": float(np.max(disp)),
            "disp_mean": float(np.mean(disp)),
            "shape": list(disp.shape),
        }
        if err_stats is not None:
            meta_out["error"] = err_stats
        (tag_dir / "meta.json").write_text(
            json.dumps(meta_out, indent=2) + "\n",
            encoding="utf-8",
        )


def sample_epe_stats(
    pred: np.ndarray,
    gt: np.ndarray,
    valid: np.ndarray,
) -> Optional[dict]:
    mask = np.asarray(valid, dtype=bool) & np.isfinite(gt) & np.isfinite(pred)
    n = int(mask.sum())
    if n == 0:
        return None
    err = np.abs(pred.astype(np.float32) - gt.astype(np.float32))[mask]
    return {
        "n_valid": n,
        "epe": float(err.mean()),
        "bad1": float((err > 1.0).mean() * 100.0),
        "bad3": float((err > 3.0).mean() * 100.0),
    }


def gt_valid_from_sample(sample: dict, dmin: float, dmax: float) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    if "disp" not in sample:
        return None, None
    gt = sample["disp"].detach().cpu().numpy()
    if "valid" in sample:
        base = sample["valid"].detach().cpu().numpy().astype(bool)
    else:
        # Signed datasets (e.g. US3D) use dmin < 0; do not force gt > 0.
        base = np.isfinite(gt) if dmin < 0 else (gt > 0)
    valid = base & (gt > dmin) & (gt < dmax) & np.isfinite(gt)
    return gt, valid


@torch.no_grad()
def rank_indices_by_best_epe(
    dataset,
    model,
    device: str,
    dmin: float,
    dmax: float,
    min_valid: int,
) -> List[dict]:
    """Infer all samples with ``model`` (best ckpt) and return ranking rows."""
    rows: List[dict] = []
    n = len(dataset)
    log_every = max(1, n // 20)
    for i in range(n):
        sample = dataset[i]
        gt, valid = gt_valid_from_sample(sample, dmin, dmax)
        left = dataset.image_list[i][0]
        if gt is None or valid is None or int(valid.sum()) < min_valid:
            rows.append(
                {
                    "index": i,
                    "left": left,
                    "n_valid": int(valid.sum()) if valid is not None else 0,
                    "epe": None,
                    "bad1": None,
                    "bad3": None,
                    "skipped": True,
                    "reason": "insufficient_valid_gt",
                }
            )
            continue
        pred = infer_one(model, sample, device)
        stats = sample_epe_stats(pred, gt, valid)
        if stats is None:
            rows.append(
                {
                    "index": i,
                    "left": left,
                    "n_valid": 0,
                    "epe": None,
                    "bad1": None,
                    "bad3": None,
                    "skipped": True,
                    "reason": "no_stats",
                }
            )
            continue
        rows.append(
            {
                "index": i,
                "left": left,
                "n_valid": stats["n_valid"],
                "epe": stats["epe"],
                "bad1": stats["bad1"],
                "bad3": stats["bad3"],
                "skipped": False,
            }
        )
        if (i + 1) % log_every == 0 or (i + 1) == n:
            print(f"  [scan] {i+1}/{n}  last_epe={stats['epe']:.4f}  n_valid={stats['n_valid']}")
    return rows


def save_sample_all_ckpts(
    *,
    name: str,
    dataset,
    idx: int,
    ckpts: List[Tuple[str, Path]],
    cfg,
    out_dir: Path,
    device: str,
    cmap: str,
    with_colorbar: bool,
    save_npy: bool,
    save_error: bool,
    extra_meta: Optional[dict] = None,
):
    """Run best+step inference on one sample and save under ``out_dir``."""
    from PIL import Image

    sample = dataset[idx]
    left_path = dataset.image_list[idx][0]
    right_path = dataset.image_list[idx][1]
    stem = Path(left_path).stem
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "dataset": name,
        "index": idx,
        "left": left_path,
        "right": right_path,
        "stem": stem,
        "cmap": cmap,
        "save_error": save_error,
        "checkpoints": [{"tag": t, "path": str(p)} for t, p in ckpts],
    }
    if extra_meta:
        meta.update(extra_meta)

    left_rgb = to_uint8_rgb(sample["img1"])
    Image.fromarray(left_rgb).save(out_dir / "left.png")

    max_disp_hint = max_disp_from_cfg(cfg)
    dmin, dmax = eval_disp_bounds(cfg)
    gt, gt_valid = gt_valid_from_sample(sample, dmin, dmax)

    preds = []
    for tag, ckpt_path in ckpts:
        print(f"  -> {tag}: {ckpt_path.name}")
        model = load_model(cfg, ckpt_path, device)
        try:
            disp = infer_one(model, sample, device)
        finally:
            del model
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        preds.append((tag, ckpt_path, disp))

    vmin, vmax = shared_disp_display_range(
        gt, gt_valid, [p[2] for p in preds], max_disp_hint=max_disp_hint
    )

    meta["vmin"] = vmin
    meta["vmax"] = vmax
    (out_dir / "sample.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[scale ] vmin={vmin:.3f}  vmax={vmax:.3f}  cmap={cmap}")

    if gt is not None:
        save_color_disp(
            out_dir / "gt_disp.png",
            gt,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            valid=gt_valid,
            with_colorbar=with_colorbar,
        )

    for tag, ckpt_path, disp in preds:
        tag_dir = out_dir / tag
        tag_dir.mkdir(parents=True, exist_ok=True)
        save_color_disp(
            tag_dir / "disp_color.png",
            disp,
            vmin=vmin,
            vmax=vmax,
            cmap=cmap,
            with_colorbar=with_colorbar,
        )
        if save_npy:
            np.save(tag_dir / "disp.npy", disp.astype(np.float32))

        err_stats = None
        if save_error and gt is not None and gt_valid is not None and gt_valid.any():
            err_stats = save_error_maps(
                tag_dir,
                pred=disp,
                gt=gt,
                valid=gt_valid,
                with_colorbar=with_colorbar,
            )
            print(
                f"     error[{tag}]: EPE={err_stats['epe']:.4f}  "
                f"Bad1={err_stats['bad1']:.2f}%  Bad3={err_stats['bad3']:.2f}%  "
                f"n_valid={err_stats['n_valid']}"
            )

        meta_out = {
            "tag": tag,
            "ckpt": str(ckpt_path),
            "cmap": cmap,
            "vmin": vmin,
            "vmax": vmax,
            "disp_min": float(np.min(disp)),
            "disp_max": float(np.max(disp)),
            "disp_mean": float(np.mean(disp)),
            "shape": list(disp.shape),
        }
        if err_stats is not None:
            meta_out["error"] = err_stats
        (tag_dir / "meta.json").write_text(json.dumps(meta_out, indent=2) + "\n", encoding="utf-8")


def run_dataset_top_k_epe(
    name: str,
    exp_dir: Path,
    out_root: Path,
    device: str,
    only_best: bool,
    dry_run: bool,
    save_npy: bool,
    cmap: str,
    with_colorbar: bool,
    save_error: bool,
    split: str,
    top_k: int,
    min_valid: int,
):
    print(f"\n==== {name}  TOP-{top_k} by best-EPE  exp={exp_dir} ====")
    if not exp_dir.is_dir():
        raise FileNotFoundError(exp_dir)
    if top_k <= 0:
        raise ValueError("--top-k-epe must be > 0")

    ckpts = list_checkpoints(exp_dir, only_best=only_best)
    cfg = load_cfg(exp_dir)
    dataset = build_dataset(name, cfg, split=split or None)
    if len(dataset) == 0:
        raise RuntimeError(f"empty dataset for {name}")

    dmin, dmax = eval_disp_bounds(cfg)
    ds_out = out_root / name
    ds_out.mkdir(parents=True, exist_ok=True)

    print(f"[info] scanning {len(dataset)} samples with best ckpt "
          f"(min_valid={min_valid}, split={split or 'default'})")
    if dry_run:
        print(f"[dry-run] would scan all samples then save top-{top_k}")
        print(f"[ckpts ] {[t for t, _ in ckpts]}")
        return

    best_tag, best_path = ckpts[0]
    if best_tag != "best":
        # list_checkpoints always puts best first; keep robust
        best_path = exp_dir / "checkpoint_best.pth"
    model = load_model(cfg, best_path, device)
    try:
        rows = rank_indices_by_best_epe(
            dataset, model, device, dmin=dmin, dmax=dmax, min_valid=min_valid
        )
    finally:
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    ranked = [r for r in rows if not r.get("skipped") and r.get("epe") is not None]
    ranked.sort(key=lambda r: r["epe"])
    top = ranked[:top_k]

    ranking = {
        "dataset": name,
        "exp_dir": str(exp_dir),
        "split": split or "default",
        "min_valid": min_valid,
        "n_total": len(rows),
        "n_ranked": len(ranked),
        "top_k": top_k,
        "top": top,
        "all": rows,
    }
    (ds_out / "ranking.json").write_text(
        json.dumps(ranking, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    if not top:
        print("[warn] no valid samples passed min_valid; nothing to save")
        return

    print(f"[top-{top_k}]")
    for rank, r in enumerate(top, 1):
        print(f"  #{rank} idx={r['index']}  EPE={r['epe']:.4f}  "
              f"Bad1={r['bad1']:.2f}%  n_valid={r['n_valid']}  left={r['left']}")

    for rank, r in enumerate(top, 1):
        idx = int(r["index"])
        epe = float(r["epe"])
        sub = ds_out / f"top{rank}_epe{epe:.4f}_idx{idx:04d}"
        print(f"\n[save] {sub.relative_to(out_root)}")
        save_sample_all_ckpts(
            name=name,
            dataset=dataset,
            idx=idx,
            ckpts=ckpts,
            cfg=cfg,
            out_dir=sub,
            device=device,
            cmap=cmap,
            with_colorbar=with_colorbar,
            save_npy=save_npy,
            save_error=save_error,
            extra_meta={
                "rank": rank,
                "best_epe": epe,
                "best_bad1": r.get("bad1"),
                "best_bad3": r.get("bad3"),
                "n_valid": r.get("n_valid"),
                "pick_mode": "top-k-epe",
            },
        )


def main():
    args = parse_args()
    os.chdir(ROOT)

    if args.top_k_epe > 0 and (args.image_index is not None or args.image):
        raise ValueError("--top-k-epe cannot be combined with --image / --image-index")

    if (args.image_index is not None or args.image) and len(args.datasets) != 1:
        raise ValueError(
            "--image / --image-index requires exactly one dataset, e.g. --datasets us3d"
        )

    exps = resolve_exps(args)
    out_root = Path(args.out_dir)
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)

    if (
        not args.dry_run
        and args.device.startswith("cuda")
        and not torch.cuda.is_available()
    ):
        raise RuntimeError("CUDA requested but not available")

    print(f"[info] ROOT={ROOT}")
    print(f"[info] out={out_root}  seed={args.seed}  device={args.device}")
    if args.top_k_epe > 0:
        print(f"[info] top-k-epe={args.top_k_epe}  min_valid={args.min_valid}")
    if args.image_index is not None:
        print(f"[info] image-index={args.image_index}")
    if args.image:
        print(f"[info] image={args.image}")
    # Auto-infer split from image path when --split omitted.
    if not args.split and args.image:
        p = args.image.replace("\\", "/").lower()
        if "/train/" in p:
            args.split = "train"
        elif "/test/" in p:
            args.split = "test"
        elif "/val/" in p:
            args.split = "val"
    if args.split:
        print(f"[info] split={args.split}")
    print(f"[info] cmap={args.cmap}")
    for name, exp in exps.items():
        print(f"[info] {name}: {exp}")

    for name, exp_dir in exps.items():
        if args.top_k_epe > 0:
            run_dataset_top_k_epe(
                name=name,
                exp_dir=exp_dir,
                out_root=out_root,
                device=args.device,
                only_best=args.only_best,
                dry_run=args.dry_run,
                save_npy=args.save_npy,
                cmap=args.cmap,
                with_colorbar=args.colorbar,
                save_error=not args.no_error,
                split=args.split,
                top_k=args.top_k_epe,
                min_valid=args.min_valid,
            )
        else:
            run_dataset(
                name=name,
                exp_dir=exp_dir,
                out_root=out_root,
                seed=args.seed,
                device=args.device,
                only_best=args.only_best,
                dry_run=args.dry_run,
                save_npy=args.save_npy,
                image_index=args.image_index,
                image_path=args.image,
                cmap=args.cmap,
                with_colorbar=args.colorbar,
                save_error=not args.no_error,
                split=args.split,
            )

    print(f"\n[done] outputs under {out_root}")


if __name__ == "__main__":
    main()
