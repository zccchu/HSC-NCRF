#!/usr/bin/env python3
"""
将 US3D 一对立体影像（*_LEFT_RGB.tif / *_RIGHT_RGB.tif）转为常见 RGB 位图（PNG/JPEG）。

Dataset 布局参考：datasets/US3D/<train|val|test>/img/*_{LEFT|RIGHT}_RGB.tif

依赖：Pillow、numpy（与 NMRF 工程一致）。

示例：
  python tools/us3d_tif_to_rgb.py \\
    --left datasets/US3D/train/img/JAX_203_025_011_LEFT_RGB.tif \\
    --right datasets/US3D/train/img/JAX_203_025_011_RIGHT_RGB.tif

  python tools/us3d_tif_to_rgb.py \\
    --sample-id JAX_203_025_011 \\
    --root datasets/US3D/train

默认输出目录：与本脚本同目录下的 ``us3d_rgb_export/``（不依赖你在哪个目录执行命令）。
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
from PIL import Image

# 固定默认落在 tools/us3d_rgb_export，避免「当前目录」不同导致找不到输出
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_OUTPUT_DIR = os.path.join(_SCRIPT_DIR, "us3d_rgb_export")


def _pil_open_first_frame(path: str) -> Image.Image:
    im = Image.open(path)
    if getattr(im, "n_frames", 1) > 1:
        im.seek(0)
    return im


def _to_uint8_rgb(im: Image.Image) -> np.ndarray:
    """返回 HWC uint8 RGB numpy，便于 imwrite。"""
    mode = im.mode
    if mode in ("RGB", "RGBA"):
        rgb = im.convert("RGB")
        arr = np.asarray(rgb)
        if arr.dtype == np.uint8:
            return arr
        # 少数情况下 PIL 会以较高位深载入后再转；统一压到 uint8
        arr = arr.astype(np.float32)
        if arr.max() <= 1.0:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        return arr

    arr = np.asarray(im)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.dtype == np.uint16:
        # 常见 16-bit RGB：与 OpenCV/iPhone 类似，用 /257 映射到 8-bit
        arr = (arr.astype(np.float32) / 257.0).clip(0, 255).astype(np.uint8)
    elif arr.dtype in (np.float32, np.float64):
        a = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        if a.max() <= 1.0:
            a = (a * 255.0).clip(0, 255)
        elif a.max() <= 255.0:
            a = a.clip(0, 255)
        else:
            # 按通道缩放到 0–255
            lo, hi = float(a.min()), float(a.max())
            if hi > lo:
                a = (a - lo) / (hi - lo) * 255.0
            else:
                a = np.zeros_like(a)
        arr = a.astype(np.uint8)
    elif arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        hi = float(arr.max()) if arr.size else 255.0
        if hi > 255:
            arr = (arr / hi * 255.0).clip(0, 255)
        arr = arr.astype(np.uint8)

    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[-1] == 4:
        arr = arr[..., :3]
    if arr.shape[-1] != 3:
        raise ValueError(f"无法整理为 RGB，数组形状={arr.shape}, dtype={arr.dtype}")
    return arr


def convert_one(tif_path: str, out_path: str, fmt: str, jpeg_quality: int) -> None:
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    im = _pil_open_first_frame(tif_path)
    rgb = _to_uint8_rgb(im)
    pil_out = Image.fromarray(rgb, mode="RGB")
    if fmt == "png":
        pil_out.save(out_path, format="PNG")
    else:
        pil_out.save(out_path, format="JPEG", quality=jpeg_quality, subsampling=0)


def main() -> int:
    p = argparse.ArgumentParser(description="US3D TIF 立体对 -> RGB PNG/JPEG")
    p.add_argument("--left", type=str, default="", help="左图 *_LEFT_RGB.tif 路径")
    p.add_argument("--right", type=str, default="", help="右图 *_RIGHT_RGB.tif 路径")
    p.add_argument(
        "--sample-id",
        type=str,
        default="",
        help="样本前缀（不含 _LEFT_RGB.tif），需配合 --root",
    )
    p.add_argument(
        "--root",
        type=str,
        default="",
        help="US3D split 根目录，例如 datasets/US3D/train（其下应有 img/）",
    )
    p.add_argument(
        "--output-dir",
        type=str,
        default=_DEFAULT_OUTPUT_DIR,
        help=f"输出目录（默认：{_DEFAULT_OUTPUT_DIR}）",
    )
    p.add_argument("--format", choices=("png", "jpg", "jpeg"), default="png")
    p.add_argument("--jpeg-quality", type=int, default=95)

    args = p.parse_args()
    fmt = "jpg" if args.format == "jpeg" else args.format
    ext = ".png" if fmt == "png" else ".jpg"

    if args.sample_id and args.root:
        img_dir = os.path.join(args.root, "img")
        sid = args.sample_id
        left = os.path.join(img_dir, f"{sid}_LEFT_RGB.tif")
        right = os.path.join(img_dir, f"{sid}_RIGHT_RGB.tif")
    elif args.left and args.right:
        left, right = args.left, args.right
        sid = os.path.basename(left).replace("_LEFT_RGB.tif", "").replace("_LEFT_RGB.TIF", "")
    else:
        print(
            "请指定 (--left 与 --right) 或 (--sample-id 与 --root)。",
            file=sys.stderr,
        )
        return 1

    if not os.path.isfile(left):
        print(f"找不到左图: {left}", file=sys.stderr)
        return 1
    if not os.path.isfile(right):
        print(f"找不到右图: {right}", file=sys.stderr)
        return 1

    out_dir = os.path.abspath(args.output_dir)
    out_left = os.path.join(out_dir, f"{sid}_left_rgb{ext}")
    out_right = os.path.join(out_dir, f"{sid}_right_rgb{ext}")

    convert_one(left, out_left, fmt, args.jpeg_quality)
    convert_one(right, out_right, fmt, args.jpeg_quality)

    print(f"已写入（绝对路径）:\n  {out_left}\n  {out_right}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
