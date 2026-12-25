#!/usr/bin/env python3
"""
ReelEngine — Graphics & 2.5D Asset Pipeline (engine/graphics_25d.py)

Capabilities:
  1. Generates 9:16 cinematic background plates via `gemini-api image`
     (gemini-nano-banana-2.1).
  2. Generates isolated foreground hero objects on pure chroma-key green
     (#00FF00) via `gemini-api image`, then extracts a crisp RGBA transparent
     cutout using NumPy HSV/RGB chroma keying + border flood-fill + green-spill
     suppression + alpha edge feathering.
  3. Synthesizes an edge-aware grayscale depth map (`depth.png`) for 2.5D
     parallax and WebGL UV-displacement camera push-ins.
  4. Produces a layered 2.5D manifest (`layers_25d.json`) ready for the
     deterministic stage compositor (background plate -> midground typography/
     HUD -> RGBA foreground cutout).
"""

from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from master_clock import run_cmd


def synthesize_local_bg_plate(out_path: Path, width: int = 1080, height: int = 1920) -> Path:
    """High-contrast moody obsidian studio backdrop fallback with volumetric amber/cyan beams."""
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = xx / width
    ny = yy / height

    # Deep obsidian radial base
    base_r = 9.0 + 16.0 * np.exp(-((nx - 0.5) ** 2 / 0.22 + (ny - 0.35) ** 2 / 0.16))
    base_g = 12.0 + 22.0 * np.exp(-((nx - 0.5) ** 2 / 0.22 + (ny - 0.35) ** 2 / 0.16))
    base_b = 19.0 + 38.0 * np.exp(-((nx - 0.5) ** 2 / 0.24 + (ny - 0.35) ** 2 / 0.18))

    # Diagonal volumetric warm amber beam from upper-right
    beam1_d = np.abs((nx - 0.85) * 0.85 + (ny - 0.12) * 0.52)
    beam1 = np.exp(-(beam1_d ** 2) / 0.018) * np.clip(1.15 - ny * 0.85, 0.0, 1.0)
    base_r += beam1 * 125.0
    base_g += beam1 * 68.0
    base_b += beam1 * 14.0

    # Counter volumetric electric cyan beam from lower-left
    beam2_d = np.abs((nx - 0.14) * 0.82 - (ny - 0.72) * 0.57)
    beam2 = np.exp(-(beam2_d ** 2) / 0.024) * np.clip(ny * 0.95, 0.0, 1.0)
    base_r += beam2 * 18.0
    base_g += beam2 * 96.0
    base_b += beam2 * 148.0

    # Subtle architectural dark floor horizon glow at lower third
    horizon = np.exp(-((ny - 0.78) ** 2) / 0.008) * np.exp(-((nx - 0.5) ** 2) / 0.28)
    base_r += horizon * 40.0
    base_g += horizon * 58.0
    base_b += horizon * 84.0

    rgb = np.stack([base_r, base_g, base_b], axis=2)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")

    # Subtle studio perspective grid & soft bokeh discs
    overlay = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    vanish_x, vanish_y = width // 2, int(height * 0.74)
    for gx in range(-6, 7):
        draw.line([(vanish_x + gx * 42, vanish_y), (vanish_x + gx * 360, height)], fill=(148, 163, 184, 24), width=2)
    for gy in [0.76, 0.80, 0.85, 0.91, 0.98]:
        y_px = int(height * gy)
        draw.line([(0, y_px), (width, y_px)], fill=(148, 163, 184, 22), width=2)

    for bx, by, br, col in [
        (210, 480, 90, (56, 189, 248, 22)),
        (880, 620, 120, (245, 158, 11, 24)),
        (780, 1320, 140, (56, 189, 248, 20)),
        (240, 1240, 110, (245, 158, 11, 18)),
    ]:
        draw.ellipse([bx - br, by - br, bx + br, by + br], fill=col)

    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=6))
    composed = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    composed.save(out_path)
    return out_path


def synthesize_local_chroma_hero(out_path: Path, size: int = 1024) -> Path:
    """
    Render a crisp, 2x supersampled metallic cinema lens + glowing optical prism
    on pure #00FF00 chroma green so the real chroma-key + despill + depth extractor
    runs end-to-end even when image APIs are offline/unauthenticated.
    """
    s = size * 2
    img = Image.new("RGB", (s, s), (0, 255, 0))
    draw = ImageDraw.Draw(img, "RGBA")
    cx, cy = s // 2, s // 2

    # Outer precision cinema lens barrel (matte obsidian + titanium knurling)
    rings = [
        (680, (14, 18, 27, 255), (56, 189, 248, 210), 10),
        (615, (22, 29, 43, 255), (245, 158, 11, 190), 8),
        (540, (12, 16, 24, 255), (148, 163, 184, 140), 5),
        (455, (18, 24, 38, 255), (56, 189, 248, 175), 6),
    ]
    for rad, fill, outline, lw in rings:
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=fill, outline=outline, width=lw)

    # Radial knurled focus grip ticks around outer barrel
    for deg in range(0, 360, 6):
        ang = np.deg2rad(deg)
        x0 = cx + int(624 * np.cos(ang))
        y0 = cy + int(624 * np.sin(ang))
        x1 = cx + int(666 * np.cos(ang))
        y1 = cy + int(666 * np.sin(ang))
        col = (251, 191, 36, 170) if deg % 30 == 0 else (148, 163, 184, 110)
        draw.line([(x0, y0), (x1, y1)], fill=col, width=7 if deg % 30 == 0 else 4)

    # Deep multi-coated optical glass interior
    draw.ellipse([cx - 390, cy - 390, cx + 390, cy + 390], fill=(7, 13, 26, 255), outline=(56, 189, 248, 220), width=6)
    draw.ellipse([cx - 310, cy - 310, cx + 310, cy + 310], fill=(11, 24, 48, 255), outline=(245, 158, 11, 160), width=4)
    draw.ellipse([cx - 210, cy - 210, cx + 210, cy + 210], fill=(5, 10, 22, 255))

    # Glowing glass optical prism triangle floating inside/across aperture
    p_top = (cx, cy - 295)
    p_bl = (cx - 265, cy + 195)
    p_br = (cx + 265, cy + 195)
    p_mid = (cx + 12, cy + 32)
    draw.polygon([p_top, p_bl, p_mid], fill=(56, 189, 248, 165))
    draw.polygon([p_top, p_br, p_mid], fill=(245, 158, 11, 175))
    draw.polygon([p_bl, p_br, p_mid], fill=(15, 23, 42, 210))
    draw.polygon([p_top, p_bl, p_br], outline=(248, 250, 252, 235), width=10)
    draw.line([p_top, p_mid], fill=(255, 255, 255, 200), width=6)
    draw.line([p_bl, p_mid], fill=(56, 189, 248, 220), width=6)
    draw.line([p_br, p_mid], fill=(251, 191, 36, 220), width=6)

    # Anamorphic cyan/amber specular lens flare streak across glass
    draw.rounded_rectangle([cx - 490, cy - 22, cx + 490, cy + 22], radius=22, fill=(56, 189, 248, 72))
    draw.rounded_rectangle([cx - 340, cy - 8, cx + 340, cy + 8], radius=8, fill=(224, 242, 254, 175))
    draw.ellipse([cx - 180, cy - 260, cx - 60, cy - 170], fill=(255, 255, 255, 85))
    draw.ellipse([cx + 95, cy + 105, cx + 225, cy + 195], fill=(245, 158, 11, 95))

    final = img.resize((size, size), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    final.save(out_path)
    return out_path


def generate_gemini_image(
    prompt: str,
    out_path: Path,
    aspect_ratio: str = "9:16",
    image_size: str = "1K",
    mime_type: str = "image/png",
    model: str | None = None,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "gemini-api", "image", prompt,
        "--aspect-ratio", aspect_ratio,
        "--image-size", image_size,
        "--output-mime-type", mime_type,
        "--out", str(out_path),
    ]
    if model:
        cmd.extend(["-m", model])
    proc = run_cmd(cmd)
    printed = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if printed and Path(printed[-1]).exists():
        return Path(printed[-1])
    if out_path.exists():
        return out_path
    for ext in (".png", ".jpg", ".jpeg", ".webp"):
        cand = out_path.with_suffix(ext)
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Generated image not found at {out_path}")


def extract_chroma_cutout(
    input_image: Path,
    out_rgba: Path,
    out_depth: Path | None = None,
    key_mode: str = "auto",
) -> dict[str, Any]:
    """
    Extract a crisp RGBA foreground cutout from a chroma-green or uniform
    solid backdrop using border-seeded distance matting + spill suppression.
    """
    img = Image.open(input_image).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    h, w, _ = arr.shape

    # Sample the 4 corners to detect the actual backdrop color
    patch = max(8, min(h, w) // 40)
    corners = np.concatenate([
        arr[:patch, :patch].reshape(-1, 3),
        arr[:patch, -patch:].reshape(-1, 3),
        arr[-patch:, :patch].reshape(-1, 3),
        arr[-patch:, -patch:].reshape(-1, 3),
    ], axis=0)
    bg_rgb = np.median(corners, axis=0)

    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    is_green_screen = (key_mode == "green") or (
        key_mode == "auto" and bg_rgb[1] > 0.45 and bg_rgb[1] > max(bg_rgb[0], bg_rgb[2]) * 1.25
    )

    if is_green_screen:
        # Green dominance score (classic keyer metric) + Euclidean distance to corner green
        green_excess = g - np.maximum(r, b)
        dist_bg = np.sqrt(np.sum((arr - bg_rgb[None, None, :]) ** 2, axis=2))
        bg_candidate = (green_excess > 0.12) | (dist_bg < 0.24)
    else:
        dist_bg = np.sqrt(np.sum((arr - bg_rgb[None, None, :]) ** 2, axis=2))
        bg_candidate = dist_bg < 0.18

    # Border-connected flood fill so interior details matching bg color aren't punched out
    visited = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        if bg_candidate[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if bg_candidate[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if bg_candidate[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if bg_candidate[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and bg_candidate[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    # Build soft alpha matte
    fg_mask = (~visited).astype(np.float32)

    # Refine soft edge halo around foreground boundary using green_excess / distance
    if is_green_screen:
        # Soft ramp on semi-transparent green fringe pixels near boundary
        soft_alpha = np.clip(1.0 - (green_excess - 0.05) / 0.18, 0.0, 1.0)
        # Apply soft ramp only where fg_mask is 1 (keeps background strictly 0)
        alpha = fg_mask * np.where(green_excess > 0.05, soft_alpha, 1.0)
    else:
        alpha = fg_mask

    # Slight morphological polish & 1px anti-aliasing feather via Pillow
    alpha_img = Image.fromarray(np.clip(alpha * 255.0, 0, 255).astype(np.uint8), mode="L")
    alpha_img = alpha_img.filter(ImageFilter.MinFilter(3))  # shave 1px bright fringe
    alpha_img = alpha_img.filter(ImageFilter.GaussianBlur(radius=0.8))
    alpha_final = np.asarray(alpha_img, dtype=np.float32) / 255.0

    # Green spill suppression (clamp G <= max(R, B) on edge / foreground pixels)
    rgb_clean = arr.copy()
    if is_green_screen:
        max_rb = np.maximum(rgb_clean[:, :, 0], rgb_clean[:, :, 2])
        spill = np.maximum(0.0, rgb_clean[:, :, 1] - max_rb)
        # Suppress green spill strongly near edges, moderately on subject
        edge_weight = np.clip(1.4 - alpha_final, 0.35, 1.0)
        rgb_clean[:, :, 1] = np.clip(rgb_clean[:, :, 1] - spill * edge_weight * 0.9, 0.0, 1.0)

    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.clip(rgb_clean * 255.0, 0, 255).astype(np.uint8)
    rgba[:, :, 3] = np.clip(alpha_final * 255.0, 0, 255).astype(np.uint8)

    # Tightly crop transparent margins (keep a small 16px pad) for crisp placement
    ys, xs = np.where(rgba[:, :, 3] > 20)
    if len(xs) > 0 and len(ys) > 0:
        pad = 16
        x0 = max(0, int(xs.min()) - pad)
        y0 = max(0, int(ys.min()) - pad)
        x1 = min(w, int(xs.max()) + pad)
        y1 = min(h, int(ys.max()) + pad)
        cropped = rgba[y0:y1, x0:x1]
    else:
        cropped = rgba
        x0, y0, x1, y1 = 0, 0, w, h

    out_rgba.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(cropped, mode="RGBA").save(out_rgba)

    depth_path_str = None
    if out_depth is not None:
        # Synthesize smooth 2.5D depth map: foreground subject closest (bright),
        # rounded center bulge, dark background plane.
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        cx_f = float(xs.mean()) if len(xs) else w * 0.5
        cy_f = float(ys.mean()) if len(ys) else h * 0.5
        rx = max(1.0, (x1 - x0) * 0.55)
        ry = max(1.0, (y1 - y0) * 0.55)
        radial = np.clip(1.0 - (((xx - cx_f) / rx) ** 2 + ((yy - cy_f) / ry) ** 2) * 0.35, 0.3, 1.0)
        bg_grad = np.linspace(0.08, 0.28, h, dtype=np.float32)[:, None] * np.ones((1, w), dtype=np.float32)
        depth = bg_grad * (1.0 - alpha_final) + (0.55 + 0.45 * radial) * alpha_final
        depth_img = Image.fromarray(np.clip(depth * 255.0, 0, 255).astype(np.uint8), mode="L")
        depth_img = depth_img.filter(ImageFilter.GaussianBlur(radius=4.0))
        out_depth.parent.mkdir(parents=True, exist_ok=True)
        depth_img.save(out_depth)
        depth_path_str = str(out_depth)

    fg_ratio = float(np.mean(alpha_final > 0.5))
    return {
        "cutout_rgba": str(out_rgba),
        "depth_map": depth_path_str,
        "detected_green_screen": bool(is_green_screen),
        "bg_rgb": [round(float(c), 3) for c in bg_rgb],
        "foreground_coverage": round(fg_ratio, 4),
        "cropped_size": [int(cropped.shape[1]), int(cropped.shape[0])],
    }


def build_25d_asset_pack(
    bg_prompt: str,
    subject_prompt: str,
    out_dir: Path,
    aspect_ratio: str = "9:16",
    image_size: str = "1K",
    skip_existing: bool = False,
    provider: str = "auto",
    orientation: str = "portrait",
) -> dict[str, Any]:
    """Generate a complete 2.5D layered pack: background plate + RGBA cutout + depth map."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bg_w, bg_h = (1920, 1080) if orientation == "landscape" else (1080, 1920)
    bg_path = out_dir / (f"bg_plate_{orientation}.png" if orientation == "landscape" else "bg_plate.png")
    raw_subj = out_dir / "subject_chroma.png"
    cutout_path = out_dir / "subject_cutout.png"
    depth_path = out_dir / "depth_map.png"
    provider_used = "cached"
    warning: str | None = None

    if not (skip_existing and bg_path.exists()):
        if provider in ("auto", "gemini"):
            try:
                bg_path = generate_gemini_image(
                    prompt=bg_prompt,
                    out_path=bg_path,
                    aspect_ratio="16:9" if orientation == "landscape" else aspect_ratio,
                    image_size=image_size,
                    mime_type="image/png",
                )
                provider_used = "gemini-api-image"
            except Exception as exc:
                if provider == "gemini":
                    raise
                warning = f"gemini-api image failed ({str(exc).splitlines()[-1] if str(exc) else exc}); synthesized local 2.5D studio plate & chroma hero"
                bg_path = synthesize_local_bg_plate(bg_path, width=bg_w, height=bg_h)
                provider_used = "procedural-25d-studio"
        else:
            bg_path = synthesize_local_bg_plate(bg_path, width=bg_w, height=bg_h)
            provider_used = "procedural-25d-studio"

    chroma_prompt = (
        f"{subject_prompt}. "
        "Isolated single centered hero object with dramatic rim lighting and crisp hard silhouette edges, "
        "placed cleanly against a completely flat, solid, uniform #00FF00 pure chroma-key green screen background. "
        "No floor shadows, no green reflections on the object, no text, no watermarks, no frame borders."
    )
    if not (skip_existing and raw_subj.exists()):
        if provider_used == "gemini-api-image" and provider in ("auto", "gemini"):
            try:
                raw_subj = generate_gemini_image(
                    prompt=chroma_prompt,
                    out_path=raw_subj,
                    aspect_ratio="1:1",
                    image_size=image_size,
                    mime_type="image/png",
                )
            except Exception:
                raw_subj = synthesize_local_chroma_hero(raw_subj)
                provider_used = "procedural-25d-studio"
        else:
            raw_subj = synthesize_local_chroma_hero(raw_subj)

    matte_info = extract_chroma_cutout(raw_subj, cutout_path, out_depth=depth_path, key_mode="auto")

    manifest = {
        "bg_plate": str(bg_path),
        "subject_raw": str(raw_subj),
        "provider_used": provider_used,
        "warning": warning,
        **matte_info,
    }
    (out_dir / "layers_25d.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="ReelEngine Graphics & 2.5D Asset Pipeline")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Generate 2.5D background plate + RGBA foreground cutout + depth map")
    p_pack.add_argument("--bg-prompt", required=True)
    p_pack.add_argument("--subject-prompt", required=True)
    p_pack.add_argument("--out-dir", required=True)
    p_pack.add_argument("--aspect-ratio", default="9:16")
    p_pack.add_argument("--image-size", default="1K")
    p_pack.add_argument("--skip-existing", action="store_true")

    p_cut = sub.add_parser("cutout", help="Extract RGBA cutout + depth map from an existing chroma image")
    p_cut.add_argument("--input", required=True)
    p_cut.add_argument("--out-rgba", required=True)
    p_cut.add_argument("--out-depth", default=None)

    args = parser.parse_args()
    if args.cmd == "pack":
        res = build_25d_asset_pack(
            bg_prompt=args.bg_prompt,
            subject_prompt=args.subject_prompt,
            out_dir=Path(args.out_dir),
            aspect_ratio=args.aspect_ratio,
            image_size=args.image_size,
            skip_existing=args.skip_existing,
        )
        print(json.dumps({"status": "ok", **res}, indent=2))
    elif args.cmd == "cutout":
        res = extract_chroma_cutout(
            Path(args.input),
            Path(args.out_rgba),
            Path(args.out_depth) if args.out_depth else None,
        )
        print(json.dumps({"status": "ok", **res}, indent=2))


if __name__ == "__main__":
    main()
