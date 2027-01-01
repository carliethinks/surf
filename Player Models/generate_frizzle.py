"""Generate a stylized, rigged Ms. Frizzle-inspired character (in her 20s) with Liz
the lizard perched on her left shoulder, and export a single Godot-ready .glb.

Constraints strictly enforced before and after exporting:
  - Single .glb file
  - File size <= 20 MB
  - <= 8 unique materials (uses exactly 8 PBR materials with packed textures)
  - Total height between 0.3 m and 3.2 m (~1.75 m including curly updo)
  - Hips bone height <= 1.3 m (~0.87 - 0.92 m)
  - Horizontal radial reach from center (0, 0) <= 1.3 m in every direction (~0.78 m)

Usage (headless):
    blender --background --python "tools/blender/generate_frizzle.py"
    blender --background --python "tools/blender/generate_frizzle.py" -- \
        --output "assets/models/frizzle_character.glb" \
        --preview-dir "tmp_previews"

Godot 4.x notes:
  - Character faces -Y in Blender, which glTF (+Y Up) exports facing +Z.
  - Skeleton uses Godot SkeletonProfileHumanoid-friendly bone names (Root, Hips, Spine,
    Chest, UpperChest, Neck, Head, LeftEye, RightEye, Left/Right Shoulder, UpperArm,
    LowerArm, Hand, UpperLeg, LowerLeg, Foot, Toes) plus optional child accessory bones
    for Liz on the left shoulder (Liz_Root, Liz_Body, Liz_Head, Liz_Tail1, Liz_Tail2).
  - All materials use Principled BSDF with embedded/packed PNG textures.
"""

from __future__ import annotations

import math
import struct
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

# ---------------------------------------------------------------------------
# Constraints & Configuration
# ---------------------------------------------------------------------------

MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_MATERIALS = 8
MIN_HEIGHT = 0.3
MAX_HEIGHT = 3.2
MAX_HIP_HEIGHT = 1.3
MAX_HORIZONTAL_REACH = 1.3

CHARACTER_NAME = "Frizzle"
HIP_HEIGHT = 0.92          # Pre-scale Hips height (~0.865 m after HEIGHT_SCALE)
HEIGHT_SCALE = 0.94        # Natural lively 20s height (~1.74 m including curls)
ARM_TILT_DEG = 16.0        # Gentle natural A-pose downward (0.0 = strict T-pose)
CLEAR_SCENE = True

# Fixed shoulder anchor (pre-HEIGHT_SCALE)
SHOULDER_X = 0.168
SHOULDER_Z = 1.368

# Liz perched anchor on character's LEFT shoulder (+X), planted firmly on puffed sleeve
LIZ_ORIGIN = Vector((0.214, -0.008, 1.423))


def _default_output_path() -> Path:
    script_file = globals().get("__file__")
    if script_file:
        p = Path(script_file).resolve()
        if len(p.parents) >= 3 and (p.parents[2] / "project.godot").exists():
            return p.parents[2] / "assets" / "models" / "frizzle_character.glb"
        return p.parent / "frizzle_character.glb"
    return Path.home() / "frizzle_character.glb"


def _parse_args() -> Tuple[Path, Optional[Path]]:
    output = _default_output_path()
    preview_dir: Optional[Path] = None
    argv = sys.argv
    if "--" in argv:
        args = argv[argv.index("--") + 1 :]
        i = 0
        while i < len(args):
            arg = args[i]
            if arg in ("--output", "-o") and i + 1 < len(args):
                output = Path(args[i + 1]).expanduser().resolve()
                i += 2
            elif arg.startswith("--output="):
                output = Path(arg.split("=", 1)[1]).expanduser().resolve()
                i += 1
            elif arg in ("--preview-dir", "-p") and i + 1 < len(args):
                preview_dir = Path(args[i + 1]).expanduser().resolve()
                i += 2
            elif arg.startswith("--preview-dir="):
                preview_dir = Path(arg.split("=", 1)[1]).expanduser().resolve()
                i += 1
            else:
                i += 1
    return output, preview_dir


# ---------------------------------------------------------------------------
# Pure-Python PNG Writer (bypasses Blender image.save() quirk in 5.x!)
# ---------------------------------------------------------------------------

def _write_png_rgba(path: Path, rgba_bottom_up: np.ndarray) -> None:
    """Write a standard 8-bit sRGB RGBA PNG from a bottom-to-top float32 [0,1] array."""
    h, w, _ = rgba_bottom_up.shape
    # Flip vertically because PNG rows are top-to-bottom while Blender UVs have v=0 at bottom
    arr_u8 = np.clip(np.rint(rgba_bottom_up[::-1] * 255.0), 0, 255).astype(np.uint8)
    raw_rows = [b"\x00" + arr_u8[row].tobytes() for row in range(h)]
    raw_data = b"".join(raw_rows)

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)  # 8-bit RGBA
    idat = zlib.compress(raw_data, level=6)
    png_bytes = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    path.write_bytes(png_bytes)


def _save_and_pack_image(name: str, rgba: np.ndarray, temp_dir: Path, colorspace: str = "sRGB") -> bpy.types.Image:
    png_path = temp_dir / f"{name}.png"
    _write_png_rgba(png_path, rgba)
    img = bpy.data.images.load(str(png_path), check_existing=False)
    img.name = name
    img.colorspace_settings.name = colorspace
    img.pack()
    # Sanity check: ensure packed texture isn't unexpectedly all black
    mean_rgb = float(np.mean(rgba[..., :3]))
    if mean_rgb < 0.02:
        raise RuntimeError(f"Generated texture {name} appears unexpectedly black (mean={mean_rgb:.4f}).")
    return img


# ---------------------------------------------------------------------------
# Procedural Texture Generators (sRGB float32 [0, 1])
# ---------------------------------------------------------------------------

def _blend_circle(img: np.ndarray, xx: np.ndarray, yy: np.ndarray, cx: float, cy: float, r: float, color: Tuple[float, float, float], alpha: float = 1.0, feather: float = 0.0) -> None:
    d = np.hypot(xx - cx, yy - cy)
    if feather > 0.0:
        mask = np.clip((r - d) / feather, 0.0, 1.0) * alpha
    else:
        mask = (d <= r).astype(np.float32) * alpha
    for c in range(3):
        img[..., c] = img[..., c] * (1.0 - mask) + color[c] * mask


def _blend_ellipse(img: np.ndarray, xx: np.ndarray, yy: np.ndarray, cx: float, cy: float, rx: float, ry: float, color: Tuple[float, float, float], alpha: float = 1.0, angle_deg: float = 0.0, feather: float = 0.0) -> None:
    ang = math.radians(angle_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    dx = xx - cx
    dy = yy - cy
    ux = (dx * ca + dy * sa) / rx
    uy = (-dx * sa + dy * ca) / ry
    d = np.hypot(ux, uy)
    if feather > 0.0:
        mask = np.clip((1.0 - d) / feather, 0.0, 1.0) * alpha
    else:
        mask = (d <= 1.0).astype(np.float32) * alpha
    for c in range(3):
        img[..., c] = img[..., c] * (1.0 - mask) + color[c] * mask


def _blend_star5(img: np.ndarray, xx: np.ndarray, yy: np.ndarray, cx: float, cy: float, r_outer: float, r_inner: float, color: Tuple[float, float, float], rot_deg: float = 0.0) -> None:
    dx = xx - cx
    dy = yy - cy
    dist = np.hypot(dx, dy)
    theta = np.arctan2(dy, dx) - math.radians(rot_deg) + math.pi * 0.5
    sector = np.abs(((theta + math.pi / 5.0) % (2.0 * math.pi / 5.0)) - math.pi / 5.0)
    p0x, p0y = r_outer, 0.0
    p1x, p1y = r_inner * math.cos(math.pi / 5.0), r_inner * math.sin(math.pi / 5.0)
    vx, vy = p1x - p0x, p1y - p0y
    rx, ry = np.cos(sector), np.sin(sector)
    denom = rx * vy - ry * vx
    denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
    r_edge = (p0x * vy - p0y * vx) / denom
    mask = np.clip((r_edge - dist) / (0.002 + r_outer * 0.05), 0.0, 1.0)
    mask = np.where(dist <= r_outer * 1.05, mask, 0.0)
    for c in range(3):
        img[..., c] = img[..., c] * (1.0 - mask) + color[c] * mask


def _blend_sparkle4(img: np.ndarray, xx: np.ndarray, yy: np.ndarray, cx: float, cy: float, r: float, color: Tuple[float, float, float]) -> None:
    dx = np.abs(xx - cx) / max(r, 1e-5)
    dy = np.abs(yy - cy) / max(r, 1e-5)
    val = np.power(np.maximum(dx, 1e-6), 0.45) + np.power(np.maximum(dy, 1e-6), 0.45)
    mask = np.clip((0.95 - val) / 0.14, 0.0, 1.0)
    for c in range(3):
        img[..., c] = img[..., c] * (1.0 - mask) + color[c] * mask


def _blend_ringed_planet(
    img: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    cx: float,
    cy: float,
    r: float,
    body_color: Tuple[float, float, float],
    stripe_color: Tuple[float, float, float],
    ring_color: Tuple[float, float, float],
    tilt_deg: float = -22.0,
) -> None:
    ang = math.radians(tilt_deg)
    ca, sa = math.cos(ang), math.sin(ang)
    dx = xx - cx
    dy = yy - cy
    ux = dx * ca + dy * sa
    uy = -dx * sa + dy * ca

    ring_d = np.hypot(ux / (r * 1.98), uy / (r * 0.48))
    ring_mask = np.clip((1.05 - np.abs(ring_d - 0.88) / 0.18), 0.0, 1.0)
    back_ring = np.where(uy >= 0.0, ring_mask, 0.0) * 0.94
    for c in range(3):
        img[..., c] = img[..., c] * (1.0 - back_ring) + ring_color[c] * back_ring

    pd = np.hypot(dx, dy)
    pmask = np.clip((r - pd) / (r * 0.06), 0.0, 1.0)
    stripe = (0.5 + 0.5 * np.sin((uy / r) * 9.0)) * 0.46
    shade = np.clip(0.84 + 0.24 * (-dx / r * 0.5 + dy / r * 0.7), 0.68, 1.15)
    for c in range(3):
        pcol = np.clip((body_color[c] * (1.0 - stripe) + stripe_color[c] * stripe) * shade, 0.0, 1.0)
        img[..., c] = img[..., c] * (1.0 - pmask) + pcol * pmask

    front_ring = np.where(uy < 0.0, ring_mask, 0.0) * 0.98
    for c in range(3):
        img[..., c] = img[..., c] * (1.0 - front_ring) + ring_color[c] * front_ring


def generate_dress_texture(temp_dir: Path) -> bpy.types.Image:
    """1024x1024 cosmic solar-system print + crisp cream trim & royal indigo patches."""
    size = 1024
    y_idx, x_idx = np.mgrid[0:size, 0:size]
    xx = x_idx.astype(np.float32) / size
    yy = y_idx.astype(np.float32) / size

    img = np.ones((size, size, 4), dtype=np.float32)
    # Rich royal cobalt-indigo cosmic base (bright enough to pop in EEVEE & Godot!)
    base_r = 0.125 + 0.045 * np.sin(xx * 2.0 * math.pi * 2.0 + yy * 5.0)
    base_g = 0.195 + 0.055 * np.cos(xx * 2.0 * math.pi * 3.0 - yy * 4.0)
    base_b = 0.515 + 0.085 * np.sin(yy * 2.0 * math.pi * 1.5 + np.cos(xx * 2.0 * math.pi))
    img[..., 0] = np.clip(base_r, 0.0, 1.0)
    img[..., 1] = np.clip(base_g, 0.0, 1.0)
    img[..., 2] = np.clip(base_b, 0.0, 1.0)

    # Soft glowing teal/magenta nebula wisps
    nebula1 = np.exp(-(((xx - 0.25) / 0.16) ** 2 + ((yy - 0.62) / 0.14) ** 2))
    nebula2 = np.exp(-(((xx - 0.78) / 0.18) ** 2 + ((yy - 0.48) / 0.15) ** 2))
    nebula3 = np.exp(-(((xx - 0.52) / 0.15) ** 2 + ((yy - 0.85) / 0.11) ** 2))
    img[..., 0] = np.clip(img[..., 0] + nebula1 * 0.10 + nebula2 * 0.16 + nebula3 * 0.08, 0.0, 1.0)
    img[..., 1] = np.clip(img[..., 1] + nebula1 * 0.20 + nebula2 * 0.08 + nebula3 * 0.17, 0.0, 1.0)
    img[..., 2] = np.clip(img[..., 2] + nebula1 * 0.24 + nebula2 * 0.22 + nebula3 * 0.18, 0.0, 1.0)

    # Tiny speckled star dust
    rng = np.random.default_rng(42)
    for _ in range(300):
        sx = float(rng.uniform(0.01, 0.99))
        sy = float(rng.uniform(0.24, 0.98))
        sr = float(rng.uniform(0.0020, 0.0048))
        col = (1.0, 0.96, 0.82) if rng.random() > 0.35 else (0.76, 0.94, 1.0)
        _blend_circle(img, xx, yy, sx, sy, sr, col, alpha=float(rng.uniform(0.60, 0.98)), feather=sr * 0.4)

    # Dotted golden orbit rings
    orbit_specs = [
        (0.18, 0.42, 0.095, 0.065),
        (0.50, 0.56, 0.115, 0.070),
        (0.82, 0.46, 0.095, 0.060),
        (0.32, 0.78, 0.090, 0.055),
        (0.68, 0.82, 0.092, 0.058),
    ]
    for ocx, ocy, rx, ry in orbit_specs:
        od = np.hypot((xx - ocx) / rx, (yy - ocy) / ry)
        ang = np.arctan2(yy - ocy, xx - ocx)
        dash = (np.sin(ang * 14.0) > 0.15).astype(np.float32)
        om = np.clip((0.032 - np.abs(od - 1.0)) / 0.012, 0.0, 1.0) * dash * 0.48
        for c, col_v in enumerate((0.99, 0.86, 0.40)):
            img[..., c] = img[..., c] * (1.0 - om) + col_v * om

    # Bold iconic ringed Saturn planets (placed so front u=0.50, sides, back & bodice all shine!)
    saturns = [
        (0.49, 0.42, 0.048, (0.98, 0.69, 0.25), (1.00, 0.89, 0.52), (1.00, 0.92, 0.66), -20.0),
        (0.22, 0.46, 0.046, (0.94, 0.46, 0.30), (0.99, 0.76, 0.48), (0.99, 0.88, 0.58), 22.0),
        (0.76, 0.48, 0.046, (0.28, 0.80, 0.76), (0.72, 0.98, 0.90), (0.99, 0.90, 0.50), -18.0),
        (0.50, 0.79, 0.042, (0.98, 0.74, 0.28), (1.00, 0.92, 0.62), (0.86, 0.96, 1.00), 18.0),
        (0.11, 0.72, 0.038, (0.88, 0.48, 0.80), (0.97, 0.76, 0.94), (0.99, 0.90, 0.56), -20.0),
        (0.89, 0.74, 0.040, (0.98, 0.78, 0.24), (1.00, 0.93, 0.60), (0.76, 0.95, 0.99), 18.0),
        (0.02, 0.42, 0.038, (0.96, 0.58, 0.26), (1.00, 0.84, 0.50), (0.98, 0.92, 0.65), -20.0),
    ]
    for cx, cy, r, bc, sc, rc, tilt in saturns:
        _blend_ringed_planet(img, xx, yy, cx, cy, r, bc, sc, rc, tilt_deg=tilt)

    # Bright colorful globes (Earth, Mars, Sun, Neptune)
    globes = [
        (0.35, 0.36, 0.032, (0.20, 0.65, 0.96)),
        (0.64, 0.38, 0.030, (0.96, 0.40, 0.28)),
        (0.63, 0.62, 0.029, (0.34, 0.82, 0.54)),
        (0.36, 0.58, 0.028, (0.99, 0.84, 0.28)),
        (0.08, 0.34, 0.029, (0.96, 0.50, 0.66)),
        (0.92, 0.58, 0.028, (0.34, 0.80, 0.94)),
        (0.38, 0.84, 0.027, (0.98, 0.66, 0.24)),
        (0.70, 0.86, 0.026, (0.28, 0.76, 0.90)),
        (0.20, 0.86, 0.026, (0.96, 0.40, 0.36)),
    ]
    for gx, gy, gr, gcol in globes:
        _blend_circle(img, xx, yy, gx, gy, gr, gcol, feather=gr * 0.08)
        _blend_circle(img, xx, yy, gx - gr * 0.32, gy + gr * 0.32, gr * 0.26, (1.0, 0.98, 0.92), alpha=0.58, feather=gr * 0.22)
    # Green land blotches on the Earth globe at (0.35, 0.36)
    _blend_ellipse(img, xx, yy, 0.342, 0.368, 0.016, 0.011, (0.26, 0.82, 0.38), angle_deg=25.0, feather=0.18)
    _blend_ellipse(img, xx, yy, 0.362, 0.348, 0.013, 0.009, (0.26, 0.82, 0.38), angle_deg=-15.0, feather=0.18)

    # Golden crescent moons
    moons = [(0.59, 0.49, 0.030), (0.30, 0.72, 0.028), (0.85, 0.68, 0.026), (0.14, 0.56, 0.027)]
    for mx, my, mr in moons:
        _blend_circle(img, xx, yy, mx, my, mr, (1.0, 0.91, 0.42), feather=0.002)
        _blend_circle(img, xx, yy, mx + mr * 0.42, my + mr * 0.18, mr * 0.86, (0.13, 0.20, 0.52), feather=0.002)

    # Crisp golden 5-point stars
    stars = [
        (0.06, 0.50, 0.027), (0.28, 0.31, 0.026), (0.43, 0.51, 0.028),
        (0.56, 0.60, 0.024), (0.79, 0.62, 0.027), (0.94, 0.42, 0.025),
        (0.24, 0.82, 0.024), (0.54, 0.90, 0.025), (0.71, 0.31, 0.025),
        (0.15, 0.31, 0.022), (0.44, 0.29, 0.023), (0.87, 0.86, 0.022),
    ]
    for sx, sy, sr in stars:
        _blend_star5(img, xx, yy, sx, sy, sr, sr * 0.42, (1.0, 0.89, 0.28), rot_deg=float(sx * 90.0))

    # Twinkling white 4-point sparkles
    sparkles = [
        (0.17, 0.64, 0.023), (0.33, 0.50, 0.021), (0.55, 0.33, 0.022),
        (0.68, 0.55, 0.020), (0.84, 0.54, 0.021), (0.44, 0.72, 0.022),
        (0.95, 0.69, 0.019), (0.04, 0.80, 0.020), (0.25, 0.53, 0.018),
        (0.76, 0.38, 0.019), (0.61, 0.88, 0.021), (0.32, 0.89, 0.019),
    ]
    for sx, sy, sr in sparkles:
        _blend_sparkle4(img, xx, yy, sx, sy, sr, (0.98, 0.99, 1.0))

    # Bottom utility strip (v in [0.00, 0.205])
    # Left half: crisp ivory-white fabric (Peter Pan collar, cuffs, ankle socks)
    collar_mask = (yy < 0.205) & (xx < 0.50)
    img[collar_mask, 0] = 0.985
    img[collar_mask, 1] = 0.968
    img[collar_mask, 2] = 0.930

    # Right half: solid royal indigo (belt/waist sash, underskirt modesty layer)
    solid_mask = (yy < 0.205) & (xx >= 0.50)
    img[solid_mask, 0] = 0.098
    img[solid_mask, 1] = 0.155
    img[solid_mask, 2] = 0.445

    # Crisp gold hem ribbon stripe right at v in [0.205, 0.236]
    hem_stripe = (yy >= 0.205) & (yy < 0.236)
    img[hem_stripe, 0] = 0.98
    img[hem_stripe, 1] = 0.79
    img[hem_stripe, 2] = 0.24

    img[..., 3] = 1.0
    return _save_and_pack_image("Tex_Dress", img, temp_dir)


def generate_skin_texture(temp_dir: Path) -> bpy.types.Image:
    """512x512 warm peach skin with rosy youthful cheeks, light freckles & cheerful smile."""
    size = 512
    y_idx, x_idx = np.mgrid[0:size, 0:size]
    xx = x_idx.astype(np.float32) / size
    yy = y_idx.astype(np.float32) / size

    img = np.ones((size, size, 4), dtype=np.float32)
    base = (0.945, 0.700, 0.560)
    img[..., 0] = base[0]
    img[..., 1] = base[1]
    img[..., 2] = base[2]

    # Rosy cheeks (face UV: center u=0.50, eye line v=0.58, mouth v=0.355)
    _blend_ellipse(img, xx, yy, 0.315, 0.485, 0.092, 0.058, (0.96, 0.46, 0.45), alpha=0.42, angle_deg=-8.0, feather=0.78)
    _blend_ellipse(img, xx, yy, 0.685, 0.485, 0.092, 0.058, (0.96, 0.46, 0.45), alpha=0.42, angle_deg=8.0, feather=0.78)

    # Subtle warmth on nose tip & chin
    _blend_circle(img, xx, yy, 0.50, 0.490, 0.040, (0.94, 0.54, 0.48), alpha=0.22, feather=0.036)
    _blend_circle(img, xx, yy, 0.50, 0.250, 0.042, (0.95, 0.58, 0.52), alpha=0.14, feather=0.038)

    # Cute charming freckles across cheeks & nose bridge
    freckles = [
        (0.34, 0.515, 0.006), (0.37, 0.495, 0.0055), (0.32, 0.485, 0.005),
        (0.40, 0.508, 0.005), (0.35, 0.468, 0.0045), (0.43, 0.492, 0.0045),
        (0.66, 0.515, 0.006), (0.63, 0.495, 0.0055), (0.68, 0.485, 0.005),
        (0.60, 0.508, 0.005), (0.65, 0.468, 0.0045), (0.57, 0.492, 0.0045),
        (0.48, 0.505, 0.0045), (0.52, 0.502, 0.0045),
    ]
    for fx, fy, fr in freckles:
        _blend_circle(img, xx, yy, fx, fy, fr, (0.68, 0.36, 0.22), alpha=0.55, feather=fr * 0.55)

    # Joyful youthful open smile (coral-rose lips + warm interior + bright upper teeth!)
    mx = (xx - 0.50) / 0.122
    curve_y = 0.352 + 0.040 * (mx ** 2)
    lip_dist = np.abs(yy - curve_y)
    half_open = 0.022 * np.clip(1.0 - mx ** 2, 0.0, 1.0)
    lip_thick = 0.013 + 0.005 * np.clip(1.0 - mx ** 2, 0.0, 1.0)

    lip_edge = half_open + lip_thick
    lip_mask = np.clip((lip_edge - lip_dist) / 0.005, 0.0, 1.0) * np.clip((1.03 - np.abs(mx)) / 0.08, 0.0, 1.0)
    lip_col = (0.87, 0.29, 0.30)
    for c in range(3):
        img[..., c] = img[..., c] * (1.0 - lip_mask) + lip_col[c] * lip_mask

    inner_mask = np.clip((half_open - lip_dist) / 0.004, 0.0, 1.0) * np.clip((0.88 - np.abs(mx)) / 0.08, 0.0, 1.0)
    mouth_col = (0.50, 0.13, 0.16)
    for c in range(3):
        img[..., c] = img[..., c] * (1.0 - inner_mask) + mouth_col[c] * inner_mask

    teeth_mask = inner_mask * np.clip((yy - (curve_y - half_open * 0.05)) / 0.004, 0.0, 1.0)
    for c, tc in enumerate((0.99, 0.98, 0.96)):
        img[..., c] = img[..., c] * (1.0 - teeth_mask) + tc * teeth_mask

    for sx in (0.372, 0.628):
        _blend_circle(img, xx, yy, sx, 0.394, 0.009, (0.72, 0.36, 0.30), alpha=0.30, feather=0.008)

    img[..., 3] = 1.0
    return _save_and_pack_image("Tex_Skin", img, temp_dir)


def generate_eye_texture(temp_dir: Path) -> bpy.types.Image:
    """512x512 vivid emerald-green iris + glossy pupil + cartoon catchlight; dark corner for lashes."""
    size = 512
    y_idx, x_idx = np.mgrid[0:size, 0:size]
    xx = x_idx.astype(np.float32) / size
    yy = y_idx.astype(np.float32) / size

    img = np.ones((size, size, 4), dtype=np.float32)
    # Dark espresso-charcoal base (lashes & Liz pupils use v < 0.22)
    img[..., 0] = 0.075
    img[..., 1] = 0.055
    img[..., 2] = 0.068

    cx, cy = 0.50, 0.62
    dx = xx - cx
    dy = yy - cy
    d = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    iris_r = 0.34
    outer_mask = np.clip((iris_r - d) / 0.014, 0.0, 1.0)
    radial = np.clip((d - 0.14) / (iris_r - 0.14), 0.0, 1.0)
    fibers = 0.08 * np.sin(ang * 24.0) + 0.04 * np.cos(ang * 13.0)
    lower_glow = np.clip((-dy / iris_r) * 0.58 + 0.24, 0.0, 0.48)

    ir = np.clip(0.08 + (1.0 - radial) * 0.16 + lower_glow * 0.28 + fibers * 0.22, 0.0, 1.0)
    ig = np.clip(0.46 + (1.0 - radial) * 0.30 + lower_glow * 0.36 + fibers * 0.55, 0.0, 1.0)
    ib = np.clip(0.24 + (1.0 - radial) * 0.14 + lower_glow * 0.22 + fibers * 0.22, 0.0, 1.0)
    rim = np.clip((d - iris_r * 0.80) / (iris_r * 0.20), 0.0, 1.0)
    ir = ir * (1.0 - rim * 0.68)
    ig = ig * (1.0 - rim * 0.62)
    ib = ib * (1.0 - rim * 0.58)

    iris_region = outer_mask * (yy >= 0.22).astype(np.float32)
    img[..., 0] = img[..., 0] * (1.0 - iris_region) + ir * iris_region
    img[..., 1] = img[..., 1] * (1.0 - iris_region) + ig * iris_region
    img[..., 2] = img[..., 2] * (1.0 - iris_region) + ib * iris_region

    # Glossy pupil
    _blend_circle(img, xx, yy, cx, cy, 0.162, (0.045, 0.042, 0.055), feather=0.012)
    # Crisp cartoon catchlights
    _blend_circle(img, xx, yy, cx - 0.112, cy + 0.125, 0.074, (1.0, 1.0, 1.0), feather=0.010)
    _blend_circle(img, xx, yy, cx + 0.108, cy - 0.102, 0.032, (0.96, 1.0, 0.98), alpha=0.90, feather=0.008)

    img[..., 3] = 1.0
    return _save_and_pack_image("Tex_Eye", img, temp_dir)


def generate_hair_texture(temp_dir: Path) -> Tuple[bpy.types.Image, bpy.types.Image]:
    """1024x1024 realistic multi-strand auburn-copper hair + matching tangent-space normal map."""
    size = 1024
    y_idx, x_idx = np.mgrid[0:size, 0:size]
    xx = x_idx.astype(np.float32) / size  # u: across lock width
    yy = y_idx.astype(np.float32) / size  # v: along lock length (0=root, 1=tip)

    # Multi-frequency fine strand fibers running smoothly along v
    rng = np.random.default_rng(108)
    strand_heights = np.zeros((size, size), dtype=np.float32)
    freqs = (22.0, 48.0, 96.0, 175.0)
    amps = (0.36, 0.28, 0.22, 0.14)
    for freq, amp in zip(freqs, amps):
        phase = float(rng.uniform(0.0, 2.0 * math.pi))
        wobble = 0.08 * np.sin(yy * 2.0 * math.pi * float(rng.uniform(1.0, 3.0)) + phase)
        strand_heights += amp * (0.5 + 0.5 * np.sin((xx + wobble) * 2.0 * math.pi * freq + phase))

    # Tapered dark root -> rich vibrant copper-auburn mid -> sunlit golden-ginger tip
    root_dark = np.clip(yy / 0.26, 0.0, 1.0)
    tip_bright = np.clip((yy - 0.52) / 0.48, 0.0, 1.0)
    # Soft round cross-section shading across lock width u
    across_shade = 0.72 + 0.28 * np.sin(np.clip(xx, 0.0, 1.0) * math.pi)
    mix = np.clip(0.18 + 0.50 * root_dark + 0.34 * strand_heights - 0.14, 0.0, 1.0) * across_shade

    dark = np.array([0.42, 0.105, 0.032], dtype=np.float32)    # deep realistic auburn root/shadow
    mid = np.array([0.78, 0.265, 0.075], dtype=np.float32)     # classic copper-red
    light = np.array([0.96, 0.485, 0.175], dtype=np.float32)   # sunlit copper-ginger highlight

    img = np.ones((size, size, 4), dtype=np.float32)
    t_mid = np.clip(mix * 1.4, 0.0, 1.0)
    t_hi = np.clip((mix - 0.48) * 1.85 + tip_bright * 0.22, 0.0, 1.0)
    for c in range(3):
        col = dark[c] * (1.0 - t_mid) + mid[c] * t_mid
        col = col * (1.0 - t_hi) + light[c] * t_hi
        # Subtle anisotropic hair sheen band across mid-shaft
        sheen = np.exp(-((yy - 0.56) / 0.16) ** 2) * (0.45 + 0.55 * strand_heights) * 0.14
        img[..., c] = np.clip(col + sheen * (1.0, 0.72, 0.38)[c], 0.0, 1.0)

    # Tangent-space normal map from strand_heights horizontal gradient (gives real hair sheen!)
    du = np.gradient(strand_heights, axis=1) * 4.8
    dv = np.gradient(strand_heights, axis=0) * 0.6
    nz = np.ones_like(du)
    norm = np.sqrt(du * du + dv * dv + nz * nz)
    n_img = np.ones((size, size, 4), dtype=np.float32)
    n_img[..., 0] = np.clip(0.5 - (du / norm) * 0.5, 0.0, 1.0)
    n_img[..., 1] = np.clip(0.5 + (dv / norm) * 0.5, 0.0, 1.0)
    n_img[..., 2] = np.clip(0.5 + (nz / norm) * 0.5, 0.0, 1.0)

    color_img = _save_and_pack_image("Tex_Hair", img, temp_dir, colorspace="sRGB")
    normal_img = _save_and_pack_image("Tex_Hair_Normal", n_img, temp_dir, colorspace="Non-Color")
    return color_img, normal_img


def generate_gold_and_charm_textures(temp_dir: Path) -> Tuple[bpy.types.Image, bpy.types.Image]:
    """256x256 palette texture for Mat_Gold: metallic gold (left) + glossy pink enamel charms (right)."""
    size = 256
    y_idx, x_idx = np.mgrid[0:size, 0:size]
    xx = x_idx.astype(np.float32) / size
    yy = y_idx.astype(np.float32) / size

    base = np.ones((size, size, 4), dtype=np.float32)
    # glTF MetallicRoughness packing: G = Roughness, B = Metallic
    mr = np.ones((size, size, 4), dtype=np.float32)

    # Left half (u < 0.50): warm gleaming metallic gold
    gold_mask = xx < 0.50
    base[gold_mask, 0] = 0.965
    base[gold_mask, 1] = 0.775
    base[gold_mask, 2] = 0.285
    mr[gold_mask, 0] = 1.0
    mr[gold_mask, 1] = 0.22  # glossy polished gold roughness
    mr[gold_mask, 2] = 0.92  # metallic

    # Right half (u >= 0.50): glossy pink enamel shades for bracelet charms!
    # Bottom band (v < 0.34): hot bubblegum rose-pink
    p1 = (xx >= 0.50) & (yy < 0.34)
    base[p1, 0], base[p1, 1], base[p1, 2] = 0.98, 0.32, 0.62
    # Middle band (0.34 <= v < 0.67): soft blush pastel pink
    p2 = (xx >= 0.50) & (yy >= 0.34) & (yy < 0.67)
    base[p2, 0], base[p2, 1], base[p2, 2] = 1.00, 0.58, 0.78
    # Top band (v >= 0.67): vibrant magenta-berry pink
    p3 = (xx >= 0.50) & (yy >= 0.67)
    base[p3, 0], base[p3, 1], base[p3, 2] = 0.90, 0.20, 0.52

    pink_mask = xx >= 0.50
    mr[pink_mask, 0] = 1.0
    mr[pink_mask, 1] = 0.16  # glossy enamel/gem finish
    mr[pink_mask, 2] = 0.12  # slight pearlescent sheen

    base_img = _save_and_pack_image("Tex_Gold", base, temp_dir, colorspace="sRGB")
    mr_img = _save_and_pack_image("Tex_Gold_MR", mr, temp_dir, colorspace="Non-Color")
    return base_img, mr_img


def generate_lizard_texture(temp_dir: Path) -> bpy.types.Image:
    """512x512 Liz the chameleon: vibrant lime-emerald back, darker stripes, sunny belly."""
    size = 512
    y_idx, x_idx = np.mgrid[0:size, 0:size]
    xx = x_idx.astype(np.float32) / size
    yy = y_idx.astype(np.float32) / size

    img = np.ones((size, size, 4), dtype=np.float32)
    t = np.clip((yy - 0.18) / 0.55, 0.0, 1.0)
    belly = (0.88, 0.94, 0.36)
    back = (0.20, 0.78, 0.25)
    for c in range(3):
        img[..., c] = belly[c] * (1.0 - t) + back[c] * t

    stripe_wave = np.sin(xx * 2.0 * math.pi * 6.0)
    stripe_mask = np.clip((stripe_wave - 0.32) / 0.25, 0.0, 1.0) * np.clip((yy - 0.42) / 0.25, 0.0, 1.0) * 0.62
    stripe_col = (0.09, 0.48, 0.20)
    for c in range(3):
        img[..., c] = img[..., c] * (1.0 - stripe_mask) + stripe_col[c] * stripe_mask

    for sx, sy, sr in [(0.35, 0.56, 0.025), (0.48, 0.60, 0.022), (0.62, 0.56, 0.023), (0.74, 0.52, 0.019), (0.25, 0.58, 0.019)]:
        _blend_circle(img, xx, yy, sx, sy, sr, (0.68, 0.96, 0.40), alpha=0.58, feather=sr * 0.45)

    _blend_circle(img, xx, yy, 0.85, 0.42, 0.038, (0.96, 0.52, 0.44), alpha=0.45, feather=0.030)

    img[..., 3] = 1.0
    return _save_and_pack_image("Tex_Lizard", img, temp_dir)


# ---------------------------------------------------------------------------
# Exactly 8 PBR Materials (Principled BSDF -> glTF 2.0)
# ---------------------------------------------------------------------------

def set_bsdf_input(bsdf, names: Sequence[str], value) -> None:
    for n in names:
        if n in bsdf.inputs:
            bsdf.inputs[n].default_value = value
            return


def _make_material(
    name: str,
    base_color: Tuple[float, float, float, float],
    metallic: float,
    roughness: float,
    specular: float,
    image: Optional[bpy.types.Image] = None,
    normal_image: Optional[bpy.types.Image] = None,
    normal_strength: float = 0.65,
    mr_image: Optional[bpy.types.Image] = None,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name=name)
    if not mat.node_tree:
        mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    out = nodes.new(type="ShaderNodeOutputMaterial")
    out.location = (360, 0)
    bsdf = nodes.new(type="ShaderNodeBsdfPrincipled")
    bsdf.location = (0, 0)

    set_bsdf_input(bsdf, ("Specular IOR Level", "Specular"), specular)

    if image is not None:
        tex = nodes.new(type="ShaderNodeTexImage")
        tex.location = (-360, 120)
        tex.image = image
        tex.extension = "REPEAT"
        links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        set_bsdf_input(bsdf, ("Base Color",), base_color)

    if mr_image is not None:
        mr_tex = nodes.new(type="ShaderNodeTexImage")
        mr_tex.location = (-560, -140)
        mr_tex.image = mr_image
        mr_tex.extension = "CLIP"
        sep = nodes.new(type="ShaderNodeSeparateColor")
        sep.location = (-240, -140)
        links.new(mr_tex.outputs["Color"], sep.inputs["Color"])
        links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
        links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])
    else:
        set_bsdf_input(bsdf, ("Metallic",), metallic)
        set_bsdf_input(bsdf, ("Roughness",), roughness)

    if normal_image is not None:
        n_tex = nodes.new(type="ShaderNodeTexImage")
        n_tex.location = (-540, -380)
        n_tex.image = normal_image
        n_tex.extension = "REPEAT"
        nmap = nodes.new(type="ShaderNodeNormalMap")
        nmap.location = (-220, -380)
        nmap.inputs["Strength"].default_value = normal_strength
        links.new(n_tex.outputs["Color"], nmap.inputs["Color"])
        links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def create_materials(temp_dir: Path) -> Tuple[List[bpy.types.Material], Dict[str, int]]:
    tex_dress = generate_dress_texture(temp_dir)
    tex_skin = generate_skin_texture(temp_dir)
    tex_eye = generate_eye_texture(temp_dir)
    tex_hair, tex_hair_norm = generate_hair_texture(temp_dir)
    tex_gold, tex_gold_mr = generate_gold_and_charm_textures(temp_dir)
    tex_liz = generate_lizard_texture(temp_dir)

    mat_list = [
        _make_material("Mat_Skin",    (0.90, 0.56, 0.40, 1.0), 0.00, 0.62, 0.28, tex_skin),
        _make_material("Mat_Hair",    (0.68, 0.14, 0.03, 1.0), 0.00, 0.46, 0.54, tex_hair, normal_image=tex_hair_norm, normal_strength=0.68),
        _make_material("Mat_EyeWhite",(0.95, 0.96, 0.98, 1.0), 0.00, 0.14, 0.58, None),
        _make_material("Mat_EyeDark", (0.08, 0.30, 0.16, 1.0), 0.00, 0.10, 0.68, tex_eye),
        _make_material("Mat_Dress",   (0.05, 0.09, 0.36, 1.0), 0.00, 0.78, 0.22, tex_dress),
        _make_material("Mat_Shoes",   (0.46, 0.022, 0.025, 1.0), 0.00, 0.30, 0.52, None),
        _make_material("Mat_Gold",    (0.86, 0.56, 0.10, 1.0), 0.90, 0.24, 0.58, tex_gold, mr_image=tex_gold_mr),
        _make_material("Mat_Lizard",  (0.12, 0.56, 0.12, 1.0), 0.00, 0.48, 0.36, tex_liz),
    ]
    assert len(mat_list) <= MAX_MATERIALS, f"Too many materials: {len(mat_list)}"
    mat_index = {m.name: i for i, m in enumerate(mat_list)}
    return mat_list, mat_index


# ---------------------------------------------------------------------------
# Skeleton Definition (facing -Y, +X = character Left, +Z = Up)
# ---------------------------------------------------------------------------

def _arm_point(side: int, dist_from_shoulder: float) -> Tuple[float, float, float]:
    rad = math.radians(ARM_TILT_DEG)
    x = side * (SHOULDER_X + dist_from_shoulder * math.cos(rad))
    z = SHOULDER_Z - dist_from_shoulder * math.sin(rad)
    return (x, 0.0, z)


def build_bone_defs() -> List[Tuple[str, Optional[str], Tuple[float, float, float], Tuple[float, float, float]]]:
    h = HIP_HEIGHT
    defs: List[Tuple[str, Optional[str], Tuple[float, float, float], Tuple[float, float, float]]] = [
        ("Root", None, (0.0, 0.0, 0.0), (0.0, 0.0, 0.18)),
        ("Hips", "Root", (0.0, 0.0, h), (0.0, 0.0, 1.03)),
        ("Spine", "Hips", (0.0, 0.0, 1.03), (0.0, 0.0, 1.16)),
        ("Chest", "Spine", (0.0, 0.0, 1.16), (0.0, 0.0, 1.29)),
        ("UpperChest", "Chest", (0.0, 0.0, 1.29), (0.0, 0.0, 1.41)),
        ("Neck", "UpperChest", (0.0, 0.0, 1.41), (0.0, 0.0, 1.495)),
        ("Head", "Neck", (0.0, 0.0, 1.495), (0.0, 0.0, 1.725)),
        ("LeftEye", "Head", (0.036, -0.072, 1.608), (0.036, -0.105, 1.608)),
        ("RightEye", "Head", (-0.036, -0.072, 1.608), (-0.036, -0.105, 1.608)),
    ]

    for side, prefix in ((1, "Left"), (-1, "Right")):
        sh_head = (side * 0.062, 0.0, 1.374)
        sh_tail = (side * SHOULDER_X, 0.0, SHOULDER_Z)
        elbow = _arm_point(side, 0.258)
        wrist = _arm_point(side, 0.488)
        hand_tip = _arm_point(side, 0.618)
        defs.extend([
            (f"{prefix}Shoulder", "UpperChest", sh_head, sh_tail),
            (f"{prefix}UpperArm", f"{prefix}Shoulder", sh_tail, elbow),
            (f"{prefix}LowerArm", f"{prefix}UpperArm", elbow, wrist),
            (f"{prefix}Hand", f"{prefix}LowerArm", wrist, hand_tip),
        ])

        hip_x = side * 0.098
        defs.extend([
            (f"{prefix}UpperLeg", "Hips", (hip_x, 0.0, 0.895), (hip_x, 0.0, 0.495)),
            (f"{prefix}LowerLeg", f"{prefix}UpperLeg", (hip_x, 0.0, 0.495), (hip_x, 0.020, 0.092)),
            (f"{prefix}Foot", f"{prefix}LowerLeg", (hip_x, 0.020, 0.092), (hip_x, -0.088, 0.030)),
            (f"{prefix}Toes", f"{prefix}Foot", (hip_x, -0.088, 0.030), (hip_x, -0.158, 0.026)),
        ])

    lo = LIZ_ORIGIN
    defs.extend([
        ("Liz_Root", "LeftShoulder", (lo.x, lo.y + 0.020, lo.z), (lo.x, lo.y + 0.020, lo.z + 0.030)),
        ("Liz_Body", "Liz_Root", (lo.x, lo.y + 0.045, lo.z + 0.024), (lo.x - 0.008, lo.y - 0.032, lo.z + 0.040)),
        ("Liz_Head", "Liz_Body", (lo.x - 0.008, lo.y - 0.032, lo.z + 0.040), (lo.x - 0.024, lo.y - 0.090, lo.z + 0.062)),
        ("Liz_Tail1", "Liz_Body", (lo.x, lo.y + 0.045, lo.z + 0.024), (lo.x + 0.015, lo.y + 0.105, lo.z + 0.028)),
        ("Liz_Tail2", "Liz_Tail1", (lo.x + 0.015, lo.y + 0.105, lo.z + 0.028), (lo.x + 0.026, lo.y + 0.130, lo.z + 0.062)),
    ])
    return defs


# ---------------------------------------------------------------------------
# Weight Functions
# ---------------------------------------------------------------------------

WeightFn = Callable[[Vector], Dict[str, float]]
UVFn = Callable[[Vector, Vector], Tuple[float, float]]


def smooth_step(edge0: float, edge1: float, x: float) -> float:
    if edge0 == edge1:
        return 0.0 if x < edge0 else 1.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def lerp_weights(a: Dict[str, float], b: Dict[str, float], t: float) -> Dict[str, float]:
    t = max(0.0, min(1.0, t))
    out: Dict[str, float] = {}
    for k, v in a.items():
        out[k] = out.get(k, 0.0) + v * (1.0 - t)
    for k, v in b.items():
        out[k] = out.get(k, 0.0) + v * t
    return out


def const_weight(bone: str) -> WeightFn:
    return lambda _p: {bone: 1.0}


def const_uv(u: float, v: float) -> UVFn:
    return lambda _p, _n: (u, v)


def torso_weight(p: Vector) -> Dict[str, float]:
    z = p.z
    if z < 1.00:
        t = smooth_step(0.92, 1.05, z)
        return lerp_weights({"Hips": 1.0}, {"Spine": 1.0}, t)
    if z < 1.15:
        t = smooth_step(1.06, 1.19, z)
        return lerp_weights({"Spine": 1.0}, {"Chest": 1.0}, t)
    if z < 1.29:
        t = smooth_step(1.20, 1.32, z)
        return lerp_weights({"Chest": 1.0}, {"UpperChest": 1.0}, t)
    if z < 1.42:
        return {"UpperChest": 1.0}
    t = smooth_step(1.39, 1.46, z)
    return lerp_weights({"UpperChest": 1.0}, {"Neck": 1.0}, t)


def skirt_weight(p: Vector) -> Dict[str, float]:
    hip_t = smooth_step(0.74, 0.99, p.z)
    lr_t = smooth_step(-0.08, 0.08, p.x)
    legs = lerp_weights({"RightUpperLeg": 1.0}, {"LeftUpperLeg": 1.0}, lr_t)
    knee_t = smooth_step(0.60, 0.44, p.z) * 0.25
    knees = lerp_weights({"RightLowerLeg": 1.0}, {"LeftLowerLeg": 1.0}, lr_t)
    legs = lerp_weights(legs, knees, knee_t)
    return lerp_weights(legs, {"Hips": 1.0}, hip_t)


def neck_weight(p: Vector) -> Dict[str, float]:
    z = p.z
    if z < 1.445:
        t = smooth_step(1.39, 1.46, z)
        return lerp_weights({"UpperChest": 1.0}, {"Neck": 1.0}, t)
    t = smooth_step(1.46, 1.525, z)
    return lerp_weights({"Neck": 1.0}, {"Head": 1.0}, t)


def make_arm_weight(side: int, prefix: str) -> WeightFn:
    def _fn(p: Vector) -> Dict[str, float]:
        rad = math.radians(ARM_TILT_DEG)
        dx = p.x * side - SHOULDER_X
        dz = -(p.z - SHOULDER_Z)
        along = dx * math.cos(rad) + dz * math.sin(rad)
        if along < 0.03:
            t = smooth_step(-0.035, 0.055, along)
            return lerp_weights({"UpperChest": 0.42, f"{prefix}Shoulder": 0.58}, {f"{prefix}UpperArm": 1.0}, t)
        if along < 0.29:
            t = smooth_step(0.228, 0.288, along)
            return lerp_weights({f"{prefix}UpperArm": 1.0}, {f"{prefix}LowerArm": 1.0}, t)
        t = smooth_step(0.462, 0.512, along)
        return lerp_weights({f"{prefix}LowerArm": 1.0}, {f"{prefix}Hand": 1.0}, t)
    return _fn


def make_leg_weight(prefix: str) -> WeightFn:
    def _fn(p: Vector) -> Dict[str, float]:
        z = p.z
        if z > 0.80:
            t = smooth_step(0.80, 0.93, z)
            return lerp_weights({f"{prefix}UpperLeg": 1.0}, {"Hips": 1.0}, t)
        if z > 0.43:
            t = smooth_step(0.44, 0.53, z)
            return lerp_weights({f"{prefix}LowerLeg": 1.0}, {f"{prefix}UpperLeg": 1.0}, t)
        if z > 0.06:
            t = smooth_step(0.075, 0.130, z)
            return lerp_weights({f"{prefix}Foot": 1.0}, {f"{prefix}LowerLeg": 1.0}, t)
        t = smooth_step(-0.115, -0.055, p.y)
        return lerp_weights({f"{prefix}Toes": 1.0}, {f"{prefix}Foot": 1.0}, t)
    return _fn


# ---------------------------------------------------------------------------
# UV Projection Helpers
# ---------------------------------------------------------------------------

def dress_sleeve_uv(side: int) -> UVFn:
    def _fn(p: Vector, _n: Vector) -> Tuple[float, float]:
        ang = math.atan2(p.z - SHOULDER_Z, -p.y)
        u = (0.22 if side > 0 else 0.72) + (ang / (2.0 * math.pi)) * 0.35
        v = 0.34 + max(0.0, min(1.0, abs(p.x) / 0.52)) * 0.52
        return (u % 1.0, v)
    return _fn


def skin_face_uv(p: Vector, _n: Vector) -> Tuple[float, float]:
    # Smoothly map face angles across [0.16..0.84] so back/side triangles stay strictly
    # in plain peach margin and NEVER interpolate across the lips or cheek blush!
    u = 0.50 + (p.x / 0.088) * 0.30
    if p.y > -0.025:
        u = 0.94 if p.x >= 0.0 else 0.06
    v = 0.58 + ((p.z - 1.608) / 0.095) * 0.32
    return (max(0.02, min(0.98, u)), max(0.02, min(0.98, v)))


def hair_sphere_uv(p: Vector, _n: Vector) -> Tuple[float, float]:
    # Smooth vertical height gradient with soft horizontal wrap so curls have zero box-UV seams
    v = max(0.05, min(0.95, (p.z - 1.50) / 0.35))
    ang = math.atan2(p.x, -p.y)
    u = (0.50 + ang / (2.0 * math.pi)) % 1.0
    return (u, v)


def eye_front_uv(cx: float, cz: float, rx: float, rz: float) -> UVFn:
    def _fn(p: Vector, _n: Vector) -> Tuple[float, float]:
        u = 0.50 + ((p.x - cx) / max(rx * 1.10, 1e-4)) * 0.36
        v = 0.62 + ((p.z - cz) / max(rz * 1.10, 1e-4)) * 0.36
        return (max(0.05, min(0.95, u)), max(0.24, min(0.98, v)))
    return _fn


def liz_uv(local_min_y: float = -0.10, local_max_y: float = 0.14, local_min_z: float = 0.00, local_max_z: float = 0.08) -> UVFn:
    def _fn(p: Vector, _n: Vector) -> Tuple[float, float]:
        u = 1.0 - (p.y - LIZ_ORIGIN.y - local_min_y) / max(local_max_y - local_min_y, 1e-4)
        v = (p.z - LIZ_ORIGIN.z - local_min_z) / max(local_max_z - local_min_z, 1e-4)
        return (max(0.02, min(0.98, u)), max(0.02, min(0.98, v)))
    return _fn


# ---------------------------------------------------------------------------
# Parallel-Transport Tube Helper (prevents leg/tail/hair-strand twists!)
# ---------------------------------------------------------------------------

def tube_rings(
    points: Sequence[Vector],
    radii: Sequence[float],
    n_seg: int = 10,
    flatten_ratio: float = 1.0,
) -> List[List[Vector]]:
    assert len(points) == len(radii) and len(points) >= 2
    tangents: List[Vector] = []
    for i in range(len(points)):
        if i == 0:
            t = points[1] - points[0]
        elif i == len(points) - 1:
            t = points[-1] - points[-2]
        else:
            t = points[i + 1] - points[i - 1]
        tangents.append(t.normalized() if t.length > 1e-6 else Vector((0.0, 0.0, 1.0)))

    t0 = tangents[0]
    ref = Vector((1.0, 0.0, 0.0)) if abs(t0.x) < 0.8 else Vector((0.0, 1.0, 0.0))
    n_vec = (ref - t0 * ref.dot(t0)).normalized()
    rings: List[List[Vector]] = []

    for i, (pt, rr, tang) in enumerate(zip(points, radii, tangents)):
        if i > 0:
            n_proj = n_vec - tang * n_vec.dot(tang)
            if n_proj.length > 1e-6:
                n_vec = n_proj.normalized()
        b_vec = tang.cross(n_vec).normalized()
        ring = []
        for s in range(n_seg):
            a = 2.0 * math.pi * s / n_seg
            ring.append(pt + n_vec * (math.cos(a) * rr) + b_vec * (math.sin(a) * rr * flatten_ratio))
        rings.append(ring)
    return rings


# ---------------------------------------------------------------------------
# BMesh Character Builder
# ---------------------------------------------------------------------------

class CharacterBuilder:
    def __init__(self, mat_index: Dict[str, int], bone_names: Sequence[str]):
        self.bm = bmesh.new()
        self.uv_layer = self.bm.loops.layers.uv.new("UVMap")
        self.deform_layer = self.bm.verts.layers.deform.new()
        self.mat_index = mat_index
        self.bone_group_idx = {name: i for i, name in enumerate(bone_names)}

    def _assign_weights(self, vert: bmesh.types.BMVert, weights: Dict[str, float]) -> None:
        total = sum(v for v in weights.values() if v > 1e-5)
        if total <= 0.0:
            return
        dvert = vert[self.deform_layer]
        top = sorted(((k, v) for k, v in weights.items() if v > 1e-5), key=lambda kv: kv[1], reverse=True)[:4]
        top_sum = sum(v for _, v in top)
        for name, val in top:
            gidx = self.bone_group_idx.get(name)
            if gidx is not None:
                dvert[gidx] = val / top_sum

    def _finalize_faces(
        self,
        faces: List[bmesh.types.BMFace],
        mat_name: str,
        smooth: bool = True,
        uv_fn: Optional[UVFn] = None,
        uv_scale: float = 1.0,
    ) -> None:
        midx = self.mat_index[mat_name]
        for f in faces:
            f.material_index = midx
            f.smooth = smooth
            f.normal_update()
            n = f.normal
            ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
            for loop in f.loops:
                co = loop.vert.co
                if uv_fn is not None:
                    loop[self.uv_layer].uv = uv_fn(co, n)
                else:
                    if az >= ax and az >= ay:
                        u, v = co.x * uv_scale, co.y * uv_scale
                    elif ax >= ay:
                        u, v = co.y * uv_scale, co.z * uv_scale
                    else:
                        u, v = co.x * uv_scale, co.z * uv_scale
                    loop[self.uv_layer].uv = (u, v)

    def add_loft(
        self,
        rings: Sequence[Sequence[Vector]],
        mat_name: str,
        weight_fn: WeightFn,
        cap_start: bool = True,
        cap_end: bool = True,
        smooth: bool = True,
        close_ring: bool = True,
        uv_fn: Optional[UVFn] = None,
        ring_uv: bool = False,
        uv_v_range: Tuple[float, float] = (0.0, 1.0),
    ) -> None:
        assert len(rings) >= 2
        n_seg = len(rings[0])
        bm_rings: List[List[bmesh.types.BMVert]] = []
        for ring in rings:
            assert len(ring) == n_seg
            row: List[bmesh.types.BMVert] = []
            for p in ring:
                v = self.bm.verts.new(p)
                self._assign_weights(v, weight_fn(p))
                row.append(v)
            bm_rings.append(row)

        faces: List[bmesh.types.BMFace] = []
        face_uvs: List[List[Tuple[float, float]]] = []
        n_rings = len(bm_rings)
        v0, v1 = uv_v_range

        for r in range(n_rings - 1):
            r0 = bm_rings[r]
            r1 = bm_rings[r + 1]
            vr0 = v0 + (v1 - v0) * (r / (n_rings - 1))
            vr1 = v0 + (v1 - v0) * ((r + 1) / (n_rings - 1))
            count = n_seg if close_ring else n_seg - 1
            for i in range(count):
                j = (i + 1) % n_seg
                try:
                    f = self.bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
                    faces.append(f)
                    if ring_uv:
                        ui = i / n_seg
                        uj = (i + 1) / n_seg
                        face_uvs.append([(ui, vr0), (uj, vr0), (uj, vr1), (ui, vr1)])
                except ValueError:
                    pass

        if cap_start and close_ring and n_seg >= 3:
            center_co = sum((v.co for v in bm_rings[0]), Vector((0.0, 0.0, 0.0))) / n_seg
            cv = self.bm.verts.new(center_co)
            self._assign_weights(cv, weight_fn(center_co))
            for i in range(n_seg):
                j = (i + 1) % n_seg
                try:
                    f = self.bm.faces.new((bm_rings[0][j], bm_rings[0][i], cv))
                    faces.append(f)
                    if ring_uv:
                        ui = i / n_seg
                        uj = (i + 1) / n_seg
                        face_uvs.append([(uj, v0), (ui, v0), ((ui + uj) * 0.5, v0)])
                except ValueError:
                    pass

        if cap_end and close_ring and n_seg >= 3:
            center_co = sum((v.co for v in bm_rings[-1]), Vector((0.0, 0.0, 0.0))) / n_seg
            cv = self.bm.verts.new(center_co)
            self._assign_weights(cv, weight_fn(center_co))
            for i in range(n_seg):
                j = (i + 1) % n_seg
                try:
                    f = self.bm.faces.new((bm_rings[-1][i], bm_rings[-1][j], cv))
                    faces.append(f)
                    if ring_uv:
                        ui = i / n_seg
                        uj = (i + 1) / n_seg
                        face_uvs.append([(ui, v1), (uj, v1), ((ui + uj) * 0.5, v1)])
                except ValueError:
                    pass

        if faces:
            # Assign material, smooth shading, and UVs BEFORE recalc_face_normals so any
            # flipped faces carry their exact per-corner UV coordinates cleanly!
            if ring_uv and len(face_uvs) == len(faces):
                midx = self.mat_index[mat_name]
                for f, uvs in zip(faces, face_uvs):
                    f.material_index = midx
                    f.smooth = smooth
                    for loop, uv in zip(f.loops, uvs):
                        loop[self.uv_layer].uv = uv
                bmesh.ops.recalc_face_normals(self.bm, faces=faces)
            else:
                bmesh.ops.recalc_face_normals(self.bm, faces=faces)
                self._finalize_faces(faces, mat_name, smooth=smooth, uv_fn=uv_fn)

    def add_ellipsoid(
        self,
        center: Tuple[float, float, float],
        radii: Tuple[float, float, float],
        mat_name: str,
        weight_fn: WeightFn,
        u_segments: int = 16,
        v_segments: int = 12,
        rot_matrix: Optional[Matrix] = None,
        smooth: bool = True,
        uv_fn: Optional[UVFn] = None,
    ) -> None:
        geom = bmesh.ops.create_uvsphere(
            self.bm,
            u_segments=u_segments,
            v_segments=v_segments,
            radius=1.0,
        )
        verts = geom["verts"]
        c = Vector(center)
        rx, ry, rz = radii
        for v in verts:
            p = Vector((v.co.x * rx, v.co.y * ry, v.co.z * rz))
            if rot_matrix is not None:
                p = rot_matrix @ p
            v.co = c + p
            self._assign_weights(v, weight_fn(v.co))
        faces = list({f for v in verts for f in v.link_faces})
        bmesh.ops.recalc_face_normals(self.bm, faces=faces)
        self._finalize_faces(faces, mat_name, smooth=smooth, uv_fn=uv_fn)

    def add_torus(
        self,
        center: Tuple[float, float, float],
        major_r: float,
        minor_r: float,
        mat_name: str,
        weight_fn: WeightFn,
        major_seg: int = 20,
        minor_seg: int = 8,
        rot_matrix: Optional[Matrix] = None,
        smooth: bool = True,
        uv_fn: Optional[UVFn] = None,
    ) -> None:
        c = Vector(center)
        rings: List[List[bmesh.types.BMVert]] = []
        for i in range(major_seg):
            theta = 2.0 * math.pi * i / major_seg
            ct, st = math.cos(theta), math.sin(theta)
            row: List[bmesh.types.BMVert] = []
            for j in range(minor_seg):
                phi = 2.0 * math.pi * j / minor_seg
                cp, sp = math.cos(phi), math.sin(phi)
                rr = major_r + minor_r * cp
                p = Vector((rr * ct, rr * st, minor_r * sp))
                if rot_matrix is not None:
                    p = rot_matrix @ p
                v = self.bm.verts.new(c + p)
                self._assign_weights(v, weight_fn(v.co))
                row.append(v)
            rings.append(row)

        faces: List[bmesh.types.BMFace] = []
        for i in range(major_seg):
            ni = (i + 1) % major_seg
            for j in range(minor_seg):
                nj = (j + 1) % minor_seg
                try:
                    faces.append(self.bm.faces.new((rings[i][j], rings[ni][j], rings[ni][nj], rings[i][nj])))
                except ValueError:
                    pass
        if faces:
            bmesh.ops.recalc_face_normals(self.bm, faces=faces)
            self._finalize_faces(faces, mat_name, smooth=smooth, uv_fn=uv_fn)

    def add_star(
        self,
        center: Tuple[float, float, float],
        r_outer: float,
        r_inner: float,
        depth: float,
        mat_name: str,
        weight_fn: WeightFn,
        rot_matrix: Optional[Matrix] = None,
        uv_fn: Optional[UVFn] = None,
    ) -> None:
        c = Vector(center)
        front_c = Vector((0.0, -depth * 0.65, 0.0))
        back_c = Vector((0.0, depth * 0.55, 0.0))
        if rot_matrix is not None:
            front_c = rot_matrix @ front_c
            back_c = rot_matrix @ back_c
        vf = self.bm.verts.new(c + front_c)
        vb = self.bm.verts.new(c + back_c)
        self._assign_weights(vf, weight_fn(vf.co))
        self._assign_weights(vb, weight_fn(vb.co))

        rim: List[bmesh.types.BMVert] = []
        for i in range(10):
            ang = math.pi * 0.5 + i * math.pi / 5.0
            rr = r_outer if i % 2 == 0 else r_inner
            p = Vector((math.cos(ang) * rr, 0.0, math.sin(ang) * rr))
            if rot_matrix is not None:
                p = rot_matrix @ p
            v = self.bm.verts.new(c + p)
            self._assign_weights(v, weight_fn(v.co))
            rim.append(v)

        faces: List[bmesh.types.BMFace] = []
        for i in range(10):
            ni = (i + 1) % 10
            try:
                faces.append(self.bm.faces.new((vf, rim[i], rim[ni])))
                faces.append(self.bm.faces.new((vb, rim[ni], rim[i])))
            except ValueError:
                pass
        if faces:
            bmesh.ops.recalc_face_normals(self.bm, faces=faces)
            self._finalize_faces(faces, mat_name, smooth=False, uv_fn=uv_fn)

    def add_heart(
        self,
        center: Tuple[float, float, float],
        scale: float,
        depth: float,
        mat_name: str,
        weight_fn: WeightFn,
        rot_matrix: Optional[Matrix] = None,
        uv_fn: Optional[UVFn] = None,
        n_seg: int = 18,
    ) -> None:
        """Cute puffy 3D heart charm."""
        c = Vector(center)
        front_c = Vector((0.0, -depth * 0.7, 0.0))
        back_c = Vector((0.0, depth * 0.7, 0.0))
        if rot_matrix is not None:
            front_c = rot_matrix @ front_c
            back_c = rot_matrix @ back_c
        vf = self.bm.verts.new(c + front_c)
        vb = self.bm.verts.new(c + back_c)
        self._assign_weights(vf, weight_fn(vf.co))
        self._assign_weights(vb, weight_fn(vb.co))

        rim: List[bmesh.types.BMVert] = []
        for i in range(n_seg):
            t = 2.0 * math.pi * i / n_seg
            hx = 16.0 * (math.sin(t) ** 3) / 16.0
            hz = (13.0 * math.cos(t) - 5.0 * math.cos(2.0 * t) - 2.0 * math.cos(3.0 * t) - math.cos(4.0 * t)) / 16.0
            p = Vector((hx * scale, 0.0, hz * scale))
            if rot_matrix is not None:
                p = rot_matrix @ p
            v = self.bm.verts.new(c + p)
            self._assign_weights(v, weight_fn(v.co))
            rim.append(v)

        faces: List[bmesh.types.BMFace] = []
        for i in range(n_seg):
            ni = (i + 1) % n_seg
            try:
                faces.append(self.bm.faces.new((vf, rim[i], rim[ni])))
                faces.append(self.bm.faces.new((vb, rim[ni], rim[i])))
            except ValueError:
                pass
        if faces:
            bmesh.ops.recalc_face_normals(self.bm, faces=faces)
            self._finalize_faces(faces, mat_name, smooth=True, uv_fn=uv_fn)

    def add_box(
        self,
        center: Tuple[float, float, float],
        size: Tuple[float, float, float],
        mat_name: str,
        weight_fn: WeightFn,
        rot_matrix: Optional[Matrix] = None,
        bevel_width: float = 0.0,
        smooth: bool = False,
        uv_fn: Optional[UVFn] = None,
    ) -> None:
        geom = bmesh.ops.create_cube(self.bm, size=1.0)
        verts = geom["verts"]
        sx, sy, sz = size
        for v in verts:
            p = Vector((v.co.x * sx, v.co.y * sy, v.co.z * sz))
            if rot_matrix is not None:
                p = rot_matrix @ p
            v.co = Vector(center) + p

        extra_faces = set()
        if bevel_width > 0.0:
            edges = list({e for v in verts for e in v.link_edges})
            res = bmesh.ops.bevel(
                self.bm,
                geom=edges,
                offset=bevel_width,
                segments=2,
                affect="EDGES",
                clamp_overlap=True,
            )
            verts = list({v for v in verts if v.is_valid} | {g for g in res["verts"] if g.is_valid})
            extra_faces = {f for f in res.get("faces", []) if f.is_valid}

        for v in verts:
            if v.is_valid:
                self._assign_weights(v, weight_fn(v.co))
        faces = list({f for v in verts if v.is_valid for f in v.link_faces} | extra_faces)
        bmesh.ops.recalc_face_normals(self.bm, faces=faces)
        self._finalize_faces(faces, mat_name, smooth=smooth, uv_fn=uv_fn)

    def build_to_object(self, name: str, materials: Sequence[bpy.types.Material], bone_names: Sequence[str]) -> bpy.types.Object:
        mesh = bpy.data.meshes.new(name)
        self.bm.to_mesh(mesh)
        self.bm.free()
        for mat in materials:
            mesh.materials.append(mat)
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.collection.objects.link(obj)
        for bname in bone_names:
            obj.vertex_groups.new(name=bname)
        return obj


def oval_ring(
    cx: float,
    cy: float,
    cz: float,
    rx: float,
    ry: float,
    n: int = 24,
    squircle: float = 0.0,
    front_bias: float = 0.0,
    pleat_amp: float = 0.0,
    pleat_count: int = 12,
) -> List[Vector]:
    pts: List[Vector] = []
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        sa = math.cos(ang)  # +1 back (+Y), -1 front (-Y)
        ca = math.sin(ang)  # +1 left (+X), -1 right (-X)
        if squircle > 0.0:
            p = 1.0 - 0.30 * squircle
            ca_s = math.copysign(abs(ca) ** p, ca)
            sa_s = math.copysign(abs(sa) ** p, sa)
        else:
            ca_s, sa_s = ca, sa
        pleat = 1.0 + pleat_amp * math.cos(ang * pleat_count)
        y = sa_s * ry * pleat
        if front_bias != 0.0 and sa < 0.0:
            y *= 1.0 + front_bias * (-sa)
        pts.append(Vector((cx + ca_s * rx * pleat, cy + y, cz)))
    return pts


def arm_ring(side: int, along: float, ry: float, rz: float, n: int = 16, y_off: float = 0.0, z_off: float = 0.0) -> List[Vector]:
    rad = math.radians(ARM_TILT_DEG)
    axis = Vector((side * math.cos(rad), 0.0, -math.sin(rad)))
    up = Vector((side * math.sin(rad), 0.0, math.cos(rad)))
    fwd = Vector((0.0, -1.0, 0.0))
    origin = Vector((side * SHOULDER_X, 0.0, SHOULDER_Z)) + axis * along + fwd * (-y_off) + up * z_off

    pts: List[Vector] = []
    for i in range(n):
        ang = 2.0 * math.pi * i / n
        pts.append(origin + fwd * (math.cos(ang) * ry) + up * (math.sin(ang) * rz))
    return pts


# ---------------------------------------------------------------------------
# Build Liz the Chameleon (on Left Shoulder, sleek crest, twist-free legs!)
# ---------------------------------------------------------------------------

def build_liz(cb: CharacterBuilder) -> None:
    yaw = Matrix.Rotation(math.radians(-18.0), 3, "Z")
    lo = LIZ_ORIGIN

    def to_world(lx: float, ly: float, lz: float) -> Vector:
        return lo + (yaw @ Vector((lx, ly, lz)))

    def liz_body_w(p: Vector) -> Dict[str, float]:
        d = yaw.inverted() @ (p - lo)
        if d.y < -0.025:
            t = smooth_step(-0.015, -0.045, d.y)
            return lerp_weights({"Liz_Body": 1.0}, {"Liz_Head": 1.0}, t)
        if d.y > 0.045:
            t = smooth_step(0.038, 0.072, d.y)
            return lerp_weights({"Liz_Body": 1.0}, {"Liz_Tail1": 1.0}, t)
        return {"Liz_Body": 1.0}

    def liz_tail_w(p: Vector) -> Dict[str, float]:
        d = yaw.inverted() @ (p - lo)
        t = smooth_step(0.088, 0.118, d.y)
        return lerp_weights({"Liz_Tail1": 1.0}, {"Liz_Tail2": 1.0}, t)

    uv_liz = liz_uv()
    uv_pupil = const_uv(0.10, 0.10)

    # 1) Plump cute lizard torso
    body_specs = [
        (0.068, 0.022, 0.012, 0.011),
        (0.046, 0.029, 0.024, 0.021),
        (0.016, 0.035, 0.031, 0.026),
        (-0.014, 0.038, 0.028, 0.024),
        (-0.038, 0.042, 0.020, 0.019),
    ]
    body_rings = []
    for ly, lz, rx, rz in body_specs:
        ring = []
        for i in range(16):
            a = 2.0 * math.pi * i / 16
            ring.append(to_world(math.sin(a) * rx, ly, lz + math.cos(a) * rz))
        body_rings.append(ring)
    cb.add_loft(body_rings, "Mat_Lizard", liz_body_w, uv_fn=uv_liz)

    # 2) Playful coiled chameleon spiral tail (parallel transport -> zero twist!)
    tail_pts: List[Vector] = []
    tail_radii: List[float] = []
    n_tail = 24
    for k in range(n_tail):
        t = k / (n_tail - 1)
        if t < 0.34:
            u = t / 0.34
            lx, ly, lz = 0.010 * u, 0.064 + 0.056 * u, 0.022 + 0.008 * u
        else:
            u = (t - 0.34) / 0.66
            ang = -math.pi * 0.5 + u * math.pi * 2.2
            rad_s = 0.030 * (1.0 - 0.56 * u)
            lx = 0.010 + 0.016 * u
            ly = 0.120 + math.cos(ang) * rad_s
            lz = 0.060 + math.sin(ang) * rad_s
        tail_pts.append(to_world(lx, ly, lz))
        tail_radii.append(0.0125 * (1.0 - 0.72 * t))
    cb.add_loft(tube_rings(tail_pts, tail_radii, n_seg=10), "Mat_Lizard", liz_tail_w, uv_fn=uv_liz)

    # 3) Cute broad smiling chameleon head + sleek swept-back triangular casque crest
    head_center = to_world(0.0, -0.065, 0.056)
    head_rot = yaw @ Matrix.Rotation(math.radians(-10.0), 3, "X")
    cb.add_ellipsoid(tuple(head_center), (0.029, 0.037, 0.025), "Mat_Lizard", const_weight("Liz_Head"), u_segments=16, v_segments=12, rot_matrix=head_rot, uv_fn=uv_liz)

    # Sleek tapered chameleon crest fin (sweeping backward from crown -> nape, NOT round ear!)
    crest_specs = [
        (-0.058, 0.072, 0.010, 0.007),
        (-0.045, 0.081, 0.011, 0.013),
        (-0.031, 0.080, 0.008, 0.010),
        (-0.019, 0.066, 0.005, 0.005),
    ]
    crest_rings = []
    for ly, lz, rx, rz in crest_specs:
        ring = []
        for i in range(10):
            a = 2.0 * math.pi * i / 10
            ring.append(to_world(math.sin(a) * rx, ly, lz + math.cos(a) * rz))
        crest_rings.append(ring)
    cb.add_loft(crest_rings, "Mat_Lizard", const_weight("Liz_Head"), uv_fn=uv_liz)

    # Cute dorsal ridge bumps
    for ly, lz, br in [(0.044, 0.050, 0.0052), (0.026, 0.058, 0.0062), (0.006, 0.062, 0.0065), (-0.012, 0.062, 0.0058)]:
        bp = to_world(0.0, ly, lz)
        cb.add_ellipsoid(tuple(bp), (br * 0.65, br * 1.15, br * 1.10), "Mat_Lizard", liz_body_w, u_segments=8, v_segments=6, rot_matrix=yaw, uv_fn=uv_liz)

    # Cute bulging chameleon turret eyes
    for s in (1, -1):
        lid_p = to_world(s * 0.023, -0.068, 0.065)
        cb.add_ellipsoid(tuple(lid_p), (0.0125, 0.0125, 0.0125), "Mat_Lizard", const_weight("Liz_Head"), u_segments=12, v_segments=8, rot_matrix=yaw, uv_fn=uv_liz)
        eye_p = to_world(s * 0.030, -0.072, 0.066)
        cb.add_ellipsoid(tuple(eye_p), (0.0080, 0.0084, 0.0084), "Mat_EyeWhite", const_weight("Liz_Head"), u_segments=12, v_segments=8)
        pup_p = to_world(s * 0.0355, -0.0755, 0.067)
        cb.add_ellipsoid(tuple(pup_p), (0.0042, 0.0044, 0.0045), "Mat_EyeDark", const_weight("Liz_Head"), u_segments=8, v_segments=6, uv_fn=uv_pupil)

    # Smooth continuous cute happy smile curve around Liz's snout
    smile_pts = []
    for k in range(11):
        t = (k / 10.0) * 2.0 - 1.0  # -1..+1
        lx = 0.024 * t
        ly = -0.099 + 0.022 * (t ** 2)
        lz = 0.045 + 0.006 * (t ** 2)
        smile_pts.append(to_world(lx, ly, lz))
    cb.add_loft(tube_rings(smile_pts, [0.0018] * len(smile_pts), n_seg=6), "Mat_EyeDark", const_weight("Liz_Head"), uv_fn=uv_pupil)

    # 4) Four sturdy bent legs with parallel transport & fanned toes planted firmly on shoulder!
    leg_anchors = [
        # (hip, knee, ankle, foot_pad_center)
        ((0.020, -0.018, 0.026), (0.042, -0.026, 0.020), (0.038, -0.028, -0.010), (0.040, -0.032, -0.012)),
        ((-0.020, -0.018, 0.026), (-0.042, -0.026, 0.020), (-0.036, -0.028, -0.008), (-0.038, -0.032, -0.010)),
        ((0.020, 0.036, 0.022), (0.038, 0.044, 0.016), (0.032, 0.042, -0.014), (0.034, 0.040, -0.016)),
        ((-0.020, 0.036, 0.022), (-0.038, 0.044, 0.016), (-0.032, 0.042, -0.010), (-0.034, 0.040, -0.012)),
    ]
    for hip_l, knee_l, ankle_l, pad_l in leg_anchors:
        pts = [to_world(*hip_l), to_world(*knee_l), to_world(*ankle_l)]
        cb.add_loft(tube_rings(pts, [0.0086, 0.0074, 0.0064], n_seg=8), "Mat_Lizard", liz_body_w, uv_fn=uv_liz)
        pw = to_world(*pad_l)
        cb.add_ellipsoid(tuple(pw), (0.011, 0.013, 0.0055), "Mat_Lizard", liz_body_w, u_segments=10, v_segments=6, rot_matrix=yaw, uv_fn=uv_liz)
        # Cute little splayed toes gripping the shoulder
        side_s = 1.0 if pad_l[0] > 0 else -1.0
        for ta in (-0.35, 0.0, 0.35):
            tp = to_world(pad_l[0] + side_s * 0.008 * math.cos(ta), pad_l[1] - 0.009 + 0.009 * math.sin(ta), pad_l[2] - 0.001)
            cb.add_ellipsoid(tuple(tp), (0.0045, 0.0062, 0.0040), "Mat_Lizard", liz_body_w, u_segments=6, v_segments=6, rot_matrix=yaw, uv_fn=uv_liz)


# ---------------------------------------------------------------------------
# Build Ms. Frizzle (20s) Mesh
# ---------------------------------------------------------------------------

def build_character_mesh(materials: List[bpy.types.Material], mat_index: Dict[str, int], bone_names: List[str]) -> Tuple[bpy.types.Object, float]:
    cb = CharacterBuilder(mat_index, bone_names)

    uv_cream = const_uv(0.25, 0.10)       # crisp ivory Peter Pan collar, cuffs, socks
    uv_indigo = const_uv(0.75, 0.10)      # solid royal indigo belt, inner skirt
    uv_skin_plain = const_uv(0.06, 0.06)  # plain peach skin
    uv_lash = const_uv(0.10, 0.10)        # dark espresso lash corner of Tex_Eye
    uv_gold = const_uv(0.25, 0.50)        # metallic gold half of Tex_Gold
    uv_pink_hot = const_uv(0.75, 0.17)    # bubblegum rose-pink enamel charm
    uv_pink_soft = const_uv(0.75, 0.50)   # pastel blush pink enamel charm
    uv_pink_berry = const_uv(0.75, 0.83)  # vibrant magenta-berry pink enamel charm

    # -----------------------------------------------------------------------
    # 1) Cosmic Solar-System Fit-and-Flare Dress
    # -----------------------------------------------------------------------
    bodice_profile = [
        (1.015, 0.002, 0.118, 0.088, 0.18, 0.06),
        (1.080, 0.000, 0.124, 0.092, 0.18, 0.09),
        (1.165, -0.006, 0.144, 0.104, 0.22, 0.16),
        (1.245, -0.010, 0.156, 0.112, 0.22, 0.20),
        (1.320, -0.004, 0.160, 0.104, 0.28, 0.12),
        (1.380, 0.002, 0.162, 0.094, 0.34, 0.04),
        (1.418, 0.006, 0.118, 0.080, 0.20, 0.00),
        (1.434, 0.008, 0.072, 0.066, 0.10, 0.00),
    ]
    bodice_rings = [oval_ring(0.0, cy, z, rx, ry, n=28, squircle=sq, front_bias=fb) for z, cy, rx, ry, sq, fb in bodice_profile]
    cb.add_loft(bodice_rings, "Mat_Dress", torso_weight, ring_uv=True, uv_v_range=(0.64, 0.96))

    # Full flared knee/midi skirt with gentle pleats & gold hem ribbon!
    skirt_profile = [
        (0.505, 0.010, 0.358, 0.298, 0.048),
        (0.575, 0.009, 0.340, 0.280, 0.044),
        (0.675, 0.008, 0.298, 0.238, 0.036),
        (0.775, 0.006, 0.244, 0.188, 0.026),
        (0.875, 0.004, 0.190, 0.144, 0.015),
        (0.955, 0.003, 0.148, 0.110, 0.006),
        (1.022, 0.002, 0.122, 0.092, 0.000),
    ]
    skirt_rings = [oval_ring(0.0, cy, z, rx, ry, n=48, pleat_amp=pa, pleat_count=12) for z, cy, rx, ry, pa in skirt_profile]
    cb.add_loft(skirt_rings, "Mat_Dress", skirt_weight, cap_start=False, cap_end=False, ring_uv=True, uv_v_range=(0.205, 0.68))

    inner_skirt_rings = [
        oval_ring(0.0, 0.010, 0.508, 0.346, 0.286, n=48, pleat_amp=0.045, pleat_count=12),
        oval_ring(0.0, 0.008, 0.620, 0.300, 0.240, n=48, pleat_amp=0.036, pleat_count=12),
        oval_ring(0.0, 0.004, 0.800, 0.200, 0.150, n=48, pleat_amp=0.014, pleat_count=12),
    ]
    cb.add_loft(inner_skirt_rings, "Mat_Dress", skirt_weight, cap_start=False, cap_end=True, uv_fn=uv_indigo)

    # Solid royal indigo waist sash/belt + shiny gold buckle
    belt_rings = [
        oval_ring(0.0, 0.002, 0.990, 0.132, 0.099, n=28, squircle=0.20, front_bias=0.06),
        oval_ring(0.0, 0.002, 1.044, 0.128, 0.096, n=28, squircle=0.20, front_bias=0.06),
    ]
    cb.add_loft(belt_rings, "Mat_Dress", torso_weight, smooth=True, uv_fn=uv_indigo)
    cb.add_box((0.0, -0.106, 1.017), (0.048, 0.016, 0.040), "Mat_Gold", const_weight("Spine"), bevel_width=0.004, smooth=True, uv_fn=uv_gold)

    # Crisp raised ivory-white Peter Pan collar (sits clearly proud of the bodice!)
    collar_pts = []
    n_col = 32
    for i in range(n_col):
        ang = 2.0 * math.pi * i / n_col
        sa = math.cos(ang)  # +1 back, -1 front
        ca = math.sin(ang)
        front_dip = 0.018 * max(0.0, -sa) * (1.0 - math.exp(-((abs(ca)) / 0.20) ** 2))
        back_rise = 0.008 * max(0.0, sa)
        r_in_x, r_in_y = 0.058, 0.058
        r_out_x, r_out_y = 0.134, 0.126
        collar_pts.append((ca, sa, r_in_x, r_in_y, r_out_x, r_out_y, front_dip, back_rise))

    collar_rings = [
        [Vector((ca * r_in_x, 0.004 + sa * r_in_y, 1.448 + br * 0.5)) for ca, sa, r_in_x, r_in_y, r_out_x, r_out_y, fd, br in collar_pts],
        [Vector((ca * r_out_x, -0.008 + sa * r_out_y, 1.416 - fd + br * 0.2)) for ca, sa, r_in_x, r_in_y, r_out_x, r_out_y, fd, br in collar_pts],
        [Vector((ca * (r_out_x - 0.005), -0.008 + sa * (r_out_y - 0.005), 1.404 - fd)) for ca, sa, r_in_x, r_in_y, r_out_x, r_out_y, fd, br in collar_pts],
        [Vector((ca * (r_in_x + 0.002), 0.004 + sa * (r_in_y + 0.002), 1.434)) for ca, sa, r_in_x, r_in_y, r_out_x, r_out_y, fd, br in collar_pts],
    ]
    cb.add_loft(collar_rings, "Mat_Dress", const_weight("UpperChest"), cap_start=False, cap_end=False, smooth=True, uv_fn=uv_cream)

    # Gold ringed-planet (Saturn!) brooch with crisp diagonal ring!
    brooch_p = (0.0, -0.118, 1.374)
    cb.add_ellipsoid(brooch_p, (0.015, 0.011, 0.015), "Mat_Gold", const_weight("UpperChest"), u_segments=14, v_segments=10, uv_fn=uv_gold)
    brooch_ring_rot = Matrix.Rotation(math.radians(-24.0), 3, "Y") @ Matrix.Rotation(math.radians(22.0), 3, "X")
    cb.add_torus(brooch_p, 0.028, 0.0038, "Mat_Gold", const_weight("UpperChest"), major_seg=22, minor_seg=6, rot_matrix=brooch_ring_rot, uv_fn=uv_gold)

    # -----------------------------------------------------------------------
    # 2) Legs, Crisp Ivory Ankle Socks & Classic Cherry-Red Mary Janes
    # -----------------------------------------------------------------------
    for side, prefix in ((1, "Left"), (-1, "Right")):
        leg_x = side * 0.098
        leg_w = make_leg_weight(prefix)

        leg_profile = [
            (0.155, 0.014, 0.039, 0.042),
            (0.250, 0.018, 0.049, 0.052),
            (0.355, 0.020, 0.056, 0.058),
            (0.455, 0.010, 0.054, 0.056),
            (0.545, 0.000, 0.058, 0.060),
            (0.680, 0.000, 0.072, 0.074),
            (0.840, 0.004, 0.082, 0.084),
        ]
        leg_rings = [oval_ring(leg_x, cy, z, rx, ry, n=20) for z, cy, rx, ry in leg_profile]
        cb.add_loft(leg_rings, "Mat_Skin", leg_w, uv_fn=uv_skin_plain)

        sock_profile = [
            (0.062, 0.014, 0.040, 0.044),
            (0.125, 0.015, 0.042, 0.045),
            (0.148, 0.015, 0.050, 0.053),
            (0.170, 0.014, 0.049, 0.052),
            (0.174, 0.014, 0.042, 0.045),
        ]
        sock_rings = [oval_ring(leg_x, cy, z, rx, ry, n=20) for z, cy, rx, ry in sock_profile]
        cb.add_loft(sock_rings, "Mat_Dress", leg_w, uv_fn=uv_cream)

        sole_rings = [
            oval_ring(leg_x, -0.052, 0.000, 0.049, 0.114, n=22, squircle=0.40, front_bias=-0.04),
            oval_ring(leg_x, -0.052, 0.020, 0.050, 0.116, n=22, squircle=0.40, front_bias=-0.04),
        ]
        cb.add_loft(sole_rings, "Mat_Shoes", leg_w, smooth=False)
        cb.add_box((leg_x, 0.032, 0.016), (0.056, 0.050, 0.032), "Mat_Shoes", leg_w, bevel_width=0.006, smooth=True)

        shoe_rings = [
            oval_ring(leg_x, -0.052, 0.018, 0.048, 0.112, n=22, squircle=0.30),
            oval_ring(leg_x, -0.048, 0.052, 0.046, 0.098, n=22, squircle=0.25),
            oval_ring(leg_x, -0.012, 0.080, 0.043, 0.068, n=22, squircle=0.18),
        ]
        cb.add_loft(shoe_rings, "Mat_Shoes", leg_w)

        strap_rot = Matrix.Rotation(math.radians(-18.0), 3, "X")
        cb.add_box((leg_x, -0.024, 0.072), (0.096, 0.022, 0.016), "Mat_Shoes", leg_w, rot_matrix=strap_rot, bevel_width=0.004, smooth=True)
        cb.add_box((leg_x + side * 0.049, -0.024, 0.073), (0.010, 0.020, 0.018), "Mat_Gold", leg_w, bevel_width=0.002, smooth=True, uv_fn=uv_gold)

    # -----------------------------------------------------------------------
    # 3) Arms: Smooth Puffed 3/4 Cosmic Sleeves, Ivory Cuffs & Graceful Hands
    # -----------------------------------------------------------------------
    for side, prefix in ((1, "Left"), (-1, "Right")):
        arm_w = make_arm_weight(side, prefix)

        # Broader, smoother rounded puffed shoulder cap blending naturally into sleeve!
        cb.add_ellipsoid(
            (side * 0.182, 0.0, 1.370),
            (0.078, 0.072, 0.064),
            "Mat_Dress",
            arm_w,
            u_segments=18,
            v_segments=12,
            uv_fn=dress_sleeve_uv(side),
        )

        # Smoothly tapered 3/4 sleeve emerging gently from puffed shoulder
        sleeve_profile = [
            (0.012, 0.062, 0.060),
            (0.075, 0.056, 0.055),
            (0.155, 0.047, 0.047),
            (0.245, 0.042, 0.043),
            (0.325, 0.044, 0.045),
        ]
        sleeve_rings = [arm_ring(side, a, ry, rz, n=18) for a, ry, rz in sleeve_profile]
        cb.add_loft(sleeve_rings, "Mat_Dress", arm_w, ring_uv=True, uv_v_range=(0.30, 0.85))

        # Crisp ivory-white folded sleeve cuff
        cuff_profile = [
            (0.312, 0.046, 0.047),
            (0.348, 0.049, 0.050),
            (0.356, 0.040, 0.041),
        ]
        cuff_rings = [arm_ring(side, a, ry, rz, n=18) for a, ry, rz in cuff_profile]
        cb.add_loft(cuff_rings, "Mat_Dress", arm_w, uv_fn=uv_cream)

        forearm_profile = [
            (0.342, 0.035, 0.036),
            (0.420, 0.031, 0.032),
            (0.488, 0.026, 0.026),
        ]
        forearm_rings = [arm_ring(side, a, ry, rz, n=16) for a, ry, rz in forearm_profile]
        cb.add_loft(forearm_rings, "Mat_Skin", arm_w, uv_fn=uv_skin_plain)

        if side == -1:
            # Gleaming beaded gold charm bracelet with dangling glossy pink charms!
            rad = math.radians(ARM_TILT_DEG)
            arm_axis = Vector((side * math.cos(rad), 0.0, -math.sin(rad)))
            arm_up = Vector((side * math.sin(rad), 0.0, math.cos(rad)))
            arm_fwd = Vector((0.0, -1.0, 0.0))
            bp = Vector((side * SHOULDER_X, 0.0, SHOULDER_Z)) + arm_axis * 0.456
            brot = Matrix.Rotation(math.radians(90.0), 3, "Y") @ Matrix.Rotation(math.radians(ARM_TILT_DEG), 3, "X")
            # Double-link gold bracelet chain + tiny clasp beads
            cb.add_torus(tuple(bp), 0.032, 0.0046, "Mat_Gold", arm_w, major_seg=28, minor_seg=8, rot_matrix=brot, uv_fn=uv_gold)
            cb.add_torus(tuple(bp + arm_axis * 0.006), 0.0315, 0.0028, "Mat_Gold", arm_w, major_seg=24, minor_seg=6, rot_matrix=brot, uv_fn=uv_gold)
            for bi in range(12):
                bang = 2.0 * math.pi * bi / 12
                bead_p = bp + arm_fwd * (math.cos(bang) * 0.0325) + arm_up * (math.sin(bang) * 0.0325)
                cb.add_ellipsoid(tuple(bead_p), (0.0042, 0.0042, 0.0042), "Mat_Gold", arm_w, u_segments=8, v_segments=6, uv_fn=uv_gold)

            # 6 adorable dangling pink enamel charms hanging around her right wrist!
            charm_specs = [
                # (angle_deg around wrist, kind, uv_color)
                (205, "heart",  uv_pink_hot),    # front-outer
                (238, "star",   uv_pink_soft),   # front-lower
                (270, "flower", uv_pink_berry),  # bottom center
                (302, "gem",    uv_pink_soft),   # back-lower
                (334, "heart",  uv_pink_berry),  # back-outer
                (176, "saturn", uv_pink_hot),    # front visible charm!
            ]
            for ang_deg, kind, cuv in charm_specs:
                ang = math.radians(ang_deg)
                # Anchor on outer rim of gold band
                anchor = bp + arm_fwd * (math.cos(ang) * 0.033) + arm_up * (math.sin(ang) * 0.033)
                # Gravity pulls charms naturally downward (-Z) and slightly outward along wrist
                drop_dir = (Vector((0.0, 0.0, -1.0)) + (anchor - bp).normalized() * 0.36).normalized()
                # Tiny gold jump ring connecting band -> charm
                jr_pos = anchor + drop_dir * 0.007
                jr_rot = Matrix.Rotation(math.radians(90.0), 3, "X") @ Matrix.Rotation(ang, 3, "Z")
                cb.add_torus(tuple(jr_pos), 0.0048, 0.0014, "Mat_Gold", arm_w, major_seg=12, minor_seg=5, rot_matrix=jr_rot, uv_fn=uv_gold)

                charm_p = anchor + drop_dir * 0.022
                crot = Matrix.Rotation(ang * 0.25, 3, "Z")
                if kind == "heart":
                    cb.add_heart(tuple(charm_p), 0.0145, 0.0075, "Mat_Gold", arm_w, rot_matrix=crot, uv_fn=cuv)
                elif kind == "star":
                    cb.add_star(tuple(charm_p), 0.0135, 0.0058, 0.0075, "Mat_Gold", arm_w, rot_matrix=crot, uv_fn=cuv)
                elif kind == "flower":
                    # 5 pink petals + tiny gold center dot!
                    for pi in range(5):
                        pang = 2.0 * math.pi * pi / 5
                        pp = charm_p + Vector((math.cos(pang) * 0.0068, 0.0, math.sin(pang) * 0.0068))
                        cb.add_ellipsoid(tuple(pp), (0.0054, 0.0042, 0.0054), "Mat_Gold", arm_w, u_segments=8, v_segments=6, uv_fn=cuv)
                    cb.add_ellipsoid(tuple(charm_p + Vector((0.0, -0.002, 0.0))), (0.0042, 0.0042, 0.0042), "Mat_Gold", arm_w, u_segments=8, v_segments=6, uv_fn=uv_gold)
                elif kind == "saturn":
                    cb.add_ellipsoid(tuple(charm_p), (0.0092, 0.0092, 0.0092), "Mat_Gold", arm_w, u_segments=12, v_segments=8, uv_fn=cuv)
                    srot = Matrix.Rotation(math.radians(-22.0), 3, "Y") @ Matrix.Rotation(math.radians(24.0), 3, "X")
                    cb.add_torus(tuple(charm_p), 0.0155, 0.0022, "Mat_Gold", arm_w, major_seg=16, minor_seg=5, rot_matrix=srot, uv_fn=uv_gold)
                else:  # polished faceted pink gemstone pearl drop
                    cb.add_ellipsoid(tuple(charm_p), (0.0098, 0.0086, 0.0118), "Mat_Gold", arm_w, u_segments=12, v_segments=8, uv_fn=cuv)

        hand_profile = [
            (0.484, 0.025, 0.017),
            (0.522, 0.035, 0.018),
            (0.562, 0.034, 0.016),
            (0.572, 0.029, 0.013),
        ]
        hand_rings = [arm_ring(side, a, ry, rz, n=14) for a, ry, rz in hand_profile]
        cb.add_loft(hand_rings, "Mat_Skin", const_weight(f"{prefix}Hand"), uv_fn=uv_skin_plain)

        finger_specs = [
            (-0.024, 0.068, 0.0074),
            (-0.008, 0.075, 0.0078),
            (0.009, 0.070, 0.0074),
            (0.024, 0.056, 0.0064),
        ]
        for y_off, flen, r in finger_specs:
            f_rings = [
                arm_ring(side, 0.564, r, r * 0.90, n=8, y_off=y_off),
                arm_ring(side, 0.564 + flen * 0.55, r * 0.88, r * 0.82, n=8, y_off=y_off, z_off=-0.003),
                arm_ring(side, 0.564 + flen, r * 0.58, r * 0.56, n=8, y_off=y_off, z_off=-0.007),
            ]
            cb.add_loft(f_rings, "Mat_Skin", const_weight(f"{prefix}Hand"), uv_fn=uv_skin_plain)

        thumb_rings = [
            arm_ring(side, 0.508, 0.011, 0.010, n=8, y_off=-0.028, z_off=-0.004),
            arm_ring(side, 0.540, 0.009, 0.008, n=8, y_off=-0.050, z_off=-0.012),
            arm_ring(side, 0.562, 0.007, 0.007, n=8, y_off=-0.064, z_off=-0.018),
        ]
        cb.add_loft(thumb_rings, "Mat_Skin", const_weight(f"{prefix}Hand"), uv_fn=uv_skin_plain)

    # -----------------------------------------------------------------------
    # 4) Slender Neck & Youthful 20s Cartoon Head
    # -----------------------------------------------------------------------
    neck_rings = [
        oval_ring(0.0, 0.008, 1.405, 0.049, 0.051, n=22),
        oval_ring(0.0, 0.006, 1.462, 0.044, 0.047, n=22),
        oval_ring(0.0, 0.002, 1.515, 0.047, 0.049, n=22),
    ]
    cb.add_loft(neck_rings, "Mat_Skin", neck_weight, uv_fn=uv_skin_plain)

    # Silky smooth youthful heart-shaped head (extra rings eliminate jaw faceting!)
    head_profile = [
        (1.488, -0.020, 0.020, 0.032, 0.12),
        (1.502, -0.018, 0.038, 0.052, 0.13),
        (1.522, -0.015, 0.058, 0.074, 0.12),
        (1.546, -0.011, 0.072, 0.088, 0.10),
        (1.574, -0.006, 0.083, 0.095, 0.07),
        (1.608, -0.004, 0.089, 0.099, 0.05),
        (1.644, -0.001, 0.092, 0.102, 0.03),
        (1.678, 0.002, 0.087, 0.098, 0.01),
        (1.708, 0.005, 0.074, 0.086, 0.00),
        (1.728, 0.008, 0.046, 0.056, 0.00),
    ]
    head_rings = [oval_ring(0.0, cy, z, rx, ry, n=36, front_bias=fb) for z, cy, rx, ry, fb in head_profile]
    cb.add_loft(head_rings, "Mat_Skin", const_weight("Head"), uv_fn=skin_face_uv)

    # Cute soft rounded button nose (gentle upturned profile!)
    nose_rot = Matrix.Rotation(math.radians(-16.0), 3, "X")
    cb.add_ellipsoid((0.0, -0.106, 1.588), (0.011, 0.016, 0.012), "Mat_Skin", const_weight("Head"), u_segments=14, v_segments=10, rot_matrix=nose_rot, uv_fn=uv_skin_plain)
    cb.add_ellipsoid((0.0, -0.100, 1.603), (0.008, 0.010, 0.016), "Mat_Skin", const_weight("Head"), u_segments=10, v_segments=8, uv_fn=uv_skin_plain)

    # Ears + Iconic Gold Saturn Ringed-Planet Dangling Earrings
    for side in (1, -1):
        ear_rot = Matrix.Rotation(math.radians(side * -14.0), 3, "Z")
        cb.add_ellipsoid((side * 0.094, 0.006, 1.598), (0.013, 0.020, 0.029), "Mat_Skin", const_weight("Head"), u_segments=12, v_segments=8, rot_matrix=ear_rot, uv_fn=uv_skin_plain)

        ex = side * 0.101
        ey = -0.004
        cb.add_ellipsoid((ex, ey, 1.576), (0.0045, 0.0045, 0.0045), "Mat_Gold", const_weight("Head"), u_segments=8, v_segments=6, uv_fn=uv_gold)
        cb.add_box((ex, ey, 1.563), (0.0028, 0.0028, 0.022), "Mat_Gold", const_weight("Head"), uv_fn=uv_gold)
        saturn_p = (ex + side * 0.004, ey - 0.002, 1.542)
        cb.add_ellipsoid(saturn_p, (0.013, 0.013, 0.013), "Mat_Gold", const_weight("Head"), u_segments=14, v_segments=10, uv_fn=uv_gold)
        ring_rot = Matrix.Rotation(math.radians(side * 22.0), 3, "Y") @ Matrix.Rotation(math.radians(24.0), 3, "X")
        cb.add_torus(saturn_p, 0.024, 0.0035, "Mat_Gold", const_weight("Head"), major_seg=22, minor_seg=6, rot_matrix=ring_rot, uv_fn=uv_gold)

    # Expressive big emerald cartoon eyes + snugly hugging winged eyelashes + arched brows
    for side, bone in ((1, "LeftEye"), (-1, "RightEye")):
        eye_w = const_weight(bone)
        ex, ez = side * 0.036, 1.608
        cb.add_ellipsoid((ex, -0.088, ez), (0.021, 0.013, 0.022), "Mat_EyeWhite", eye_w, u_segments=18, v_segments=12)
        cb.add_ellipsoid(
            (ex, -0.098, ez),
            (0.0135, 0.0068, 0.0155),
            "Mat_EyeDark",
            eye_w,
            u_segments=16,
            v_segments=10,
            uv_fn=eye_front_uv(ex, ez, 0.0135, 0.0155),
        )

        # Curved dark winged upper eyelash hugging top of sclera!
        lash_pts = []
        lash_radii = []
        for k in range(9):
            t = k / 8.0
            ang = math.pi * (0.08 + 0.80 * t)
            lx = ex + side * (-math.cos(ang) * 0.021 + 0.006 * (t ** 3))
            lz = ez + math.sin(ang) * 0.022 + 0.0035 * (t ** 3)
            ly = -0.096 + 0.006 * ((t - 0.5) * 2.0) ** 2
            lash_pts.append(Vector((lx, ly, lz)))
            lash_radii.append(0.0020 + 0.0018 * math.sin(t * math.pi))
        cb.add_loft(tube_rings(lash_pts, lash_radii, n_seg=6), "Mat_EyeDark", const_weight("Head"), uv_fn=uv_lash)

        # Cheerful gracefully arched coppery-auburn eyebrows
        brow_pts = []
        brow_radii = []
        for k in range(7):
            t = k / 6.0  # inner -> outer
            bx = ex + side * (-0.017 + 0.036 * t)
            bz = 1.642 + 0.010 * math.sin(t * math.pi)
            by = -0.096 + 0.009 * (t ** 1.7)
            brow_pts.append(Vector((bx, by, bz)))
            brow_radii.append(0.0036 - 0.0014 * t)
        cb.add_loft(tube_rings(brow_pts, brow_radii, n_seg=6), "Mat_Hair", const_weight("Head"))

    # -----------------------------------------------------------------------
    # 5) Realistic Multi-Strand Layered Curly Copper-Auburn Hair & Updo!
    # -----------------------------------------------------------------------
    def add_hair_strand(
        pts: Sequence[Vector],
        r_start: float,
        r_mid: float,
        r_end: float,
        n_seg: int = 10,
        flatten: float = 0.62,
        v_range: Tuple[float, float] = (0.0, 1.0),
    ) -> None:
        m = len(pts)
        radii: List[float] = []
        for k in range(m):
            t = k / max(1, m - 1)
            if t < 0.45:
                u = t / 0.45
                rr = r_start + (r_mid - r_start) * math.sin(u * math.pi * 0.5)
            else:
                u = (t - 0.45) / 0.55
                rr = r_mid * (1.0 - u) + r_end * u
            radii.append(max(0.0022, rr))
        cb.add_loft(
            tube_rings(pts, radii, n_seg=n_seg, flatten_ratio=flatten),
            "Mat_Hair",
            const_weight("Head"),
            ring_uv=True,
            uv_v_range=v_range,
        )

    def _skull_surf(az_deg: float, el_deg: float, offset: float = 0.008) -> Vector:
        """Point resting just outside the head/cranium surface (az=0 front -Y, +az left +X)."""
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        rx = 0.094 + offset
        ry = 0.105 + offset
        rz = 0.088 + offset
        return Vector((
            math.sin(az) * math.cos(el) * rx,
            -math.cos(az) * math.cos(el) * ry + 0.010,
            1.648 + math.sin(el) * rz,
        ))

    # Inner dark-rooted scalp base cap (prevents any skin peeking between layered locks!)
    cb.add_ellipsoid((0.0, 0.014, 1.656), (0.098, 0.108, 0.080), "Mat_Hair", const_weight("Head"), u_segments=26, v_segments=16, uv_fn=hair_sphere_uv)
    back_cap_rings = [
        oval_ring(0.0, 0.064, 1.528, 0.066, 0.044, n=22),
        oval_ring(0.0, 0.056, 1.592, 0.091, 0.064, n=22),
        oval_ring(0.0, 0.028, 1.656, 0.098, 0.080, n=22),
    ]
    cb.add_loft(back_cap_rings, "Mat_Hair", const_weight("Head"), uv_fn=hair_sphere_uv)

    # A) 26 swept scalp locks radiating smoothly from a natural slight left-of-center part
    #    up into the gathered curly updo at crown-back!
    gather = Vector((0.0, 0.042, 1.756))
    for i in range(26):
        t_az = i / 25.0
        az = -172.0 + 344.0 * t_az  # wrap around from right-back -> front -> left-back
        abs_az = abs(az)
        # Skip low forehead face area, keep front hairline gracefully sweeping around el ~ 30-42 deg
        if abs_az < 38.0:
            el0 = 30.0 + 10.0 * (abs_az / 38.0)
        elif abs_az < 85.0:
            el0 = 24.0 + 12.0 * ((85.0 - abs_az) / 47.0)
        else:
            el0 = -32.0 + 56.0 * max(0.0, (145.0 - abs_az) / 60.0)
        pts: List[Vector] = []
        n_steps = 11
        wave_phase = i * 1.15
        for k in range(n_steps):
            u = k / (n_steps - 1)
            # Swept arch from hairline up over skull into updo gather
            el = el0 + (82.0 - el0) * u
            az_cur = az * (1.0 - 0.52 * (u ** 1.3)) + (10.0 if az < 0 else -10.0) * math.sin(u * math.pi)
            wave = 0.008 * math.sin(u * math.pi * 2.5 + wave_phase)
            p_base = _skull_surf(az_cur, min(86.0, el), offset=0.014 + 0.010 * math.sin(u * math.pi) + wave)
            p = p_base.lerp(gather + Vector((math.sin(az * 0.04) * 0.032, 0.0, 0.0)), u ** 2.2)
            pts.append(p)
        add_hair_strand(pts, r_start=0.018, r_mid=0.022, r_end=0.013, n_seg=8, flatten=0.58)

    # B) Lush high textured curly updo bun: 18 overlapping flowing curved spiral curls
    #    sweeping organically around the crown (replaces round grape spheres!)
    bun_center = Vector((0.0, 0.036, 1.760))
    for i in range(18):
        ang0 = 2.0 * math.pi * i / 18.0
        layer = i % 3
        ring_r = 0.042 + 0.022 * layer
        z_lift = 0.012 + 0.028 * (2 - layer)
        pts = []
        for k in range(14):
            u = k / 13.0
            twist = ang0 + u * 2.35 + (0.35 if layer == 1 else -0.25)
            rad = ring_r * (0.72 + 0.42 * math.sin(u * math.pi)) + 0.012 * math.sin(u * math.pi * 3.0)
            cz = bun_center.z - 0.026 + z_lift + 0.056 * math.sin(u * math.pi) + 0.010 * math.cos(u * math.pi * 4.0)
            pts.append(Vector((
                bun_center.x + math.cos(twist) * rad,
                bun_center.y + math.sin(twist) * rad * 0.96,
                cz,
            )))
        add_hair_strand(pts, r_start=0.019, r_mid=0.025, r_end=0.008, n_seg=10, flatten=0.68)

    # C) Soft wispy side-swept curtain bangs framing her forehead & cheekbones!
    bang_specs = [
        # (x_root, x_tip, y_arch, z_root, z_tip, curl_amp)
        (-0.020, -0.088, -0.086, 1.716, 1.652, 0.010),
        (-0.006, -0.068, -0.095, 1.720, 1.662, 0.012),
        ( 0.008, -0.046, -0.100, 1.718, 1.668, 0.010),
        ( 0.012,  0.072, -0.096, 1.720, 1.660, 0.011),
        ( 0.028,  0.092, -0.085, 1.714, 1.648, 0.010),
        (-0.040, -0.104, -0.072, 1.706, 1.630, 0.012),
        ( 0.046,  0.104, -0.072, 1.706, 1.632, 0.010),
    ]
    for bi, (xr, xt, ya, zr, zt, camp) in enumerate(bang_specs):
        pts = []
        for k in range(12):
            u = k / 11.0
            x = xr + (xt - xr) * (u ** 0.92) + camp * 0.55 * math.sin(u * math.pi * 2.0 + bi * 0.5)
            y = ya + 0.036 * (u ** 1.4) + 0.010 * math.cos(u * math.pi * 2.0)
            z = zr + (zt - zr) * (u ** 1.1) + 0.008 * math.sin(u * math.pi)
            pts.append(Vector((x, y, z)))
        add_hair_strand(pts, r_start=0.014, r_mid=0.016, r_end=0.0055, n_seg=8, flatten=0.52)

    # D) Layered back-of-head wavy locks & soft nape tendrils
    for i in range(10):
        az = -68.0 + 136.0 * (i / 9.0)
        az_rad = math.radians(az)
        pts = []
        for k in range(12):
            u = k / 11.0
            rx = 0.094 + 0.016 * math.sin(u * math.pi)
            ry = 0.082 + 0.022 * math.sin(u * math.pi)
            x = math.sin(az_rad) * rx + 0.009 * math.sin(u * math.pi * 3.0 + i)
            y = 0.036 + math.cos(az_rad) * ry + 0.008 * math.cos(u * math.pi * 2.5 + i)
            z = 1.668 - 0.145 * u
            pts.append(Vector((x, y, z)))
        add_hair_strand(pts, r_start=0.016, r_mid=0.020, r_end=0.007, n_seg=8, flatten=0.60)

    # E) Multi-strand helical spiral side ringlets framing face & temples
    #    (kept shorter on left side +X so Liz stays crystal clear!)
    for side in (1, -1):
        rl_configs = (
            [(0.098, -0.018, 0.088, 0.011, 2.2), (0.106, 0.022, 0.096, 0.012, 2.4)]
            if side == 1
            else [(0.098, -0.018, 0.155, 0.012, 3.0), (0.108, 0.020, 0.168, 0.013, 3.2), (0.094, 0.048, 0.145, 0.011, 2.6)]
        )
        for bx, by, length, amp, turns in rl_configs:
            rl_pts = []
            n_rl = 26
            for k in range(n_rl):
                t = k / (n_rl - 1)
                cx = side * (bx + amp * math.sin(t * math.pi * turns))
                cy = by + 0.022 * t + amp * math.cos(t * math.pi * turns)
                cz = 1.656 - length * t
                rl_pts.append(Vector((cx, cy, cz)))
            add_hair_strand(rl_pts, r_start=0.013, r_mid=0.014, r_end=0.0045, n_seg=9, flatten=0.72)

    # F) Delicate loose flyaway curl tendrils on top of the updo for lively realism!
    flyaways = [
        ((-0.024, 0.022, 1.812), (-0.062, 0.008, 1.842), (-0.048, 0.032, 1.856)),
        (( 0.026, 0.036, 1.812), ( 0.060, 0.046, 1.836), ( 0.042, 0.068, 1.844)),
        (( 0.004, 0.072, 1.792), ( 0.018, 0.104, 1.806), (-0.006, 0.118, 1.786)),
    ]
    for p0, p1, p2 in flyaways:
        pts = []
        v0, v1, v2 = Vector(p0), Vector(p1), Vector(p2)
        for k in range(10):
            u = k / 9.0
            pts.append((1 - u) ** 2 * v0 + 2 * (1 - u) * u * v1 + (u ** 2) * v2)
        add_hair_strand(pts, r_start=0.009, r_mid=0.008, r_end=0.0028, n_seg=7, flatten=0.75)

    # Iconic cute 5-point GOLD STAR hair clip on the right side of her curly updo!
    star_rot = Matrix.Rotation(math.radians(-22.0), 3, "Y") @ Matrix.Rotation(math.radians(22.0), 3, "Z") @ Matrix.Rotation(math.radians(14.0), 3, "X")
    cb.add_star((-0.082, -0.074, 1.720), 0.024, 0.010, 0.012, "Mat_Gold", const_weight("Head"), rot_matrix=star_rot, uv_fn=uv_gold)

    # -----------------------------------------------------------------------
    # 6) Liz the Chameleon Perched on Left Shoulder!
    # -----------------------------------------------------------------------
    build_liz(cb)

    mesh_obj = cb.build_to_object(f"{CHARACTER_NAME}_Mesh", materials, bone_names)

    if abs(HEIGHT_SCALE - 1.0) > 1e-6:
        for v in mesh_obj.data.vertices:
            v.co *= HEIGHT_SCALE
        mesh_obj.data.update()

    min_z = min(v.co.z for v in mesh_obj.data.vertices)
    if abs(min_z) > 1e-6:
        for v in mesh_obj.data.vertices:
            v.co.z -= min_z
        mesh_obj.data.update()

    return mesh_obj, min_z


# ---------------------------------------------------------------------------
# Armature Creation & Binding
# ---------------------------------------------------------------------------

def build_armature(
    bone_defs: Sequence[Tuple[str, Optional[str], Tuple[float, float, float], Tuple[float, float, float]]],
    z_offset: float,
) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new(f"{CHARACTER_NAME}_Rig")
    arm_obj = bpy.data.objects.new(CHARACTER_NAME, arm_data)
    bpy.context.collection.objects.link(arm_obj)

    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    created: Dict[str, bpy.types.EditBone] = {}
    for name, parent, head, tail in bone_defs:
        eb = arm_data.edit_bones.new(name)
        eb.head = Vector((head[0] * HEIGHT_SCALE, head[1] * HEIGHT_SCALE, head[2] * HEIGHT_SCALE - z_offset))
        eb.tail = Vector((tail[0] * HEIGHT_SCALE, tail[1] * HEIGHT_SCALE, tail[2] * HEIGHT_SCALE - z_offset))
        eb.use_deform = True
        if parent is not None:
            eb.parent = created[parent]
            eb.use_connect = False
        created[name] = eb

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def bind_mesh_to_armature(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object) -> None:
    mesh_obj.parent = arm_obj
    mod = mesh_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_character(mesh_obj: bpy.types.Object, arm_obj: bpy.types.Object) -> dict:
    mesh = mesh_obj.data
    verts = mesh.vertices
    assert len(verts) > 0, "Character mesh has no vertices."

    min_x = min_y = min_z = float("inf")
    max_x = max_y = max_z = float("-inf")
    max_radial = 0.0

    for v in verts:
        co = mesh_obj.matrix_world @ v.co
        min_x = min(min_x, co.x)
        max_x = max(max_x, co.x)
        min_y = min(min_y, co.y)
        max_y = max(max_y, co.y)
        min_z = min(min_z, co.z)
        max_z = max(max_z, co.z)
        max_radial = max(max_radial, math.hypot(co.x, co.y))

    for bone in arm_obj.data.bones:
        for pt in (arm_obj.matrix_world @ bone.head_local, arm_obj.matrix_world @ bone.tail_local):
            max_radial = max(max_radial, math.hypot(pt.x, pt.y))
            min_x = min(min_x, pt.x)
            max_x = max(max_x, pt.x)
            min_y = min(min_y, pt.y)
            max_y = max(max_y, pt.y)

    height = max_z - min_z
    hips_bone = arm_obj.data.bones["Hips"]
    hips_z = (arm_obj.matrix_world @ hips_bone.head_local).z

    used_mat_indices = {p.material_index for p in mesh.polygons}
    used_mat_names = [mesh.materials[i].name for i in sorted(used_mat_indices) if mesh.materials[i] is not None]
    tri_count = sum(max(1, len(p.vertices) - 2) for p in mesh.polygons)

    if not (MIN_HEIGHT <= height <= MAX_HEIGHT):
        raise ValueError(f"Height {height:.3f} m is outside allowed range [{MIN_HEIGHT}, {MAX_HEIGHT}] m.")
    if hips_z > MAX_HIP_HEIGHT:
        raise ValueError(f"Hips height {hips_z:.3f} m exceeds max {MAX_HIP_HEIGHT} m.")
    if max_radial > MAX_HORIZONTAL_REACH:
        raise ValueError(f"Horizontal radial reach {max_radial:.3f} m exceeds max {MAX_HORIZONTAL_REACH} m.")
    if len(used_mat_names) > MAX_MATERIALS:
        raise ValueError(f"Material count {len(used_mat_names)} exceeds max {MAX_MATERIALS}.")

    return {
        "height_m": height,
        "min_z_m": min_z,
        "max_z_m": max_z,
        "hips_z_m": hips_z,
        "max_radial_reach_m": max_radial,
        "bounds_x_m": (min_x, max_x),
        "bounds_y_m": (min_y, max_y),
        "materials_used": used_mat_names,
        "material_count": len(used_mat_names),
        "vertices": len(verts),
        "triangles": tri_count,
        "bones": len(arm_obj.data.bones),
    }


# ---------------------------------------------------------------------------
# Export & Preview Rendering
# ---------------------------------------------------------------------------

def export_glb(arm_obj: bpy.types.Object, mesh_obj: bpy.types.Object, output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    mesh_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.export_scene.gltf(
        filepath=str(output_path),
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_texcoords=True,
        export_normals=True,
        export_materials="EXPORT",
        export_skins=True,
        export_def_bones=False,
    )

    if not output_path.exists():
        raise RuntimeError(f"Export failed: {output_path} was not created.")

    size_bytes = output_path.stat().st_size
    if size_bytes > MAX_FILE_SIZE_BYTES:
        raise ValueError(f"Exported GLB size ({size_bytes / (1024 * 1024):.2f} MB) exceeds 20 MB limit.")
    return size_bytes


def render_previews(preview_dir: Path, z_offset: float) -> None:
    preview_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene

    engines = list(bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items.keys())
    if "BLENDER_EEVEE_NEXT" in engines:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
    elif "BLENDER_EEVEE" in engines:
        scene.render.engine = "BLENDER_EEVEE"
    else:
        scene.render.engine = "BLENDER_WORKBENCH"

    scene.render.resolution_x = 768
    scene.render.resolution_y = 768
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"

    world = bpy.data.worlds.new("PreviewWorld")
    scene.world = world
    if not world.node_tree:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.84, 0.88, 0.94, 1.0)
        bg.inputs[1].default_value = 0.55

    lights = [
        ("Key",  "AREA", (2.2, -2.8, 2.8), (52, 0, 38),  125.0, 2.6, (1.0, 0.97, 0.93)),
        ("Fill", "AREA", (-2.6, -2.0, 2.0), (62, 0, -52), 70.0,  3.0, (0.90, 0.94, 1.0)),
        ("Rim",  "AREA", (0.2, 2.6, 2.7),  (58, 0, 175), 115.0, 2.2, (1.0, 0.93, 0.86)),
    ]
    for name, ltype, loc, rot_deg, energy, size, color in lights:
        ld = bpy.data.lights.new(name=name, type=ltype)
        ld.energy = energy
        ld.color = color
        ld.size = size
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        lo.rotation_euler = Euler((math.radians(rot_deg[0]), math.radians(rot_deg[1]), math.radians(rot_deg[2])), "XYZ")
        bpy.context.collection.objects.link(lo)

    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_obj = bpy.data.objects.new("PreviewCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    def aim_camera(loc: Tuple[float, float, float], target: Tuple[float, float, float], lens: float = 50.0) -> None:
        cam_data.lens = lens
        cam_obj.location = Vector(loc)
        direction = Vector(target) - Vector(loc)
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()

    s = HEIGHT_SCALE
    mid_z = 0.92 * s - z_offset
    rad = math.radians(ARM_TILT_DEG)
    wrist_x = -(SHOULDER_X + 0.456 * math.cos(rad)) * s
    wrist_z = (SHOULDER_Z - 0.456 * math.sin(rad)) * s - z_offset
    shots = [
        ("preview_front.png",    (0.0, -3.35, mid_z + 0.04),        (0.0, 0.0, mid_z),                50.0),
        ("preview_threeq.png",   (2.05, -2.70, mid_z + 0.22),       (0.0, 0.0, mid_z + 0.02),         50.0),
        ("preview_back.png",     (0.0, 3.35, mid_z + 0.04),         (0.0, 0.0, mid_z),                50.0),
        ("preview_closeup.png",  (0.42, -1.18, 1.59 * s - z_offset), (0.04, 0.0, 1.58 * s - z_offset), 55.0),
        ("preview_liz.png",      (0.76, -0.52, 1.49 * s - z_offset), (0.20, 0.0, 1.48 * s - z_offset), 65.0),
        ("preview_bracelet.png", (wrist_x - 0.06, -0.34, wrist_z - 0.05), (wrist_x, 0.0, wrist_z - 0.01), 70.0),
    ]
    for filename, loc, target, lens in shots:
        aim_camera(loc, target, lens)
        scene.render.filepath = str(preview_dir / filename)
        bpy.ops.render.render(write_still=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if CLEAR_SCENE:
        bpy.ops.wm.read_factory_settings(use_empty=True)

    output_path, preview_dir = _parse_args()

    with tempfile.TemporaryDirectory(prefix="frizzle_tex_") as td:
        materials, mat_index = create_materials(Path(td))
        bone_defs = build_bone_defs()
        bone_names = [b[0] for b in bone_defs]

        mesh_obj, min_z_shift = build_character_mesh(materials, mat_index, bone_names)
        arm_obj = build_armature(bone_defs, z_offset=min_z_shift)
        bind_mesh_to_armature(mesh_obj, arm_obj)

        bpy.context.view_layer.update()
        report = validate_character(mesh_obj, arm_obj)
        size_bytes = export_glb(arm_obj, mesh_obj, output_path)

        if preview_dir is not None:
            render_previews(preview_dir, min_z_shift)

    print("=== Frizzle Character Export Summary ===")
    print(f"Output:         {output_path}")
    print(f"File size:      {size_bytes / 1024:.1f} KB ({size_bytes / (1024 * 1024):.3f} MB / 20.000 MB max)")
    print(f"Height:         {report['height_m']:.3f} m (allowed: {MIN_HEIGHT:.1f} - {MAX_HEIGHT:.1f} m)")
    print(f"Hips height:    {report['hips_z_m']:.3f} m (max: {MAX_HIP_HEIGHT:.1f} m)")
    print(f"Max reach:      {report['max_radial_reach_m']:.3f} m (max: {MAX_HORIZONTAL_REACH:.1f} m)")
    print(f"X bounds:       {report['bounds_x_m'][0]:.3f} .. {report['bounds_x_m'][1]:.3f} m")
    print(f"Y bounds:       {report['bounds_y_m'][0]:.3f} .. {report['bounds_y_m'][1]:.3f} m")
    print(f"Materials ({report['material_count']}/{MAX_MATERIALS}): {', '.join(report['materials_used'])}")
    print(f"Geometry:       {report['vertices']} verts, ~{report['triangles']} tris, {report['bones']} bones")
    print("Status:         ALL CONSTRAINTS PASSED")


if __name__ == "__main__":
    main()
