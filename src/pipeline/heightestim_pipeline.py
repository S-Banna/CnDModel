from __future__ import annotations

"""
Experimental height-aware damage/rubble pipeline.

Assumptions:
  * pre/post images are pixel-registered and have identical dimensions.
  * roof/façade segmentation is run on the pre-event image.
  * the damage model is run on the pre/post pair.
  * façade-vs-roof centroid displacement approximates layover displacement.
  * off-nadir angle is measured from vertical.

The height estimate is a prototype heuristic, not a validated photogrammetric
measurement. Inspect the saved diagnostic overlays before using the numbers.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
import segmentation_models_pytorch as smp

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
ROOT = SRC.parent
SEG = SRC / "segmentation"
RUBBLE = SRC / "rubble"
HEIGHT = SRC / "height"

for p in (SRC, SEG, RUBBLE, HEIGHT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# Existing project defaults.
DAMAGE_CHECKPOINT = SEG / "model.pth"
HEIGHT_CHECKPOINT = HEIGHT / "runs" / "unet_r34" / "best.pt"

DEFAULT_GSD = 0.5
DEFAULT_OFF_NADIR = 25.0
DEFAULT_THRESHOLD = 0.974
DEFAULT_STRUCTURE = "Residential Low Rise"
DAMAGE_LABELS = (3, 4)
MIN_PIXELS = 40
CLOSE_METRES = 2.0

# Existing quantify.py constants: material composition and cleanup model.
RUBBLE_RATE = 0.8
FLOOR_HEIGHT = 3.0
STRUCTURES = {
    "Residential Low Rise": {
        "splits": {"concrete": 0.79, "steel": 0.04, "masonry": 0.13, "wood": 0.02, "other": 0.02},
    },
    "Residential High Rise": {
        "splits": {"concrete": 0.79, "steel": 0.04, "masonry": 0.13, "wood": 0.02, "other": 0.02},
    },
    "Industrial": {
        "splits": {"concrete": 0.79, "steel": 0.04, "masonry": 0.13, "wood": 0.02, "other": 0.02},
    },
}
DENSITIES = {"concrete": 2400, "masonry": 1800, "steel": 7850, "wood": 600, "other": 1500}
STEEL_ACCESSIBILITY = 0.70
LABORERS = 4
LABORER_PRODUCTIVITY = 0.70
EXCAVATOR_PRODUCTIVITY = 70.51
LOADER_PRODUCTIVITY = 160.9
WORKDAY_HOURS = 8


def log(message):
    print(message, flush=True)


def load_rgb(path):
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Image not found: {path}")
    with Image.open(path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return arr.astype(np.float32) / 255.0


def load_damage_model(checkpoint, device):
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Damage checkpoint not found: {checkpoint}")
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights=None,
        in_channels=6,
        classes=1,
    ).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state, strict=True)
    model.eval()
    log(f"[damage] checkpoint: {checkpoint}")
    return model


def load_height_model(checkpoint, device):
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Roof/façade checkpoint not found: {checkpoint}")
    ck = torch.load(checkpoint, map_location=device, weights_only=False)
    if not isinstance(ck, dict) or "model" not in ck:
        raise ValueError("Expected roof/façade checkpoint dictionary with a 'model' entry.")
    args = ck.get("args", {})
    encoder = args.get("encoder", "resnet34")
    model = smp.Unet(
        encoder_name=encoder,
        encoder_weights=None,
        in_channels=3,
        classes=3,
    ).to(device)
    model.load_state_dict(ck["model"], strict=True)
    model.eval()
    log(f"[height] checkpoint: {checkpoint}")
    log(f"[height] encoder={encoder}; classes: 0=background, 1=roof, 2=façade")
    return model


@torch.inference_mode()
def predict_damage(model, device, pre, post):
    if pre.shape != post.shape:
        raise ValueError(
            f"Pre/post image dimensions differ: {pre.shape} vs {post.shape}. "
            "This script will not resize or silently align imagery."
        )
    six = np.concatenate((pre, post), axis=2)
    x = torch.from_numpy(np.ascontiguousarray(six)).permute(2, 0, 1)
    logits = model(x.unsqueeze(0).float().to(device))
    return torch.sigmoid(logits)[0, 0].cpu().numpy().astype(np.float32)


def normalize_rgb(rgb):
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return (rgb - mean) / std


@torch.inference_mode()
def predict_roof_facade(model, device, rgb, win=512, stride=384, batch_size=4):
    """Sliding-window inference; averages class probabilities in overlaps."""
    h, w = rgb.shape[:2]
    norm = normalize_rgb(rgb)
    ys = list(range(0, max(h - win, 0) + 1, stride))
    xs = list(range(0, max(w - win, 0) + 1, stride))
    if not ys or ys[-1] != max(h - win, 0):
        ys.append(max(h - win, 0))
    if not xs or xs[-1] != max(w - win, 0):
        xs.append(max(w - win, 0))
    coords = [(y, x) for y in ys for x in xs]
    accum = np.zeros((3, h, w), dtype=np.float32)
    counts = np.zeros((h, w), dtype=np.float32)

    log(f"[height] tiled inference: {len(coords)} tiles; win={win}; stride={stride}; batch={batch_size}")
    for start in range(0, len(coords), batch_size):
        batch_coords = coords[start:start + batch_size]
        tiles = []
        for y, x in batch_coords:
            tile = norm[y:min(y + win, h), x:min(x + win, w)]
            if tile.shape[:2] != (win, win):
                pad = np.zeros((win, win, 3), dtype=np.float32)
                pad[:tile.shape[0], :tile.shape[1]] = tile
                tile = pad
            tiles.append(tile)
        tensor = torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2).float().to(device)
        probs = torch.softmax(model(tensor), dim=1).cpu().numpy()
        for prob, (y, x) in zip(probs, batch_coords):
            hh, ww = min(win, h - y), min(win, w - x)
            accum[:, y:y + hh, x:x + ww] += prob[:, :hh, :ww]
            counts[y:y + hh, x:x + ww] += 1.0
        log(f"[height] tiles {min(start + len(batch_coords), len(coords))}/{len(coords)} complete")

    probs = accum / np.maximum(counts[None, ...], 1e-6)
    labels = probs.argmax(axis=0).astype(np.uint8)
    return labels, probs


def extract_components(binary, gsd):
    mask = binary.astype(np.uint8) * 255
    k = max(1, round(CLOSE_METRES / gsd))
    cleaned = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
    buildings = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < MIN_PIXELS:
            continue
        x, y, w, h, _ = stats[i]
        buildings.append({
            "id": len(buildings) + 1,
            "label": i,
            "pixel_area": area,
            "bbox": (int(x), int(y), int(w), int(h)),
            "centroid": (float(centroids[i, 0]), float(centroids[i, 1])),
        })
    return cleaned, labels, buildings


def estimate_layover(building, roof_labels, pad_fraction=0.35, min_pixels=8):
    """
    Heuristic: find roof and façade pixels in a padded crop around a damage
    component; use their centroid separation as the image displacement.
    This is not instance-level roof/façade matching.
    """
    h, w = roof_labels.shape
    x, y, bw, bh = building["bbox"]
    pad = max(16, int(round(max(bw, bh) * pad_fraction)))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + bw + pad), min(h, y + bh + pad)
    crop = roof_labels[y0:y1, x0:x1]
    roof_yx = np.argwhere(crop == 1)
    facade_yx = np.argwhere(crop == 2)
    result = {
        "roof_pixels": int(len(roof_yx)),
        "facade_pixels": int(len(facade_yx)),
        "crop_bbox": (x0, y0, x1 - x0, y1 - y0),
        "displacement_px": np.nan,
        "dx_px": np.nan,
        "dy_px": np.nan,
        "quality": "no usable roof/façade pair",
    }
    if len(roof_yx) < min_pixels or len(facade_yx) < min_pixels:
        return result

    # Image coordinates: x right, y down. Façade centroid minus roof centroid.
    ry, rx = roof_yx.mean(axis=0)
    fy, fx = facade_yx.mean(axis=0)
    dx, dy = float(fx - rx), float(fy - ry)
    distance = math.hypot(dx, dy)
    result.update({
        "dx_px": dx,
        "dy_px": dy,
        "displacement_px": distance,
        "quality": "weak" if distance < 1.0 else "heuristic centroid offset",
        "roof_centroid": (float(rx + x0), float(ry + y0)),
        "facade_centroid": (float(fx + x0), float(fy + y0)),
    })
    return result


def quantify_with_height(building, gsd, structure_type, height_m):
    config = STRUCTURES[structure_type]
    floors_equiv = max(0.0, height_m / FLOOR_HEIGHT)
    area_m2 = building["pixel_area"] * (gsd ** 2)
    built_up_m2 = area_m2 * floors_equiv
    rubble_volume = built_up_m2 * RUBBLE_RATE
    masses = {mat: rubble_volume * frac * DENSITIES[mat]
              for mat, frac in config["splits"].items()}
    total_kg = sum(masses.values())
    steel_t = masses["steel"] / 1000.0
    accessible_steel = steel_t * STEEL_ACCESSIBILITY
    manual_hrs = accessible_steel / (LABORERS * LABORER_PRODUCTIVITY)
    concrete_vol = rubble_volume * config["splits"]["concrete"]
    excavator_hrs = concrete_vol / EXCAVATOR_PRODUCTIVITY
    loader_hrs = rubble_volume / LOADER_PRODUCTIVITY
    total_hrs = manual_hrs + excavator_hrs + loader_hrs
    return {
        "building_id": building["id"],
        "pixel_area": building["pixel_area"],
        "area_m2": round(area_m2, 2),
        "height_m": round(height_m, 2),
        "equivalent_floors": round(floors_equiv, 3),
        "built_up_m2": round(built_up_m2, 2),
        "rubble_volume_m3": round(rubble_volume, 2),
        "concrete_kg": round(masses["concrete"], 2),
        "steel_kg": round(masses["steel"], 2),
        "masonry_kg": round(masses["masonry"], 2),
        "wood_kg": round(masses["wood"], 2),
        "other_kg": round(masses["other"], 2),
        "mass_kg": round(total_kg, 2),
        "manual_sort_hrs": round(manual_hrs, 2),
        "excavator_hrs": round(excavator_hrs, 2),
        "loader_hrs": round(loader_hrs, 2),
        "total_cleanup_hrs": round(total_hrs, 2),
        "total_cleanup_days": round(total_hrs / WORKDAY_HOURS, 2),
    }


def save_overlay(pre, post, damage, roof_labels, buildings, estimates, out, name):
    fig, ax = plt.subplots(2, 2, figsize=(14, 12))
    ax[0, 0].imshow(pre)
    ax[0, 0].set_title("Pre-event image (roof/façade input)")
    ax[0, 1].imshow(post)
    ax[0, 1].set_title("Post-event image")
    overlay = post.copy()
    overlay[damage > 0] = 0.55 * overlay[damage > 0] + 0.45 * np.array([1.0, 0.15, 0.15])
    ax[1, 0].imshow(overlay)
    ax[1, 0].set_title("Damage prediction overlay")
    colors = np.zeros((*roof_labels.shape, 3), dtype=np.float32)
    colors[roof_labels == 1] = (1.0, 0.25, 0.12)
    colors[roof_labels == 2] = (0.0, 0.75, 1.0)
    ax[1, 1].imshow(pre)
    ax[1, 1].imshow(colors, alpha=0.55)
    ax[1, 1].set_title("Roof (red) / façade (cyan) prediction")
    for b, e in zip(buildings, estimates):
        x, y = b["centroid"]
        ax[1, 1].text(x, y, str(b["id"]), color="yellow", fontsize=8,
                      ha="center", va="center")
        if "roof_centroid" in e and "facade_centroid" in e:
            rx, ry = e["roof_centroid"]
            fx, fy = e["facade_centroid"]
            ax[1, 1].plot([rx, fx], [ry, fy], color="yellow", linewidth=1.5)
    for a in ax.flat:
        a.axis("off")
    fig.tight_layout()
    fig.savefig(out / f"{name}_height_pipeline.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def run(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log("=" * 72)
    log("HEIGHT-AWARE DAMAGE / RUBBLE PIPELINE (EXPERIMENTAL)")
    log(f"Device: {device}")
    if device.type == "cuda":
        log(f"GPU: {torch.cuda.get_device_name(0)}")
    log(f"Pre:  {Path(args.pre).resolve()}")
    log(f"Post: {Path(args.post).resolve()}")
    log(f"GSD: {args.gsd:.3f} m/px")
    log(f"Off-nadir angle: {args.off_nadir:.2f} degrees from vertical")
    log(f"Height relation: h = (p * GSD) / tan(theta)")
    log(f"Scale factor: {args.gsd / math.tan(math.radians(args.off_nadir)):.4f} metres per pixel")
    log(f"Damage threshold: {args.threshold:.4f}")
    log(f"Structure: {args.structure}; floor-height assumption: {FLOOR_HEIGHT:.2f} m")
    log("WARNING: image registration and off-nadir geometry are assumed, not verified.")
    log("=" * 72)

    pre = load_rgb(args.pre)
    post = load_rgb(args.post)
    log(f"Loaded pre/post RGB: {pre.shape} / {post.shape}")
    if pre.shape != post.shape:
        raise ValueError("Pre/post dimensions do not match. No resizing/alignment is attempted.")
    if args.gsd <= 0 or not (0 < args.off_nadir < 90):
        raise ValueError("GSD must be positive and off-nadir angle must be between 0 and 90 degrees.")

    damage_model = load_damage_model(args.damage_checkpoint, device)
    height_model = load_height_model(args.height_checkpoint, device)

    log("[damage] predicting from six-channel pre+post input...")
    probs = predict_damage(damage_model, device, pre, post)
    binary = (probs > args.threshold).astype(np.uint8)
    log(f"[damage] probability min/max/mean: {probs.min():.6f}/{probs.max():.6f}/{probs.mean():.6f}")
    log(f"[damage] positive pixels: {int(binary.sum()):,} ({binary.mean()*100:.3f}%)")

    log("[height] segmenting roof/façade classes on pre-event image...")
    roof_labels, class_probs = predict_roof_facade(
        height_model, device, pre, win=args.win, stride=args.stride, batch_size=args.batch
    )
    counts = np.bincount(roof_labels.ravel(), minlength=3)
    log(f"[height] class pixels: background={counts[0]:,}, roof={counts[1]:,}, façade={counts[2]:,}")

    cleaned, component_labels, buildings = extract_components(binary, args.gsd)
    log(f"[damage] retained connected components (>= {MIN_PIXELS} px): {len(buildings)}")
    estimates, rows = [], []
    tan_theta = math.tan(math.radians(args.off_nadir))

    for b in buildings:
        e = estimate_layover(b, roof_labels, pad_fraction=args.pad_fraction)
        if np.isfinite(e["displacement_px"]):
            displacement_m = e["displacement_px"] * args.gsd
            height_m = displacement_m / tan_theta
            e["height_m"] = height_m
            e["displacement_m"] = displacement_m
            e["formula"] = "h=(p*GSD)/tan(theta)"
            q = e["quality"]
        else:
            height_m = args.fallback_height
            e["height_m"] = height_m
            e["displacement_m"] = np.nan
            e["formula"] = "fallback height"
            q = "fallback: missing roof/façade evidence"
        e["building_id"] = b["id"]
        estimates.append(e)
        result = quantify_with_height(b, args.gsd, args.structure, height_m)
        result.update({
            "displacement_px": round(e["displacement_px"], 3) if np.isfinite(e["displacement_px"]) else np.nan,
            "displacement_m": round(e["displacement_m"], 3) if np.isfinite(e["displacement_m"]) else np.nan,
            "height_method": e["formula"],
            "quality_note": q,
            "roof_pixels": e["roof_pixels"],
            "facade_pixels": e["facade_pixels"],
        })
        rows.append(result)
        log(
            f"[building {b['id']:03d}] damage area={b['pixel_area']:,} px; "
            f"roof/façade={e['roof_pixels']}/{e['facade_pixels']} px; "
            f"p={e['displacement_px']:.2f} px; height={height_m:.2f} m; "
            f"equiv floors={result['equivalent_floors']:.2f}; note={q}"
            if np.isfinite(e["displacement_px"]) else
            f"[building {b['id']:03d}] no usable roof/façade pair; fallback height={height_m:.2f} m"
        )

    name = Path(args.post).stem
    out = Path(args.output_dir).expanduser().resolve() if args.output_dir else HERE / "outputs" / f"{name}_height"
    out.mkdir(parents=True, exist_ok=True)
    log(f"[output] writing to {out}")

    save_overlay(pre, post, binary, roof_labels, buildings, estimates, out, name)
    Image.fromarray((roof_labels * 127).astype(np.uint8)).save(out / "roof_facade_labels.png")
    Image.fromarray(binary * 255).save(out / "damage_prediction_binary.png")
    Image.fromarray(np.clip(probs * 65535, 0, 65535).astype(np.uint16)).save(out / "damage_probabilities_16bit.png")

    pd.DataFrame(rows).to_csv(out / "height_rubble_results.csv", index=False)
    pd.DataFrame(estimates).to_json(out / "height_estimates.json", orient="records", indent=2)

    total_volume = sum(r["rubble_volume_m3"] for r in rows)
    total_mass = sum(r["mass_kg"] for r in rows)
    total_days = sum(r["total_cleanup_days"] for r in rows)
    with open(out / "height_rubble_summary.txt", "w", encoding="utf-8") as f:
        f.write("EXPERIMENTAL HEIGHT-AWARE RUBBLE SUMMARY\n")
        f.write("========================================\n\n")
        f.write(f"Pre image: {Path(args.pre).resolve()}\n")
        f.write(f"Post image: {Path(args.post).resolve()}\n")
        f.write(f"GSD assumption: {args.gsd:.3f} m/px\n")
        f.write(f"Off-nadir assumption: {args.off_nadir:.2f} degrees from vertical\n")
        f.write("Height formula: h = (p * GSD) / tan(theta)\n")
        f.write(f"Floor-height assumption: {FLOOR_HEIGHT:.2f} m\n")
        f.write("Equivalent floors are continuous height / floor-height values.\n")
        f.write("Displacement is estimated from roof/façade mask centroid separation in a padded component crop.\n")
        f.write("This is a heuristic; masks are not instance-matched and geometry is not validated.\n\n")
        f.write(f"Detected damage components: {len(rows)}\n")
        f.write(f"Total estimated rubble volume: {total_volume:.2f} m3\n")
        f.write(f"Total estimated rubble mass: {total_mass/1000:.2f} tonnes\n")
        f.write(f"Estimated cleanup duration: {total_days:.2f} workdays\n\n")
        f.write("Per-building height quality notes:\n")
        for r in rows:
            f.write(f"  Building {r['building_id']}: {r['height_m']:.2f} m; {r['quality_note']}\n")

    log(f"[output] buildings={len(rows)}")
    log(f"[output] rubble={total_volume:.2f} m3; mass={total_mass/1000:.2f} tonnes; cleanup={total_days:.2f} workdays")
    log("[output] files: height_rubble_results.csv, height_estimates.json, height_rubble_summary.txt,")
    log("         *_height_pipeline.png, roof_facade_labels.png, damage_prediction_binary.png,")
    log("         damage_probabilities_16bit.png")
    log("DONE")


def main():
    parser = argparse.ArgumentParser(description="Experimental height-aware damage and rubble pipeline")
    parser.add_argument("--pre", required=True, help="Pre-event RGB image (also used for roof/façade segmentation)")
    parser.add_argument("--post", required=True, help="Registered post-event RGB image")
    parser.add_argument("--damage-checkpoint", default=str(DAMAGE_CHECKPOINT))
    parser.add_argument("--height-checkpoint", default=str(HEIGHT_CHECKPOINT))
    parser.add_argument("--gsd", type=float, default=DEFAULT_GSD)
    parser.add_argument("--off-nadir", type=float, default=DEFAULT_OFF_NADIR,
                        help="Off-nadir angle in degrees measured from vertical")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--structure", choices=tuple(STRUCTURES), default=DEFAULT_STRUCTURE)
    parser.add_argument("--fallback-height", type=float, default=6.0,
                        help="Height used only when no roof/façade pair is found")
    parser.add_argument("--pad-fraction", type=float, default=0.35)
    parser.add_argument("--win", type=int, default=512)
    parser.add_argument("--stride", type=int, default=384)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be in [0, 1]")
    if args.batch < 1 or args.win < 32 or args.stride < 1:
        parser.error("--batch/--win/--stride must be positive (win >= 32)")
    if args.fallback_height < 0 or args.pad_fraction < 0:
        parser.error("--fallback-height and --pad-fraction must be non-negative")
    run(args)


if __name__ == "__main__":
    main()
