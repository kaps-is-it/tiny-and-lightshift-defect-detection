"""Visuals for the ens3 champion: six-light median figure, score chart,
example detections, animated GIFs (light sweep + defect hunt) and an MP4.
All from the saved ens3 maps (breakthrough/ens3_maps.npz) + public images.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT / "research_lab" / "cache"
OUT = ROOT / "results" / "breakthrough_visuals"
OUT.mkdir(parents=True, exist_ok=True)
LIGHT_ORDER = ["regular", "overexposed", "underexposed", "shift_1", "shift_2", "shift_3"]


def load_all():
    meta = json.loads((OLD / "meta.json").read_text(encoding="utf-8"))
    captures = meta["captures"]
    present = json.loads((OLD / "test_mask_present.json").read_text(encoding="utf-8"))
    with np.load(OLD / "test_masks.npz") as mz:
        masks = [mz[f"m{i}"] if p else None for i, p in enumerate(present)]
    with np.load(OLD / "test_images.npz") as iz:
        images = [np.asarray(a) for a in iz.values()]
    z = np.load(ROOT / "breakthrough" / "ens3_maps.npz")
    keys = sorted(int(k[1:]) for k in z.files if k.startswith("m") and k[1:].isdigit())
    maps = [z[f"m{i}"].astype(np.float32) for i in keys]
    assert len(maps) == len(captures) == 162
    return captures, masks, images, maps


def scene_indices(captures, scene):
    idx = [i for i, c in enumerate(captures) if c["scene"] == scene]
    idx.sort(key=lambda i: LIGHT_ORDER.index(captures[i]["lighting"]))
    return idx


def defect_crop(mask, images_shape, pad=45, min_side=120):
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    side = max(max(y1 - y0, x1 - x0) + 2 * pad, min_side)
    h, w = images_shape
    y0 = int(np.clip(cy - side // 2, 0, max(h - side, 0)))
    x0 = int(np.clip(cx - side // 2, 0, max(w - side, 0)))
    return y0, y0 + side, x0, x0 + side


def median_map(maps, idxs):
    return np.median(np.stack([maps[i] for i in idxs]), axis=0)


def fig_six_lights(captures, masks, images, maps):
    scene = "can/bad/003"
    idxs = scene_indices(captures, scene)
    reg = idxs[0]
    y0, y1, x0, x1 = defect_crop(masks[reg], images[reg].shape[:2])
    med = median_map(maps, idxs)
    allv = np.concatenate([maps[i][y0:y1, x0:x1].ravel() for i in idxs] + [med[y0:y1, x0:x1].ravel()])
    vmin, vmax = np.percentile(allv, [1, 99.9])
    from matplotlib.colors import Normalize
    norm = Normalize(vmin=float(vmin), vmax=float(vmax))
    fig, axes = plt.subplots(2, 7, figsize=(15.5, 4.6))
    for col, i in enumerate(idxs):
        ax = axes[0, col]
        ax.imshow(images[i][y0:y1, x0:x1])
        ax.set_title(captures[i]["lighting"].replace("_", " ").title(), fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        ax2 = axes[1, col]
        ax2.imshow(maps[i][y0:y1, x0:x1], cmap="inferno", norm=norm)
        ax2.set_title(f"score {maps[i].max():.2f}", fontsize=9)
        ax2.set_xticks([]); ax2.set_yticks([])
    # annotation column
    ax = axes[0, 6]
    ax.imshow(images[reg][y0:y1, x0:x1])
    mk = masks[reg][y0:y1, x0:x1]
    overlay = np.zeros((*mk.shape, 4), dtype=np.float32)
    overlay[mk] = [0, 1, 0.85, 0.9]
    ax.imshow(overlay)
    ax.set_title("Annotation", fontsize=10, color="#007a6e")
    ax.set_xticks([]); ax.set_yticks([])
    ax2 = axes[1, 6]
    ax2.imshow(med[y0:y1, x0:x1], cmap="inferno", norm=norm)
    ax2.contour(mk.astype(float), levels=[0.5], colors=["cyan"], linewidths=1.2)
    ax2.set_title(f"median fusion {med.max():.2f}", fontsize=9, color="#007a6e")
    ax2.set_xticks([]); ax2.set_yticks([])
    fig.suptitle("One 131-pixel defect, six lights — ens3 heatmaps and their per-pixel median", fontsize=13, y=1.02)
    sm = plt.cm.ScalarMappable(norm=norm, cmap="inferno")
    cax = fig.add_axes([0.36, 0.015, 0.28, 0.028])
    fig.colorbar(sm, cax=cax, orientation="horizontal", label="Anomaly score (shared scale)")
    fig.subplots_adjust(top=0.88, bottom=0.10, wspace=0.08, hspace=0.35)
    path = OUT / "ens3_six_lights_median.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def fig_scores():
    models = ["Earlier diverse\nensemble", "Bank131k\n+per-channel", "Tile128\n@131k", "Tile128+256\ndeep fusion", "Ens3 ensemble", "Ens3 +\nmedian fusion"]
    single = [68.17, 70.59, 72.74, 74.07, 74.01, np.nan]
    six = [69.36, np.nan, 73.95, 75.81, 75.69, 76.82]
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    w = 0.38
    b1 = ax.bar(x - w / 2, single, w, label="Single photo", color="#3b6ea5")
    b2 = ax.bar(x + w / 2, six, w, label="Six-view fusion", color="#e07b39")
    for bars in (b1, b2):
        for r in bars:
            h = r.get_height()
            if np.isfinite(h):
                ax.text(r.get_x() + r.get_width() / 2, h + 0.7, f"{h:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(models, fontsize=9.5)
    ax.set_ylabel("AU-PRO @5% (public Can, %)")
    ax.set_ylim(0, 86)
    ax.set_title("Public Can localization: champion → ens3 (single photo vs six-view fusion)", fontsize=12)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path = OUT / "ens3_scores.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def fig_examples(captures, masks, images, maps):
    # rank regular-light defective scenes by overlap of ens3 top-0.1% response with the annotation
    ranked = []
    seen = set()
    for i, c in enumerate(captures):
        if not c["is_defective"] or c["lighting"] != "regular" or c["scene"] in seen:
            continue
        seen.add(c["scene"])
        thr = np.percentile(maps[i], 99.9)
        top = maps[i] > thr
        inter = int((top & masks[i]).sum())
        ranked.append((inter / max(int(masks[i].sum()), 1), c["scene"]))
    ranked.sort(reverse=True)
    print("example scene ranking:", [(s, round(v, 3)) for v, s in ranked])
    scenes = [s for _, s in ranked[:3]]
    # shared colour scale across the three examples
    allv = np.concatenate([maps[scene_indices(captures, s)[0]].ravel() for s in scenes])
    vmin, vmax = np.percentile(allv, [1, 99.9])
    fig, axes = plt.subplots(3, 3, figsize=(12, 9))
    for r, scene in enumerate(scenes):
        idxs = scene_indices(captures, scene)
        i = idxs[0]  # regular light
        y0, y1, x0, x1 = defect_crop(masks[i], images[i].shape[:2], pad=55, min_side=150)
        mk = masks[i][y0:y1, x0:x1]
        ax = axes[r, 0]
        ax.imshow(images[i][y0:y1, x0:x1]); ax.set_title(f"{scene} input", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
        ax2 = axes[r, 1]
        ax2.imshow(maps[i][y0:y1, x0:x1], cmap="inferno", vmin=vmin, vmax=vmax)
        ax2.set_title(f"ens3 heatmap (max {maps[i].max():.2f})", fontsize=10)
        ax2.set_xticks([]); ax2.set_yticks([])
        ax3 = axes[r, 2]
        ax3.imshow(images[i][y0:y1, x0:x1])
        ov = np.zeros((*mk.shape, 4), dtype=np.float32); ov[mk] = [0, 1, 0.85, 0.85]
        ax3.imshow(ov)
        ax3.contour(maps[i][y0:y1, x0:x1] > np.percentile(maps[i], 99.9), levels=[0.5], colors=["yellow"], linewidths=1.0)
        ax3.set_title("annotation + top-response contour", fontsize=10)
        ax3.set_xticks([]); ax3.set_yticks([])
    fig.suptitle("Ens3 on three defective cans (regular light): input → heatmap → annotation overlay", fontsize=13)
    fig.tight_layout()
    path = OUT / "ens3_examples.png"
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)


def font(size):
    import matplotlib.font_manager as fm
    for cand in ("DejaVuSans-Bold", "DejaVuSans"):
        try:
            return ImageFont.truetype(fm.findfont(fm.FontProperties(family=cand)), size)
        except Exception:
            continue
    return ImageFont.load_default()


def heat_rgba(arr, vmin, vmax, size=384):
    n = np.clip((arr - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    img = Image.fromarray((n * 255).astype(np.uint8)).convert("L").resize((size, size), Image.BILINEAR)
    lut_img = Image.fromarray((n * 255).astype(np.uint8), mode="L").resize((size, size), Image.BILINEAR)
    return lut_img


def colorize(gray_l, alpha=235):
    """inferno-ish LUT via matplotlib colormap lookup on numpy array."""
    import matplotlib.cm as cm
    arr = np.asarray(gray_l).astype(np.float32) / 255.0
    lut = cm.get_cmap("inferno")(arr)
    rgba = (lut * 255).astype(np.uint8)
    rgba[..., 3] = alpha
    return Image.fromarray(rgba, "RGBA")


def gif_and_mp4(captures, masks, images, maps):
    scene = "can/bad/003"
    idxs = scene_indices(captures, scene)
    reg = idxs[0]
    y0, y1, x0, x1 = defect_crop(masks[reg], images[reg].shape[:2], pad=35, min_side=130)
    med = median_map(maps, idxs)
    allv = np.concatenate([maps[i][y0:y1, x0:x1].ravel() for i in idxs])
    vmin, vmax = float(np.percentile(allv, 1)), float(np.percentile(allv, 99.9))
    W, H = 1024, 480
    title_f, sub_f, big_f = font(34), font(24), font(30)
    frames = []
    labels = [c["lighting"].replace("_", " ").title() for c in (captures[i] for i in idxs)]
    for k, i in enumerate(idxs):
        frame = Image.new("RGB", (W, H), (18, 18, 22))
        dr = ImageDraw.Draw(frame)
        dr.text((20, 14), f"Can 003 defect — {labels[k]}", fill="white", font=title_f)
        dr.text((20, 56), f"ens3 score max {maps[i].max():.2f}   •   ens3 single-view model", fill=(200, 200, 205), font=sub_f)
        inp = Image.fromarray(images[i][y0:y1, x0:x1].astype(np.uint8)).resize((384, 384), Image.BILINEAR)
        frame.paste(inp, (30, 100))
        heat = colorize(heat_rgba(maps[i][y0:y1, x0:x1], vmin, vmax))
        frame.paste(heat, (610, 100), heat)
        dr.text((30, 455), "input crop", fill=(170, 170, 175), font=sub_f)
        dr.text((610, 455), "ens3 heatmap", fill=(255, 190, 120), font=sub_f)
        frames.append(frame)
    # median reveal frames (fade in)
    for step in range(1, 5):
        frame = Image.new("RGB", (W, H), (18, 18, 22))
        dr = ImageDraw.Draw(frame)
        dr.text((20, 14), "All six lights → per-pixel MEDIAN fusion", fill="white", font=title_f)
        dr.text((20, 56), "defect persists in every light; reflections do not", fill=(200, 200, 205), font=sub_f)
        inp = Image.fromarray(images[reg][y0:y1, x0:x1].astype(np.uint8)).resize((384, 384), Image.BILINEAR)
        frame.paste(inp, (30, 100))
        hm = colorize(heat_rgba(med[y0:y1, x0:x1], vmin, vmax), alpha=int(120 + 135 * step / 4))
        frame.paste(hm, (610, 100), hm)
        dr.text((610, 455), f"median fusion  score {med.max()*step/4 + maps[idxs[0]].max()*(1-step/4):.2f}", fill=(255, 190, 120), font=sub_f)
        frames.append(frame)
    # final annotation frame
    frame = frames[-1].copy()
    dr = ImageDraw.Draw(frame)
    dr.text((20, 100), "", fill="white", font=big_f)
    frames.append(frame)
    durations = [1100] * 6 + [500, 500, 500, 1600, 900]
    gif_path = OUT / "ens3_light_sweep.gif"
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
    print("saved", gif_path)
    # MP4 via OpenCV
    try:
        import cv2
        mp4_path = OUT / "ens3_light_sweep.mp4"
        vw = cv2.VideoWriter(str(mp4_path), cv2.VideoWriter_fourcc(*"mp4v"), 2, (W, H))
        for f in frames:
            vw.write(cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2BGR))
        vw.release()
        print("saved", mp4_path)
    except Exception as e:
        print("mp4 failed:", e)


def gif_hunt(captures, masks, images, maps):
    scenes = ["can/bad/000", "can/bad/003", "can/bad/007", "can/bad/010"]
    W, H = 900, 430
    title_f, sub_f = font(30), font(22)
    frames = []
    for scene in scenes:
        idxs = scene_indices(captures, scene)
        i = idxs[1] if len(idxs) > 1 else idxs[0]  # a changed light
        y0, y1, x0, x1 = defect_crop(masks[i], images[i].shape[:2], pad=40, min_side=140)
        vmin, vmax = float(np.percentile(maps[i], [1])[0]), float(np.percentile(maps[i], 99.9))
        for reveal in (False, True):
            frame = Image.new("RGB", (W, H), (18, 18, 22))
            dr = ImageDraw.Draw(frame)
            light = captures[i]["lighting"].replace("_", " ").title()
            dr.text((20, 14), f"{scene} — {light}", fill="white", font=title_f)
            dr.text((20, 52), f"ens3 max score {maps[i].max():.2f}" + ("   •   cyan = true defect" if reveal else "   •   where is the defect?"), fill=(200, 200, 205), font=sub_f)
            inp = Image.fromarray(images[i][y0:y1, x0:x1].astype(np.uint8)).resize((330, 330), Image.BILINEAR)
            frame.paste(inp, (25, 95))
            heat = colorize(heat_rgba(maps[i][y0:y1, x0:x1], vmin, vmax))
            frame.paste(heat, (545, 95), heat)
            if reveal:
                mk = masks[i][y0:y1, x0:x1]
                ov = np.zeros((*mk.shape, 4), dtype=np.uint8)
                ov[mk] = [0, 255, 220, 160]
                ov_img = Image.fromarray(ov).resize((330, 330), Image.NEAREST)
                crop = frame.crop((545, 95, 875, 425)).convert("RGBA")
                crop.paste(ov_img, (0, 0), ov_img)
                frame.paste(crop, (545, 95))
            frames.append(frame)
    path = OUT / "ens3_defect_hunt.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[1300] * len(frames), loop=0, optimize=True)
    print("saved", path)


def main() -> None:
    captures, masks, images, maps = load_all()
    fig_six_lights(captures, masks, images, maps)
    fig_scores()
    fig_examples(captures, masks, images, maps)
    gif_and_mp4(captures, masks, images, maps)
    gif_hunt(captures, masks, images, maps)
    print("DONE ->", OUT)


if __name__ == "__main__":
    main()
