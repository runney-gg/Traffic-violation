"""Rebuild the README's original figures from the bundled evidence snapshots.

Run from the repository root: python docs/report/generate_figures.py
Requires matplotlib and numpy; does not run inference or modify supplied images.
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

BASE = Path(__file__).resolve().parent
IMAGES = BASE / "images"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})


def pipeline():
    fig, ax = plt.subplots(figsize=(14, 9))
    ax.set(xlim=(0, 14), ylim=(0, 9))
    ax.axis("off")
    def box(x, y, w, h, title, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12",
                                   facecolor=color, edgecolor="#ccd5df", linewidth=1.2))
        ax.text(x + w/2, y + h*.74, title, ha="center", va="center", weight="bold", fontsize=12)
        ax.text(x + w/2, y + h*.34, body, ha="center", va="center", fontsize=10, linespacing=1.5)
    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=16,
                                    linewidth=1.5, color="#64748b"))
    ax.text(7, 8.7, "Traffic analysis: from pixels to reviewable evidence", ha="center", weight="bold", fontsize=19)
    box(4.6, 7.3, 4.8, .9, "Image or decoded video frame", "OpenCV BGR pixels | optional video sampling", "#e9eef5")
    box(.4, 4.9, 3.9, 1.5, "Road detector: YOLO11s", "Vehicles, motorcycles, riders, people\n960 px inference setting", "#e7f0ff")
    box(5.05, 4.9, 3.9, 1.5, "Head detector: YOLO11", "Helmet / no_helmet\n1920 px inference setting", "#e6f4ed")
    box(9.7, 4.9, 3.9, 1.5, "Plate detector: YOLOv9", "Full frame + tiles + vehicle crops\nONNX; general / optional Indian OCR", "#fff3d9")
    arrow((5.1, 7.2), (2.4, 6.5)); arrow((7, 7.2), (7, 6.5)); arrow((8.9, 7.2), (11.65, 6.5))
    box(.4, 2.6, 8.55, 1.35, "Track objects and associate heads with road users", "Resolve duplicate / conflicting heads before head tracking\nByteTrack or box-tracker fallback; upper-body and motorcycle geometry", "#eef5fb")
    box(9.7, 2.6, 3.9, 1.35, "Track plates and combine text", "One selected vote per eligible frame\nKeep alternatives and original crops", "#fff3d9")
    arrow((2.35, 4.8), (2.35, 4.06)); arrow((7, 4.8), (7, 4.06)); arrow((11.65, 4.8), (11.65, 4.06))
    box(2.5, .6, 9, 1.05, "Annotations, counts and evidence reports", "Image / video + JSON + detection, head and plate CSVs + original plate crops", "#e9eef5")
    arrow((4.7, 2.48), (5.5, 1.76)); arrow((11.65, 2.48), (9.4, 1.76))
    ax.text(7, .12, "Video adds temporal evidence. Single images have no temporal confirmation. All candidates require review.", ha="center", fontsize=10, color="#475569")
    fig.savefig(IMAGES / "pipeline.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plate_evidence():
    with (BASE / "data/team-plate-observations.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    y = np.arange(len(rows))
    labels = [f"Plate {r['plate_id']}" for r in rows]
    series = [([int(r['agreeing_frames'])/int(r['frames_read']) for r in rows], .67,
               "Temporal text agreement", "Agreeing / readable observations", "#2870a7"),
              ([float(r['mean_ocr_confidence']) for r in rows], .70,
               "Mean OCR score for leading text", "Model score; not measured correctness", "#ba7124")]
    for ax, (values, threshold, title, xlabel, color) in zip(axes, series):
        ax.barh(y, values, height=.56, color=color)
        ax.axvline(threshold, color="#a8283b", linestyle="--", linewidth=1.5,
                   label=f"Policy minimum: {threshold:.2f}")
        ax.set(xlim=(0, 1.15), yticks=y, yticklabels=labels, title=title, xlabel=xlabel)
        ax.set_xticks(np.arange(0, 1.01, .2))
        ax.grid(axis="x", alpha=.15); ax.set_axisbelow(True)
        for i, v in enumerate(values):
            ax.text(v + .018, i, f"{v:.3f}", va="center", fontsize=10)
        ax.legend(loc="lower right", frameon=False, fontsize=9)
    axes[0].invert_yaxis()
    fig.suptitle("Why a high OCR score can still require review", weight="bold", fontsize=16)
    fig.text(.5, .02, "Four selected rows transcribed from the supplied plate-table screenshot; every row shown has status 'review'.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, .93))
    fig.savefig(IMAGES / "plate-evidence.png", dpi=170)
    plt.close(fig)


def smoke_counts():
    data = json.loads((BASE / "data/saigon-smoke-summary.json").read_text(encoding="utf-8"))
    names = ["motorcycle", "rider", "person", "vehicle", "helmet"]
    detections = [data["categories"][n]["detections"] for n in names]
    stable = [data["categories"][n]["unique_objects"] for n in names]
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(names))
    a = ax.bar(x-.19, detections, .36, label="Detection events across 3 frames", color="#2870a7")
    b = ax.bar(x+.19, stable, .36, label="Qualifying track IDs", color="#26836a")
    ax.bar_label(a, padding=3); ax.bar_label(b, padding=3)
    ax.set(xticks=x, xticklabels=["Motorcycle", "Rider", "Person", "Other vehicle group", "Helmet"],
           ylabel="Count (different counting units)", ylim=(0, 30),
           title="Recorded Saigon smoke test: boxes and qualifying tracks")
    ax.legend(frameon=False, loc="upper right"); ax.grid(axis="y", alpha=.15); ax.set_axisbelow(True)
    fig.text(.5, .02, "3 sampled frames from 0.5 s | ByteTrack | plates disabled | helmet inference 1920 | no ground-truth labels", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .05, 1, 1))
    fig.savefig(IMAGES / "smoke-counts.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    IMAGES.mkdir(parents=True, exist_ok=True)
    pipeline()
    plate_evidence()
    smoke_counts()
    print("Generated pipeline.png, plate-evidence.png and smoke-counts.png")
