"""
Describe the frame and box statistics tables of one class.

What it does:
    - reads `frame_stats.csv` and `bbox_stats.csv` from `STATS_DIR` (
      made by `prepare_stats.py` for original/ or by `make_splits.py`
      for experiment/);
    - prints per split: frames, videos, empty frames, boxes per frame,
      percentiles of box scale sqrt(w * h) and the share of each scale
      group (s <= 9, 9 < s <= 32, s > 32 px);
    - saves plots to `OUT`:
        bbox_scales_hist.png  - distribution of box scale, per split;
        centers.png           - where box centers lie in the frame;
        bboxes_per_frame.png  - distribution of boxes per frame.

Launch:
    python scripts/analyze_stats.py --stats_dir data/person/stats/experiment \
        --out data/person/plots/experiment
"""
import argparse
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


# ===== Constants =========================================================== #
SPLITS = ["train", "val", "test"]
SMALL = 9
MEDIUM = 32
FRAME_W, FRAME_H = 640, 512


# ===== Functions =========================================================== #
def size_group(size: pd.Series) -> pd.Series:
    """Map box size sqrt(w*h) to the size groups used in the paper."""
    return pd.cut(
        size, bins=[0, SMALL, MEDIUM, np.inf],
        labels=[
            f"s ⩽ {SMALL}",
            f"{SMALL} < s ⩽ {MEDIUM}",
            f"s > {MEDIUM}",
        ],
    )


def print_summary(frames: pd.DataFrame, bboxes: pd.DataFrame) -> None:
    """Print frame, video and bbox size summary for every split."""
    for split in SPLITS:
        f = frames[frames["split"] == split]
        b = bboxes[bboxes["split"] == split]
        q = np.percentile(b["bbox_scale"], [5, 25, 50, 75, 95])

        print(f"\n===== {split.upper()} =====")
        print(
            f"Frames:                      {len(f)}\n"
            f"Videos:                      {f['video_id'].nunique()}\n"
            f"Empty frames:                {(f['num_bboxes'] == 0).sum()}\n"
            f"Bboxes:                      {len(b)}\n"
            f"Bboxes per frame:            mean {f['num_bboxes'].mean():.2f}, "
            f"median {f['num_bboxes'].median():.0f}, "
            f"max {f['num_bboxes'].max()}\n"
            f"Bbox scale (sqrt(w * h)):    5%/25%/50%/75%/95% = "
            + "/".join(f"{v:.0f}" for v in q) + " [px]"
        )
        print("Scale groups:")
        groups = size_group(b["bbox_scale"]).value_counts().sort_index()
        for name, n in groups.items():
            print(f"    {name:>12s}: {n:6d} ({100 * n / len(b):.1f}%)")


def plot_hist(bboxes: pd.DataFrame, column: str, bins, xlabel: str,
              path: Path, vlines=(), logx: bool = False) -> None:
    """Plot a per-split density histogram of one bbox column."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for split in SPLITS:
        values = bboxes.loc[bboxes["split"] == split, column]
        ax.hist(values, bins=bins, histtype="step", density=True, label=split)
    for x in vlines:
        ax.axvline(x, ls="--", c="gray")
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Плотность распределения")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)


def plot_centers(bboxes: pd.DataFrame, path: Path) -> None:
    """Plot 2D histograms of box centers in the frame, one panel per
    split.
    """
    fig, axes = plt.subplots(1, len(SPLITS), figsize=(15, 4))
    for ax, split in zip(axes, SPLITS):
        b = bboxes[bboxes["split"] == split]
        ax.hist2d(b["x"] + b["w"] / 2, b["y"] + b["h"] / 2,
                  bins=[64, 51], range=[[0, FRAME_W], [0, FRAME_H]],
                  cmap="magma")
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.set_title(split)
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)


def plot_bboxes_per_frame(frames: pd.DataFrame, path: Path) -> None:
    """Plot the distribution of the number of boxes in a frame."""
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.arange(0, frames["num_bboxes"].max() + 2) - 0.5
    for split in SPLITS:
        n = frames.loc[frames["split"] == split, "num_bboxes"]
        ax.hist(n, bins=bins, histtype="step", density=True, label=split)
    ax.set_xlabel("Количество ограничивающих рамок на изображении")
    ax.set_ylabel("Доля изображений")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=600)
    plt.close(fig)


def analyze(stats_dir: Path, output_dir: Path) -> None:
    """Print the summary and save all plots."""
    frame_stats = pd.read_csv(stats_dir / "frame_stats.csv")
    bbox_stats = pd.read_csv(stats_dir / "bbox_stats.csv")

    # Create a folder for saving plots
    output_dir.mkdir(parents=True, exist_ok=True)

    print_summary(frame_stats, bbox_stats)

    plot_hist(bbox_stats, "bbox_scale", np.logspace(0, np.log10(400), 60),
              "Линейный размер ограничивающей рамки, пикс.",
              output_dir / "bbox_scales_hist.png", vlines=(SMALL, MEDIUM),
              logx=True)
    plot_centers(bbox_stats, output_dir / "centers.png")
    plot_bboxes_per_frame(frame_stats, output_dir / "bboxes_per_frame.png")

    print(f"\nPlots saved to {output_dir}")


def main() -> None:
    """Entry point."""
    p = argparse.ArgumentParser()
    p.add_argument("--stats_dir", type=Path, required=True,
                   help="Path to directory with the CSV tables from "
                        "prepare_stats.py.")
    p.add_argument("--out", type=Path, required=True,
                   help="Output path to saving plots.")
    args = p.parse_args()

    analyze(args.stats_dir, args.out)


if __name__ == "__main__":
    main()
