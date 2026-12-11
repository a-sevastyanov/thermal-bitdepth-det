"""
Build per-frame and per-box statistics tables for one class of
FLIR ADAS v2 (thermal subset).

What it does:
    - reads `coco.json` of the three thermal splits (train, val, test);
    - excludes the frames listed in `bad_frames.json` (test frames whose
      `analyticsData/` TIFF is 8-bit instead of raw 14-bit);
    - keeps only the given class, selected by category NAME, not by id;
    - writes two CSV tables to OUT:
        frame_stats.csv  - one row per frame:
            - split;       # Original FLIR split (train / val / test)
            - stem;        # File stem shared by the JPG and TIFF of
                             the frame
            - video_id;    # ID of the video containing current frame
            - num_bboxes;  # Number of bboxes for a given class
            - width;       # Width of the image [px]
            - height.      # Height of the image [px]
        bbox_stats.csv - one row per box:
            - split;       # Original FLIR split (train / val / test)
            - bbox_id;     # ID of the bbox in `coco.json`, unique
                             within its split
            - stem;        # File stem shared by the JPG and TIFF of
                             the frame
            - x;           # X-coordinate of top-left corner of the
                             bbox [px]
            - y;           # Y-coordinate of top-left corner of the
                             bbox [px]
            - w;           # Width of the bbox [px]
            - h;           # Height of the bbox [px]
            - area;        # The product of height and width [px^2]
            - bbox_scale.  # The square root of the product of height
                             and width [px]

Boxes are taken as annotated (no clipping); a box outside the frame
raises AssertionError.

Launch:
    python scripts/prepare_stats.py --dataset_dir dataset/FLIR_ADAS_v2/ \
        --cls_label person --out data/person/stats/original
"""
import argparse
import json
import math
from pathlib import Path

import pandas as pd


# ===== Constants =========================================================== #
SPLITS = {
    "train": "images_thermal_train",
    "val": "images_thermal_val",
    "test": "video_thermal_test",
}


# ===== Functions =========================================================== #
def form_csv(
        dataset_dir: Path,
        bad_frames_path: Path,
        cls_label: str,
        output_dir: Path,
    ) -> None:
    """Build per-frame and per-box statistics for one class and save
    them as CSV.

    Frames listed in bad_frames.json are skipped. Boxes are taken as
    annotated and asserted to lie inside the frame.
    """
    # Read the filenames of bad frames per split folder
    if bad_frames_path.exists():
        with open(bad_frames_path, encoding="utf-8") as f:
            bad_frames = json.load(f)
    else:
        raise FileNotFoundError(
            f"No such file or directory: '{bad_frames_path}'")    

    frame_stats = []
    bbox_stats = []
    for split, folder in SPLITS.items():
        # Get split directory (train, val, test)
        d = dataset_dir / folder
        # Convert COCO JSON-file into Python-object
        with open(d / "coco.json", encoding="utf-8") as f:
            coco = json.load(f)

        # Get category index of given class label from coco.json
        category_indices = [
            c["id"] for c in coco["categories"] if c["name"] == cls_label]
        if not category_indices:
            raise SystemExit(f"Class label '{cls_label}' not found.")
        category_id = category_indices[0]

        images = {
            image["id"]: image
            for image in coco["images"]
            if image["file_name"] not in bad_frames[folder]
        }

        bboxes = {i: [] for i in images}
        for a in coco["annotations"]:
            if a["category_id"] == category_id and a["image_id"] in images:
                bboxes[a["image_id"]].append([a["id"]] + a["bbox"])

        for image_id, image in images.items():
            stem = Path(image["file_name"]).stem
            frame_stats.append({
                "split": split,
                "stem": stem,
                "video_id": image["extra_info"]["video_id"],
                "num_bboxes": len(bboxes[image_id]),
                "width": image["width"],
                "height": image["height"],
            })
            for uid, x, y, w, h in bboxes[image_id]:
                assert (0 <= x and 0 <= y)
                assert (x + w <= image["width"] and y + h <= image["height"])
                bbox_stats.append({
                    "split": split,
                    "bbox_id": uid,
                    "stem": stem,
                    "x": x,
                    "y": y,
                    "w": w,
                    "h": h,
                    "area": w * h,
                    "bbox_scale": math.sqrt(w * h),
                })

    # Create a folder for saving tables
    output_dir.mkdir(parents=True, exist_ok=True)
    # Save table of statistics for each frame
    frame_df = pd.DataFrame(frame_stats)
    frame_df.to_csv(output_dir / "frame_stats.csv", index=False)
    # Save table of statistics for each annotation
    bboxes_df = pd.DataFrame(bbox_stats)
    bboxes_df.to_csv(output_dir / "bbox_stats.csv", index=False)


def main() -> None:
    """Entry point."""
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", type=Path, required=True,
                   help="Dataset root directory.")
    p.add_argument("--bad", type=Path, default=Path("data/bad_frames.json"),
                   help="Path to the JSON-file containing paths to JPG-images "
                        "for which no 16-bit TIFF-image exist.")
    p.add_argument("--cls_label", type=str, required=True,
                   help="Class label in coco.json.")
    p.add_argument("--out", type=Path, required=True,
                   help="Output path for saving CSV tables.")
    args = p.parse_args()

    form_csv(args.dataset_dir, args.bad, args.cls_label, args.out)


if __name__ == "__main__":
    main()
