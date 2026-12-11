"""
Verification dataset "FLIR ADAS v2" (thermal subset).

What does it do:
    - for each split reads `coco.json`, counts frames and annotations;
    - for each frame from `coco.json` finds raw TIFF-image into
      `analyticsData/` (by file name);
    - verifies bit depth of the TIFF-images from `analyticsData/`:
      16 bit (significant 14 bit) or 8 bit (JPG copy);
    - Calculates maximum amplitude in the raw TIFF-images (expected to
      be < 16384);
    - Saves the list of frames lacking valid raw TIFF to
      `OUT/bad_frames.json`.

Launch:
    python scripts/check_flir.py --dataset_dir dataset/FLIR_ADAS_v2/ \
        --out data/
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
from tqdm import tqdm


# ===== Constants =========================================================== #
SPLIT_FOLDERS = [
    "images_thermal_train",
    "images_thermal_val",
    "video_thermal_test",
]


# ===== Functions =========================================================== #
def video_id(image: dict) -> str:
    """Extract "video_id" field of a COCO image record."""
    if image.get("extra_info") is None:
        raise ValueError('No "extra_info" field into "images", coco.json.')
    if image.get("extra_info").get("video_id") is None:
        raise ValueError('No "video_id" field into "images", coco.json.')
    
    return image.get("extra_info").get("video_id")


def check_flir_dataset(dataset_dir: Path, output_dir: Path) -> None:
    """Verify that the dataset "FLIR ADAS v2" contains a corresponding
    16-bit TIFF-image for each 8-bit JPG-image (only thermal subset).
    """
    bad_frames = {}

    for folder in SPLIT_FOLDERS:
        # Get split directory (train, val, test)
        d = dataset_dir / folder
        # Convert COCO JSON-file into Python-object
        with open(d / "coco.json", encoding="utf-8") as f:
            coco = json.load(f)
        # Get dictionaty of TIFF-images
        tiffs = {p.stem: p for p in (d / "analyticsData").glob("*.tiff")}

        n_ok, vmax = 0, 0
        missing, eight_bit = [], []
        bad_videos = Counter()

        for image in tqdm(coco["images"], desc=folder):
            jpg = Path(image["file_name"])
            tiff = tiffs.get(jpg.stem)

            if tiff is None:
                missing.append(image["file_name"])
                bad_videos[video_id(image)] += 1
                continue

            raw = cv2.imread(str(tiff), cv2.IMREAD_UNCHANGED)
            assert raw is not None, "OpenCV could not read the image."
            if raw.dtype != "uint16":
                eight_bit.append(image["file_name"])
                bad_videos[video_id(image)] += 1
                continue

            n_ok += 1
            vmax = max(vmax, int(raw.max()))

        bad_frames[folder] = missing + eight_bit

        print(
            f"\n===== {folder} =====\n"
            f"Number of frames in coco.json:      {len(coco['images'])}\n"
            f"Number of annotations in coco.json: {len(coco['annotations'])}\n"
            f"TIFF-images (16 bit):               {n_ok}\n"
            f"TIFF-images (8 bit):                {len(eight_bit)}\n"
            f"No TIFF-images found:               {len(missing)}\n"
            f"Maximum amplitude:                  {vmax}"
        )

        if bad_videos:
            print("\nVideo with problematic frames:")
            for vid, n in bad_videos.most_common():
                print(f"\t{vid}: {n}")

    # Create a folder for saving JSON of bad frames
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "bad_frames.json", "w", encoding="utf-8") as f:
        json.dump(bad_frames, f, ensure_ascii=False, indent=2)

    print(
        "\nThe list of problematic frames has been saved "
        f"to '{output_dir / "bad_frames.json"}'."
    )


def main() -> None:
    """Entry point."""
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_dir", type=Path, required=True,
                   help="Dataset root directory.")
    p.add_argument("--out", type=Path, required=True,
                   help="Output path for saving JSON-file with "
                        "lists of bad frames.")
    args = p.parse_args()

    check_flir_dataset(args.dataset_dir, args.out)


if __name__ == "__main__":
    main()
