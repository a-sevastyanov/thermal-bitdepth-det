"""
Build the experimental splits of FLIR ADAS v2 (thermal subset), shared
by all classes, and the statistics tables for them.

What it does:
    - reads DATA/<class>/stats/original/{frame,bbox}_stats.csv made by
      `prepare_stats.py` for every given class;
    - splits FLIR train into MY train and MY val BY VIDEO: whole videos
      go to one side, so consecutive frames of one video never end up in
      both sets; videos are shuffled with a fixed seed and added to val
      until it holds at least VAL_FRAC of the frames;
    - merges FLIR val and FLIR test into MY test; the two parts stay
      distinguishable by `flir_split`;
    - the split depends only on frames and videos, which are the same
      for every class, so it is computed once and shared by all classes;
    - writes DATA/splits.csv - one row per frame:
        - stem;        # File stem shared by the JPG/TIFF of the frame
        - video_id;    # ID of the video containing the frame
        - flir_split;  # Original FLIR split (train / val / test)
        - my_split.    # Experimental MY split (train / val / test)
    - writes DATA/<class>/stats/experiment/{frame,bbox}_stats.csv: the
      same tables as in original/, with `split` set to the experimental
      split and `flir_split` added right after it.

Launch:
    python scripts/make_splits.py --data_dir data --classes person car \
        --val_frac 0.2 --seed 4627
"""
import argparse
import random
from pathlib import Path

import pandas as pd


# ===== Constants =========================================================== #
# Original FLIR split -> my split (FLIR train is split separately)
TEST_SPLITS = {
    "val": "test",
    "test": "test",
}
MY_SPLITS = ["train", "val", "test"]


# ===== Functions =========================================================== #
def pick_val_videos(
        train_frames: pd.DataFrame,
        val_frac: float,
        seed: int,
    ) -> set:
    """Pick some whole videos of FLIR train for MY val.

    Videos are shuffled with the given seed and added one by one until
    MY val holds at least `val_frac` of the FLIR train frames.
    """
    frames_per_video = train_frames.groupby("video_id").size()
    videos = sorted(frames_per_video.index)
    random.Random(seed).shuffle(videos)

    target = val_frac * len(train_frames)
    val_videos, n_val = set(), 0
    for video in videos:
        if n_val >= target:
            break
        val_videos.add(video)
        n_val += frames_per_video[video]

    return val_videos


def build_splits(
        frames: pd.DataFrame,
        val_frac: float,
        seed: int,
    ) -> pd.DataFrame:
    """Assign every frame to an experimental split.

    Returns:
        Table with columns stem, video_id, flir_split, my_split.
    """
    splits = frames[["stem", "video_id", "split"]].rename(
        columns={"split": "flir_split"})

    # FLIR train -> my train / my val, by video
    is_train = splits["flir_split"] == "train"
    val_videos = pick_val_videos(splits[is_train], val_frac, seed)
    is_val = is_train & splits["video_id"].isin(val_videos)
    splits.loc[is_train, "my_split"] = "train"
    splits.loc[is_val, "my_split"] = "val"

    # FLIR val and FLIR test -> my test
    for flir_split, my_split in TEST_SPLITS.items():
        is_flir_split = splits["flir_split"] == flir_split
        splits.loc[is_flir_split, "my_split"] = my_split

    assert splits["my_split"].notna().all(), "Some frames got no split."
    sets_per_video = splits.groupby("video_id")["my_split"].nunique()
    assert (sets_per_video == 1).all(), "A video ended up in several splits."

    return splits


def apply_splits(table: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Replace the FLIR split of a stats table with the experimental
    one.

    The table keeps its columns and their order; `split` now holds the
    experimental split and `flir_split` is added right after it.
    """
    columns = list(table.columns)
    columns.insert(columns.index("split") + 1, "flir_split")

    new_splits = splits[["stem", "flir_split", "my_split"]].rename(
        columns={"my_split": "split"})
    out = table.drop(columns="split").merge(
        new_splits, on="stem", how="left", validate="many_to_one")
    assert out["split"].notna().all(), "Some rows have no experimental split."

    return out[columns]


def make_experimental_splits(
        data_dir: Path,
        classes: list,
        val_frac: float,
        seed: int,
    ) -> None:
    """Build `splits.csv` and the experimental stats tables for every
    class.
    """
    # The split is built from the frames of the first class ...
    frames = pd.read_csv(
        data_dir / classes[0] / "stats" / "original" / "frame_stats.csv")
    splits = build_splits(frames, val_frac, seed)
    splits.to_csv(data_dir / "splits.csv", index=False)

    for cls in classes:
        src = data_dir / cls / "stats" / "original"
        dst = data_dir / cls / "stats" / "experiment"
        dst.mkdir(parents=True, exist_ok=True)

        frame_stats = pd.read_csv(src / "frame_stats.csv")
        # ... and must hold for every class, since the frames are shared
        assert set(frame_stats["stem"]) == set(splits["stem"]), \
            f"Frames of '{cls}' differ from those of '{classes[0]}'."

        apply_splits(frame_stats, splits).to_csv(
            dst / "frame_stats.csv", index=False)
        apply_splits(pd.read_csv(src / "bbox_stats.csv"), splits).to_csv(
            dst / "bbox_stats.csv", index=False)

    # Summary
    print(f"{'my_split':10s} {'frames':>7s} {'videos':>7s}")
    for split in MY_SPLITS:
        s = splits[splits["my_split"] == split]
        print(f"{split:10s} {len(s):7d} {s['video_id'].nunique():7d}")
    n_train = (splits["flir_split"] == "train").sum()
    n_val = (splits["my_split"] == "val").sum()
    print(f"\nMy val: {n_val} of {n_train} FLIR train frames "
          f"({100 * n_val / n_train:.1f}%), seed {seed}")
    print(f"Saved {data_dir / 'splits.csv'} and stats/experiment/ "
          f"for: {', '.join(classes)}")


def main() -> None:
    """Entry point."""
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=Path, default=Path("data/"),
                   help="Directory with <class>/stats/original/ tables.")
    p.add_argument("--classes", type=str, nargs="+", required=True,
                   help="Class labels to build experimental tables for.")
    p.add_argument("--val_frac", type=float, default=0.2,
                   help="Share of FLIR train frames to put into my val.")
    p.add_argument("--seed", type=int, default=4627,
                   help="Seed for shuffling the videos.")
    args = p.parse_args()

    make_experimental_splits(
        args.data_dir, args.classes, args.val_frac, args.seed)


if __name__ == "__main__":
    main()
