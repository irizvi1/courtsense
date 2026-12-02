"""Pull evenly spaced frames from the development clips for hand labeling.

Output goes under data/labeling/, which is gitignored (video-derived).
"""
import argparse
from pathlib import Path

import cv2

DEFAULT_CLIPS = [Path("data/IMG_5626.MP4"), Path("data/clip_a.mkv")]
OUT_DIR = Path("data/labeling")


def sample_clip(video, count, out_dir):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"Could not open {video}")
        return 0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Even spacing rather than random: it guarantees coverage of the whole
    # clip, and it keeps the frame index monotonic so the train/val split can
    # be made by time block. A random split would put near-identical
    # neighbouring frames on both sides and inflate validation numbers.
    step = total / count
    saved = 0
    for i in range(count):
        frame_idx = int(i * step + step / 2)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        if not ok:
            continue
        # The clip name and frame index in the filename make every label
        # traceable back to the exact source frame.
        out = out_dir / f"{video.stem}_f{frame_idx:06d}.jpg"
        cv2.imwrite(str(out), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        saved += 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    print(f"{video.name}: saved {saved} of {count} requested "
          f"({total} frames, one every {step / fps:.2f}s)")
    return saved


def main():
    p = argparse.ArgumentParser(description="Sample frames for labeling")
    p.add_argument("--videos", type=Path, nargs="+", default=DEFAULT_CLIPS)
    p.add_argument("--count", type=int, required=True,
                   help="frames to sample per clip (required: this is a "
                        "tuning choice that the owner approves)")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for video in args.videos:
        sample_clip(video, args.count, args.out_dir)


if __name__ == "__main__":
    main()
