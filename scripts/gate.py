import argparse
import json
import statistics
from pathlib import Path

import cv2
from ultralytics import YOLO

SHOT_WINDOWS = [(10, 13), (23, 26), (35, 38), (50, 53)]
SAMPLE_EVERY = 3
BALL_CLASS = 32  # "sports ball" in COCO

# Detections are collected at the lower threshold and metrics are computed at
# both. 0.25 is the Ultralytics default and drives the gate decision; 0.10
# shows whether the ball is weakly visible, which matters for deciding whether
# fine-tuning has something to work with.
# 0.05 is exploratory only: it shows whether the ball is weakly visible at
# all. It never drives the verdict.
LOG_CONF = 0.05
DECISION_CONF = 0.25
REPORT_CONFS = [LOG_CONF, 0.10, DECISION_CONF]

VIDEO_PATH = Path("data/IMG_5626.MP4")
OUTPUT_DIR = Path("output")
RESULTS_PATH = Path("docs/gate_results.json")
FRAMES_DIR = Path("docs/gate_frames")
FRAMES_PER_WINDOW = 1


def summarize(records, conf):
    # Only the top ball box per frame counts. A false positive elsewhere in
    # the frame should not count as a second ball, and the question is
    # "is the ball findable in this frame", not "how many boxes".
    hits = [r for r in records if r["conf"] is not None and r["conf"] >= conf]
    n = len(records)
    return {
        "frames_sampled": n,
        "frames_with_ball": len(hits),
        "detection_rate": round(len(hits) / n, 4) if n else None,
        "median_conf": round(statistics.median(r["conf"] for r in hits), 4) if hits else None,
        "median_ball_width_px": round(statistics.median(r["width"] for r in hits), 2) if hits else None,
    }


def parse_windows(text):
    # "10-13,23-26" -> [(10, 13), (23, 26)]
    if not text:
        return []
    return [tuple(float(x) for x in part.split("-")) for part in text.split(",")]


def parse_args():
    # Defaults reproduce the original IMG_5626 gate run exactly.
    p = argparse.ArgumentParser(description="Phase 0 ball detectability gate")
    p.add_argument("--video", type=Path, default=VIDEO_PATH)
    p.add_argument("--windows", type=parse_windows, default=SHOT_WINDOWS,
                   help='shot windows in seconds, e.g. "10-13,23-26"; empty for none')
    p.add_argument("--results", type=Path, default=RESULTS_PATH)
    p.add_argument("--frames-dir", type=Path, default=FRAMES_DIR)
    # 640 is the Ultralytics default. Small balls shrink below a few pixels
    # at that size, so the gate is also run at higher input sizes to see how
    # much of the miss rate is resolution rather than the model.
    p.add_argument("--imgsz", type=int, default=640)
    # Nano is the weakest model for small objects. Larger models are tried
    # here only to see whether feasibility is limited by model capacity.
    p.add_argument("--model", default="yolov8n.pt")
    # The verdict is defined on shot windows, so a large model on CPU can skip
    # everything else and finish in minutes instead of an hour.
    p.add_argument("--windows-only", action="store_true")
    return p.parse_args()


def verdict(window_stats):
    # Thresholds are from docs/Success_Criteria.md, fixed before any results.
    # The criteria are defined on shot windows, so no windows means no verdict.
    if not window_stats["frames_sampled"]:
        return "no verdict: shot windows not marked"
    rate = window_stats["detection_rate"] or 0.0
    width = window_stats["median_ball_width_px"]
    if rate < 0.30 or (width is not None and width < 10):
        return "source better footage or pivot"
    if rate <= 0.60:
        return "proceed, fine-tuning is load-bearing"
    return "proceed as planned"


def main():
    args = parse_args()
    video_path, shot_windows = args.video, args.windows
    frames_dir = args.frames_dir

    OUTPUT_DIR.mkdir(exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"Could not open {video_path}")
        return

    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"Frame count: {frame_count}")
    print(f"FPS: {fps}")
    print(f"Duration: {frame_count / fps:.2f} seconds")

    model = YOLO(args.model)

    shot_frames = [(int(start * fps), int(end * fps))
                   for start, end in shot_windows]

    records = []
    saved_per_window = [0] * len(shot_frames)

    frame_num = 0
    while True:
        success, frame = cap.read()
        if not success:
            break
        frame_num += 1
        if (frame_num % SAMPLE_EVERY) != 0:
            continue

        window_idx = next((i for i, (start, end) in enumerate(shot_frames)
                           if start <= frame_num <= end), None)
        if args.windows_only and window_idx is None:
            continue

        res = model(frame, conf=LOG_CONF, classes=[BALL_CLASS],
                    imgsz=args.imgsz, verbose=False)[0]

        top_conf, top_width = None, None
        if len(res.boxes):
            best = int(res.boxes.conf.argmax())
            top_conf = float(res.boxes.conf[best])
            x1, _, x2, _ = res.boxes.xyxy[best].tolist()
            top_width = x2 - x1

        records.append({
            "frame": frame_num,
            "in_window": window_idx is not None,
            "conf": top_conf,
            "width": top_width,
        })

        # Save the first frame in each shot window where the ball clears the
        # decision threshold, so the committed images show what the model saw.
        if (window_idx is not None and top_conf is not None
                and top_conf >= DECISION_CONF
                and saved_per_window[window_idx] < FRAMES_PER_WINDOW):
            annotated = res.plot()
            out = frames_dir / f"window{window_idx + 1}_frame{frame_num}.jpg"
            cv2.imwrite(str(out), annotated, [cv2.IMWRITE_JPEG_QUALITY, 80])
            saved_per_window[window_idx] += 1

    cap.release()

    window_records = [r for r in records if r["in_window"]]
    metrics = {
        f"conf_{c:.2f}": {
            "overall": summarize(records, c),
            "shot_windows": summarize(window_records, c),
        }
        for c in REPORT_CONFS
    }
    decision_key = f"conf_{DECISION_CONF:.2f}"

    results = {
        "clip": {
            "path": video_path.as_posix(),
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "frame_count": int(frame_count),
            "duration_sec": round(frame_count / fps, 2),
        },
        "model": f"{args.model} (pretrained COCO)",
        "params": {
            "sample_every": SAMPLE_EVERY,
            "imgsz": args.imgsz,
            "windows_only": args.windows_only,
            "shot_windows_sec": shot_windows,
            "report_confs": REPORT_CONFS,
            "decision_conf": DECISION_CONF,
        },
        "metrics": metrics,
        "verdict": verdict(metrics[decision_key]["shot_windows"]),
    }

    args.results.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
