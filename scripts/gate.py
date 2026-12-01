import cv2
from pathlib import Path
from ultralytics import YOLO
SHOT_WINDOWS = [(10, 13), (23, 26), (35, 38), (50, 53)]
SAMPLE_EVERY = 3
BALL_CLASS = 32

VIDEO_PATH = Path("data/IMG_5626.MP4")
OUTPUT_DIR = Path("output")


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        print(f"Could not open {VIDEO_PATH}")
        return

    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    fps = cap.get(cv2.CAP_PROP_FPS)

    print(f"Frame count: {frame_count}")
    print(f"FPS: {fps}")
    print(f"Duration: {frame_count / fps:.2f} seconds")

    model = YOLO("yolov8n.pt")

    shot_frames = [(int(start * fps), int(end * fps))
                   for start, end in SHOT_WINDOWS]

    frame_num = 0
    shot_window_processed = 0
    processed_count = 0
    while True:
        success, frame = cap.read()
        if not success:
            break
        frame_num += 1
        if (frame_num % 3) != 0:
            continue
        res = model(frame)
        processed_count += 1
        in_shot_window = any(start <= frame_num <=
                             end for start, end in shot_frames)

        if in_shot_window:
            shot_window_processed += 1

    cap.release()


if __name__ == "__main__":
    main()
