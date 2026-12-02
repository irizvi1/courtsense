# Phase 0 gate findings

Gate clip: `data/IMG_5626.MP4` (1280x720, 29.999 fps, 2463 frames, 82.1 s).
Every 3rd frame is sampled. Shot windows (seconds): 10-13, 23-26, 35-38,
50-53, which gives 120 sampled frames inside windows. All numbers below come
from the JSON files in `docs/`; where a number is not recorded there, this
document says so.

Verdict rule, from `docs/Success_Criteria.md` (unchanged): above 60% ball
detection in shot windows proceeds as planned; 30-60% proceeds with
fine-tuning load-bearing; below 30%, or median ball width under 10 px, means
source better footage or pivot.

## 1. Original run: 0%

`docs/gate_results.json`: pretrained yolov8n, default input size (640),
decision confidence 0.25.

| Scope | Frames sampled | Ball found at 0.25 | Ball found at 0.10 |
|---|---|---|---|
| Shot windows | 120 | 0 (0%) | 0 (0%) |
| Whole clip | 821 | 0 (0%) | 2 (0.24%) |

Verdict recorded by the script: source better footage or pivot.

## 2. Diagnosis: the input was downscaled

At `imgsz=640`, Ultralytics resizes a 1280x720 frame to 640x360 and pads it to
a stride multiple, so the model sees 384x640. Every dimension is halved, so a
ball about 40 px wide in the video is about 20 px at inference, and a small
far-court ball shrinks much more.

Evidence status: this is derived from how Ultralytics letterboxes, not
something recorded in a results file. The runs did not log the model input
shape.

## 3. Re-runs at native resolution (imgsz 1280)

Shot windows only, 120 frames each. 0.25 is the gate's decision threshold.
0.10 and 0.05 are exploratory: they show whether the ball is weakly visible and
do not drive the verdict.

| Model | Found at 0.25 | At 0.10 | At 0.05 |
|---|---|---|---|
| yolov8n | 1 (0.8%) | 1 (0.8%) | 3 (2.5%) |
| yolov8s | 4 (3.3%) | 7 (5.8%) | 11 (9.2%) |
| yolov8m | 9 (7.5%) | 18 (15.0%) | 22 (18.3%) |

Sources: `docs/gate_results_yolov8{n,s,m}_1280.json`. An earlier full-clip run
of yolov8n at 1280 (`docs/gate_results_imgsz1280.json`) found the ball in 1 of
120 window frames and 24 of 821 frames overall at 0.10.

**The 18% figure** is yolov8m at the 0.05 exploratory floor. At the decision
threshold (0.25) the same model finds 7.5%. The criteria name yolov8n as the
gate model, and yolov8n's best result is 2.5%. All three models fall below the
30% line at every threshold tried, so the verdict is unchanged: source better
footage or pivot.

Median confidence of detections (window frames): yolov8m 0.206 / 0.270 / 0.451
at 0.05 / 0.10 / 0.25.

## 4. Per-window breakdown

**Not recorded.** The results files store only aggregate counts across the four
windows, not per-window counts. One partial signal exists: the script saves the
first frame per window where a detection reaches 0.25. Saved frames exist for
window 1 (all three models) and window 4 (yolov8m only), and none for windows
2 or 3 for any model. That means no model reached 0.25 in windows 2 or 3, but
it does not give hit counts. The windows themselves are unverified: one frame
viewed at 24.5 s (window 2) showed no visible shot, so a mislabeled window may
be lowering the rate.

## 5. Ball width in pixels

**Median only.** Minimum and maximum width were not recorded, and no estimate
is given here. Median width of detected balls in shot windows (px):

| Model | 0.05 | 0.10 | 0.25 |
|---|---|---|---|
| yolov8n | 37.0 | 47.8 | 47.8 |
| yolov8s | 39.4 | 42.9 | 43.3 |
| yolov8m | 34.1 | 35.8 | 42.6 |

These medians are far above the 10 px floor in the criteria. They are
measured only on frames where the ball was found, which skews toward balls
close to the camera, so they say nothing about the far-court balls the system
needs most. Two saved yolov8m hits were inspected by eye and both were the
real ball. The remaining hits were not inspected.

## 6. Other clip

`data/clip_a.mkv` (1920x1080, 128 s) is an NBA broadcast-style clip. Its gate
runs are in `docs/gate_results_clip_a*.json` with no shot windows marked, so
they carry no verdict. At 1280 px, 39.1% of frames had a detection at 0.25, but
a sample of hits (12 inspected) showed 8 were a yellow courtside object, not the
ball.

## 7. Excluded footage

The 150 frames sampled from `clip_a.mkv` were moved from `data/labeling/` to
`data/labeling_excluded_nba/` before any labeling. Reasons:
- The clip is elevated arena footage with broadcast lighting. The spec's
  premise is handheld amateur footage, and it says evaluating on elevated or
  broadcast footage would invalidate the claim.
- It is someone else's footage, which raises a rights question for a model
  trained on it and deployed publicly.

`data/` is gitignored, so neither folder is tracked.
