# Pilot decision

Decided by the owner. Records a deliberate deviation from a stop condition.
`docs/Success_Criteria.md` is not modified: its thresholds were committed
before results existed and stand as written.

## Where the gate landed

Best ball detection in shot windows on the gate clip is 18.3% (yolov8m, 1280 px,
exploratory 0.05 confidence floor), 7.5% at the 0.25 decision threshold, and
2.5% for yolov8n at 0.05. All of these are below the 30% line in
`docs/Success_Criteria.md`, so the criteria's verdict is **source better
footage or pivot**. Details are in `docs/gate_findings.md`.

## Why proceed anyway

The gate measured a pretrained COCO model. COCO's "sports ball" class is
dominated by larger balls at closer range, so it is a weak proxy for a
detector fine-tuned on basketballs at this scale. Detection rose from 0.8% to
7.5% at the decision threshold just from a larger model, which suggests the
result is sensitive to model fit, not to a hard limit on what is visible.

This is a hypothesis, not a finding. The pilot below exists to test it.

## The pilot

A separate, bounded experiment. It does not start Phase 1.

- Label roughly 100 frames of rec footage from `data/labeling/`
  (`IMG_5626.MP4` only; NBA frames are excluded).
- Fine-tune a detector on them.
- Measure ball recall on held-back frames from the same clip. The held-back
  frames are split by time, not at random, because neighbouring frames are
  near-duplicates.

### Pass criteria (set before labeling, 2026-12-01)

Measured on held-back frames from the same clip used for training.

- Pass: ball recall >= 70%, with fewer than 0.5 false ball detections per frame.
- Marginal: ball recall 50-70%. Proceed, but record footage quality as the
  primary risk in the README.
- Fail: ball recall < 50%. Annotated gate frames show the ball at roughly 23 to
  38 pixels wide, so a failure at that size is not a resolution limit. It
  would point at occlusion from a floor-level camera, motion blur, or too few
  labeled frames, and the response is better camera position rather than a
  better model.

Functional check, independent of the above: at least 5 ball detections across
a single shot flight (roughly 30-45 frames). A parabola fit needs that many
clean points to be stable, so fewer than 5 means the trajectory model has
nothing to work with regardless of aggregate recall.

The bar is set high deliberately. Held-back frames from an 82-second clip are
seconds away from their training neighbours, with the same gym and lighting, so
this is close to the easiest possible test. A strong number here is weak
evidence; a weak number is conclusive.

This is a development measurement on one clip. It is not a held-out result and
cannot be quoted as one.

## Open risk

The primary open risk is footage quality, not model choice. The gate clip is 82
seconds with a handful of shots, which is too little to develop against and far
too little for a held-out clip. The spec calls for a held-out clip from a
different game, gym, and camera operator, and the filming conditions (camera
height, resolution, steadiness) set a ceiling no model change removes.

## Not decided here

- Whether a larger model than yolov8n may be deployed. The spec names yolov8n
  and AD-8 depends on it for CPU speed, so that is a separate decision.
- Whether the pilot result changes the gate outcome. It does not: the gate
  stays failed on the record, and the pilot is an experiment.
