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

**Pass threshold:** TODO(owner): set before any labeling starts.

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
