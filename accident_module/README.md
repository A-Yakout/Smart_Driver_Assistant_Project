# Accident Module

## Purpose

This folder provides a local dashcam accident-detection demo.

It is self-contained inside `accident_module`: it uses its own demo scripts,
classifier artifact, configuration, and YOLO weight file. It does not modify or
send data to sibling folders such as `core`, `config`, `api`, `media`, or
`storage`. It does not send real emergency calls or notifications.

## Detection Modes

### Default rule-based mode

The default mode uses vehicle and object detections with motion and collision
heuristics, including IoU, proximity, approach, deceleration, trajectory change,
track loss, and optical flow.

The output confidence score is a heuristic score. It is **not** a calibrated
probability.

### Optional signal-classifier mode

Add `--use-signal-classifier` to gate confirmed rule-based events with the bundled
`signal_classifier_logistic.json` LogisticRegression artifact.

The classifier combines motion/signal features with CLIP
accident/normal/stopped scores.

If the artifact or required CLIP features are missing, the demo safely falls back
to the rule-based scorer instead of stopping.

## Recent Refinements

- Filters persistent near-stationary person detections that are unlikely to move.
- Avoids false passing-by alerts unless there is sustained overlap and strong
  motion/collision evidence.
- Prioritizes vehicle tracks such as car, truck, bus, and motorcycle.
- Keeps highlighted/involved tracks close to the current collision evidence
  instead of indiscriminately highlighting all nearby vehicles.
- Keeps alert, summary, and evidence timestamps aligned with the confirmed
  event frame. The existing Event Schema and overlay behavior remain intact.

## Run Commands

Run these commands from the Smart Driver Assistant project root:

```powershell
cd "D:\el-kolaya\Graduation Project\Smart_Driver_Assistant_Project"
```

### Default mode

```powershell
python accident_module\run_demo.py `
  --input "D:\el-kolaya\Graduation Project\acc_videos\acc_07.mp4"
```

For a no-window, no-sound local test:

```powershell
python accident_module\run_demo.py `
  --input "D:\el-kolaya\Graduation Project\acc_videos\acc_07.mp4" `
  --clip on `
  --no-sound `
  --no-display
```

### Optional signal-classifier mode

```powershell
python accident_module\run_demo.py `
  --input "D:\el-kolaya\Graduation Project\acc_videos\acc_07.mp4" `
  --clip on `
  --use-signal-classifier `
  --no-sound `
  --no-display
```

### Other useful flags

```text
--clip on|off
--no-sound
--no-display
--realtime
--max-seconds SECONDS
--config PATH_TO_YAML
--use-signal-classifier
```

## Runtime Notes

- Demo runs are currently CPU-oriented in this workspace.
- A local run prints confirmed alerts, then a `SUMMARY` block containing merged
  incident count, confirmed timestamps, average FPS, and device type.
- Annotated video, event JSON, incident JSON, and evidence JPGs may be written
  under `_analysis` by the demo.
- Non-fatal warnings from YOLO, Hugging Face, transformers, or OpenCV may appear
  on the console. They do not necessarily stop execution.

## Evaluation and Limitations

This is a prototype, not a calibrated emergency-response detector.

The 54-video evaluation used stratified 5-fold grouped cross-validation by source
and label:

| Mode | TP | FP | TN | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tuned rule + CLIP | 12 | 6 | 11 | 25 | 0.667 | 0.324 | 0.436 |
| Signal LogisticRegression | 17 | 7 | 10 | 20 | 0.708 | 0.459 | 0.557 |

The classifier used 666 available candidate windows. Missing or unscored windows
were ignored.

Results depend strongly on clear, close dashcam views, stable tracking, enough
CLIP coverage, and visible vehicle motion/overlap. Severe occlusion, distant
collisions, hood/roadside boxes, rapid camera motion, track-ID changes, and missing
source frames can still cause false alarms or missed detections.
