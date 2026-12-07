# Changelog

Replaced the previous rule-based module (tracking + IoU/proximity + optional CLIP gate) with a model trained on the Car Crash Dataset.

# Accident Module (CCD-trained crash detector)

Part of **Smart AI Driver Assistant**. Takes a dashcam video / frame stream and reports a **suspected crash** as an event in the shared Event Schema (`type = "crash_suspected"`).

> Prototype for a graduation project. It is **not** a certified safety system, the score is **not** a calibrated probability, and **no emergency service or contact is notified** by this module. Notification, countdown and cancellation belong to the Emergency Response phase (Phase 7).

## What this module does (and does not)

| Does | Does not |
|---|---|
| Detects that a crash is happening / has just happened in the forward video | Warn about *danger before* the crash (TTC, near-miss) - that is the Road Monitoring team's job |
| Emits one `crash_suspected` event per alarm (with score and level) | Estimate real injury severity |
| Runs on CPU (CLIP is the bottleneck) | Guarantee detection of far / small crashes (they are detected late) |

## Folder structure

```
accident_module/
  __init__.py
  accident_monitor.py     # AccidentMonitor, AccidentEventEmitter  (the API to integrate)
  features.py             # runtime feature extraction (must match training/ccd_common.py)
  run_demo.py             # CLI: run on a video file
  models/
    accident_xgb.json     # trained XGBoost model (v1, baseline features, 1041 values/window)
    accident_cfg.json     # threshold + persistence chosen from cross-validation
    clip_text.npz         # CLIP text embeddings of the 3 prompts (created by training/step4b_text.py)
    experimental/         # context-feature model (NOT used: it did not help on external videos)
  training/               # everything needed to reproduce the model (see below)
  results/                # result tables and plots used in the report
  requirements.txt
```

## Quick start

From the project root (the folder that contains `accident_module/`):

```bash
pip install -r accident_module/requirements.txt
python -m accident_module.run_demo --input path/to/video.mp4 --out-dir accident_out --plot
```

Example output:

```
CRASH SUSPECTED | t=9.10s | score=0.95 | level=4 | id=1f3a9c2e
SUMMARY
video=acc_02 duration=13.1s events=1 max_prob=0.953 threshold=0.288 persistence=2
```

Written to `--out-dir`: `events.jsonl` (Event Schema, one JSON per line), `<video>_timeline.csv` (score over time) and optionally a PNG.
The first run downloads CLIP (`openai/clip-vit-base-patch32`, ~600 MB) from Hugging Face.

## Python API

```python
from accident_module import AccidentMonitor, AccidentEventEmitter

emitter = AccidentEventEmitter(trip_id="trip_001", driver_id="driver_001")
emitter.set_location(30.0444, 31.2357)           # simulated GPS from the Edge App
mon = AccidentMonitor(emitter=emitter)           # loads models/ automatically

for frame_bgr, t_seconds in frames:              # any FPS; the monitor sub-samples to ~10 FPS
    out = mon.process_frame(frame_bgr, t_seconds)
    if out.event:                                # dict in the Event Schema
        alert_engine.handle(out.event)
```

`AccidentOutput` fields: `ready` (False during the 1.6 s warm-up), `prob` (latest score), `alarm` (persistence-confirmed state), `event` (only on the frame where a new alarm starts), `new_window`.
Call `mon.reset()` at the start of every trip. `mon.analyze_video(path)` runs a whole file.

### Event example

```json
{
  "schema_version": "0.1",
  "event_id": "uuid",
  "trip_id": "trip_001",
  "driver_id": "driver_001",
  "type": "crash_suspected",
  "timestamp": "2026-12-07T10:15:00+00:00",
  "severity": 4,
  "confidence": 0.953,
  "module": "accident_detection",
  "location": {"lat": 30.0444, "lon": 31.2357, "simulated": true},
  "data": {"video_time_s": 9.1, "threshold": 0.288, "persistence_windows": 2, "model": "ccd_xgb_v1"},
  "status": "new"
}
```

`severity` (1-4) is derived from the score (`<0.4`, `<0.6`, `<0.8`, else 4). It is a confidence level, not injury severity.

## How it works

1. **Sampling** - frames are sub-sampled to ~10 FPS (the rate of the training clips).
2. **Per-frame features** - CLIP ViT-B/32 image embedding (512) + 3 motion values (frame difference, optical-flow mean and std).
3. **Window features** - the last 16 frames (1.6 s) -> 1041 values: motion statistics (12), CLIP zero-shot scores for *"car accident on road" / "normal traffic" / "cars stopped at traffic lights"* (5), mean embedding and its second-half-minus-first-half change (1024).
4. **Classifier** - XGBoost (300 trees, depth 4), one decision every 0.2 s.
5. **Decision** - score >= `threshold` (0.288) for `persistence` (2) consecutive windows -> alarm; one event per alarm with a 5 s cooldown.

Warm-up: no decision during the first 1.6 s of a trip. A crash that starts inside this period is not reported.

## Training data and protocol

- **Dataset:** Car Crash Dataset (CCD; Bao et al., ACM MM 2020): 1,500 crash clips + 3,000 normal clips (we used 1,000 normal clips), 50 frames at 10 FPS, per-frame accident labels. Academic use; download it yourself (not included).
- **Windows:** 16 frames; label 1 if >= 4 frames are after the crash onset, label 0 if none (before the crash or normal video); 1-3 frames are skipped as ambiguous. 33,890 windows (7,824 positive).
- **Negatives** come from the *same* crash videos (before the onset) and from normal videos, so the model cannot rely on the video source alone.
- **Split:** 5-fold `StratifiedGroupKFold` grouped by `youtubeID` (133 source videos) - clips from the same source never appear in both train and test.
- **Threshold** is chosen on out-of-fold predictions of crash windows (F-beta, beta = 2, favours recall) - never on the external test videos.

## Results (summary)

**Window level (5-fold CV, all folds):**

| Features | Model | AUC | PR-AUC |
|---|---|---|---|
| motion only | XGBoost | 0.775 | 0.590 |
| motion + CLIP scores | XGBoost | 0.815 | 0.638 |
| **motion + CLIP scores + embeddings (shipped)** | **XGBoost** | **0.926** | **0.797** |

Same-source check (crash videos only, before vs after the crash): AUC **0.888**; AUC of *normal vs pre-crash* is 0.963, i.e. the model also partly recognises the video source, so the 0.926 is optimistic. Use the crash-only numbers.

**Video level (CCD, 1,500 crash videos, thresholds from the other folds):** recall **0.884**, median time to detection **0.5 s** after the onset (p90 0.7 s), alarms on normal videos 0.4 %. Alarms *before* the onset: 78 % of crash videos, mostly right before the crash (9.5 % of windows > 2 s before the crash).

**External test (our own videos, never seen in training: 8 crash, 5-6 near-miss "hard negatives", 11 normal):**

| Threshold | Crashes found | Hard negatives with alarm | Normal videos with alarm |
|---|---|---|---|
| 0.288 (CV choice) | 5/8 | 4/5 | 1/11 |
| 0.70 (sensitivity only) | 4/8 | 0/5 | 0/11 |

Crashes missed at 0.288: two videos whose score stayed below the threshold. Near-misses (a truck or motorbike crossing very close, hard braking) are the main false-alarm source. The 8 / 11 / 5 sample is tiny - treat as indicative.

**Baseline for comparison:** the previous rule-based module (tracking + IoU/proximity, `--clip off`) raised an event somewhere in 6/8 crash videos but also in 4/6 hard negatives and 5/11 normal videos, and missed the crash in `acc_02`. The older evaluation of the earlier version (54 videos): F1 0.436 (rules + CLIP), 0.557 (LogisticRegression).

**Experiment that did not help:** adding "change vs the previous window" features. Better on CCD windows (AUC 0.766 -> 0.844 on windows that have context) but worse on long external videos (more alarms on normal videos). Kept in `training/experiments/` and `models/experimental/`.

## Known limitations

- **Late detection of far / small crashes** (the model needs the crash to look large and change the scene).
- **Near-misses / emergency braking** can look like a crash (CCD has none) -> false alarms. Intended mitigation: this module is the *trigger*; verification (simulated IMU, speed, driver state) and the cancellation countdown happen downstream.
- Trained on dashcam videos from YouTube (many from Russia / Asia), not Egyptian roads; the domain gap is not measured.
- Warm-up of 1.6 s; CLIP on CPU is slow (measure FPS on the demo laptop; a GPU or a lighter embedder helps).
- Clips in CCD are 5 s long, so "long normal driving" is under-represented in training.
- Scores are not calibrated; the thresholds are operating points, not guarantees.

## Reproducing the training

Run from `accident_module/training/` with the CCD folder as the data root (set the `CCD_ROOT` / paths at the top of each script):

| Step | Script | Output |
|---|---|---|
| 1 | `step1_check.py` | checks the annotation file -> `meta_crash.csv` |
| 2 | `step2_windows.py` | `windows.csv` |
| 3 | `step3_folds.py` | `windows_folds.csv` (grouped by youtubeID) |
| 4 | `step4b_text.py`, `step4_features.py` | `clip_text.npz`, per-video features in `feats/` (large, not committed) |
| 4c | `step4c_sanity.py` | sanity check of the features |
| 5 | `step5_train.py` | ablation table `ablation_window_level.csv`, `oof_predictions.csv` |
| 6 | `step6_eval.py` | video-level metrics |
| 7 | `step7_diagnose.py` | source-shortcut and distance-to-onset diagnostics |
| 8 | `step8a_train_final.py` | `accident_xgb.json`, `accident_cfg.json` |
| 8b-d | `step8b_external.py`, `step8c_plot.py`, `step8d_sheets.py` | external test, plots, frame sheets |
| 9 | `step9_run_tads1.py` | rule-based baseline on the same videos |

`ccd_common.py` holds the training-time feature code and must stay equal to `features.py`.

## Fixed-operating-point evaluation

Run from the project root and provide the local test-video folders:

```powershell
python -m accident_module.sensitivity_sweep `
  --crash-dir path\to\acc_videos `
  --normal-dir path\to\normal_videos `
  --hard-negative-dir path\to\hard_negatives
```

The script reads the saved CCD OOF scores and scores each local video once, then evaluates the requested threshold/persistence combinations without fitting or modifying the model or config. Results are written to `accident_module/results/sensitivity_sweep.csv`. OOF persistence follows `step6_eval.py` by rolling over available rows (gaps are reported); local crash detection follows `step8b_external.py` (alarm at or after one second before the labeled onset). Runtime metrics are measured only on local videos, not reconstructed for precomputed OOF predictions. The small external sample is descriptive and is not used to select an operating point.

## Integration checklist (for the Edge App)

- Feed frames in order with a timestamp in seconds; any FPS (the monitor sub-samples).
- Run it in its own worker; a decision takes about one CLIP forward pass per sampled frame.
- Handle `out.ready == False` as "no decision yet".
- Forward `out.event` to the Alert Engine / Emergency workflow; the event is written to `events.jsonl` when an emitter path is set.
- Use the **simulated** location from the Edge App (`emitter.set_location`).
