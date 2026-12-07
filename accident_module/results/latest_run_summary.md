# Latest Accident Module Run

Run date: 2026-12-07

## Method

The existing model weights and `models/accident_cfg.json` were not modified. The sweep evaluated the fixed thresholds `0.28843173355995855`, `0.50`, `0.60`, and `0.70` with persistence `2` and `3`; it did not train a model or select a preferred operating point.

Command:

```powershell
python -m accident_module.sensitivity_sweep `
  --crash-dir "D:\el-kolaya\Graduation Project\CarCrash\acc_videos" `
  --normal-dir "D:\el-kolaya\Graduation Project\CarCrash\normal_videos" `
  --hard-negative-dir "D:\el-kolaya\Graduation Project\CarCrash\hard_negatives"
```

The CSV contains aggregate processing metrics and metric definitions; per-video processing times were printed during the run.

## CCD out-of-fold results

The OOF file contained 33,890 rows across 2,500 clips: 1,500 crash clips and 1,000 normal clips. Recall uses the 1,379 crash clips with at least one positive labeled window. The selected OOF policy mirrors `training/step6_eval.py`: persistence rolls over available rows, including gaps in window starts. There were 1,379 gap transitions. Runtime, real-time factor, and effective FPS are not available for precomputed OOF scores.

| Threshold | Persistence | Crash clips detected / eligible | Recall | Normal clips with false alarms | Alarm events |
|---:|---:|---:|---:|---:|---:|
| 0.28843173355995855 | 2 | 1323 / 1379 | 0.9594 | 4 / 1000 | 1479 |
| 0.28843173355995855 | 3 | 1281 / 1379 | 0.9289 | 3 / 1000 | 1451 |
| 0.50 | 2 | 1198 / 1379 | 0.8687 | 2 / 1000 | 1351 |
| 0.50 | 3 | 1111 / 1379 | 0.8057 | 1 / 1000 | 1249 |
| 0.60 | 2 | 1091 / 1379 | 0.7912 | 2 / 1000 | 1225 |
| 0.60 | 3 | 973 / 1379 | 0.7056 | 1 / 1000 | 1081 |
| 0.70 | 2 | 944 / 1379 | 0.6846 | 1 / 1000 | 1055 |
| 0.70 | 3 | 822 / 1379 | 0.5961 | 1 / 1000 | 898 |

## Local external video results

The run processed all 25 supplied videos: 8 crash, 11 normal, and 6 hard-negative clips. All 8 crash clips had onset labels. Crash detection follows `training/step8b_external.py` (alarm at or after `onset_s - 1.0`). Normal/hard-negative false alarms count clips with any confirmed alarm. Alarm-event totals apply the monitor's 5-second cooldown.

| Threshold | Persistence | Crash clips detected / 8 | Normal clips with false alarms / 11 | Hard-negative clips with false alarms / 6 | Alarm events |
|---:|---:|---:|---:|---:|---:|
| 0.28843173355995855 | 2 | 6 / 8 | 1 / 11 | 4 / 6 | 19 |
| 0.28843173355995855 | 3 | 6 / 8 | 1 / 11 | 4 / 6 | 19 |
| 0.50 | 2 | 5 / 8 | 0 / 11 | 4 / 6 | 12 |
| 0.50 | 3 | 5 / 8 | 0 / 11 | 3 / 6 | 10 |
| 0.60 | 2 | 4 / 8 | 0 / 11 | 1 / 6 | 8 |
| 0.60 | 3 | 4 / 8 | 0 / 11 | 1 / 6 | 8 |
| 0.70 | 2 | 4 / 8 | 0 / 11 | 0 / 6 | 6 |
| 0.70 | 3 | 3 / 8 | 0 / 11 | 0 / 6 | 5 |

Local video processing was performed once and its score timelines were reused for each operating point:

- Total processing time: **1599.351 s**
- Total video duration: **560.149 s**
- Real-time factor: **0.3502x**
- Effective throughput: **13.0966 FPS**
- Slowest clip: `normal_03.mp4`, **718.777 s**
- Warning: Hugging Face Hub requests were unauthenticated.

These are measured outputs, not a recommendation or a threshold selection. The local external sample is small; the OOF persistence calculation rolls across available rows despite the reported window-start gaps.
