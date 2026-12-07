import os
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageSequence

EXTERNAL_ROOT = Path(os.environ.get("EXTERNAL_ROOT", "external_videos"))
for folder in ("hard_negatives", "acc_videos", "normal_videos"):
    for gif in sorted((EXTERNAL_ROOT / folder).glob("*.gif")):
        out = gif.with_suffix(".mp4")
        if out.exists():
            continue
        im = Image.open(gif)
        frames, durs = [], []
        for fr in ImageSequence.Iterator(im):
            d = fr.info.get("duration", 100)
            durs.append(100 if d <= 10 else d)          # browsers treat <=10 ms as 100 ms
            frames.append(cv2.cvtColor(np.array(fr.convert("RGB")), cv2.COLOR_RGB2BGR))
        fps = 1000.0 / float(np.mean(durs))
        h, w = frames[0].shape[:2]
        wr = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        for f in frames:
            wr.write(f)
        wr.release()
        print(f"{gif.name} -> {out.name} | {len(frames)} frames | {fps:.1f} FPS | {len(frames)/fps:.1f} s")