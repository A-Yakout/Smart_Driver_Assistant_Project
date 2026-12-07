import csv
import os
from pathlib import Path
import cv2, numpy as np, torch
from transformers import CLIPModel, CLIPProcessor

CCD_ROOT = Path(os.environ.get("CCD_ROOT", "CarCrash/videos"))
OUT = Path("feats"); OUT.mkdir(exist_ok=True)
MODEL = "openai/clip-vit-base-patch32"      
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = CLIPModel.from_pretrained(MODEL).to(dev).eval()
proc = CLIPProcessor.from_pretrained(MODEL)

def read_frames(path):
    cap, fr = cv2.VideoCapture(str(path)), []
    while True:
        ok, f = cap.read()
        if not ok: break
        fr.append(f)
    cap.release()
    return fr

def motion_feats(frames):
    g = [cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY) for f in frames]
    out = np.zeros((len(g), 3), np.float32)      
    for i in range(1, len(g)):
        flow = cv2.calcOpticalFlowFarneback(g[i-1], g[i], None, 0.5, 2, 15, 2, 5, 1.1, 0)
        mag = np.linalg.norm(flow, axis=2)
        out[i] = [np.abs(g[i].astype(np.float32) - g[i-1]).mean(), mag.mean(), mag.std()]
    out[0] = out[1]
    return out

@torch.no_grad()
def clip_emb(frames):
    rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames]
    x = proc(images=rgb, return_tensors="pt")["pixel_values"].to(dev)
    out = model.vision_model(pixel_values=x).pooler_output
    e = model.visual_projection(out)
    return torch.nn.functional.normalize(e, dim=-1).cpu().numpy().astype(np.float16)
jobs = [("crash", r["vid"], CCD_ROOT / "Crash-1500" / f"{r['vid']}.mp4")
        for r in csv.DictReader(open("meta_crash.csv", encoding="utf-8"))]
jobs += [("normal", p.stem, p) for p in sorted((CCD_ROOT / "Normal").glob("*.mp4"))[:1000]]

for i, (src, vid, path) in enumerate(jobs):
    out = OUT / f"{src}_{vid}.npz"
    if out.exists(): continue
    frames = read_frames(path)
    if not frames: print("empty:", path); continue
    np.savez_compressed(out, emb=clip_emb(frames), motion=motion_feats(frames))
    if i % 50 == 0: print(f"{i}/{len(jobs)}", flush=True)
print("done")