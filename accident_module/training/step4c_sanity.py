import csv, glob
import numpy as np

t = np.load("clip_text.npz"); text, scale = t["text"], float(t["scale"])
meta = {r["vid"]: r for r in csv.DictReader(open("meta_crash.csv", encoding="utf-8"))}

pre, post = [], []
mpre, mpost = [], []
for f in sorted(glob.glob("feats/crash_*.npz")):
    vid = f.split("crash_")[1][:-4]
    d = np.load(f)
    e = d["emb"].astype(np.float32)
    logits = scale * e @ text.T
    p = np.exp(logits - logits.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    onset = int(meta[vid]["onset"])
    pre.append(p[:onset].mean(0)); post.append(p[onset:].mean(0))
    mpre.append(d["motion"][:onset].mean(0)); mpost.append(d["motion"][onset:].mean(0))

print("videos used:", len(pre))
print("CLIP [accident, normal, stopped] before onset:", np.mean(pre, 0).round(3))
print("CLIP [accident, normal, stopped] after  onset:", np.mean(post, 0).round(3))
print("motion [diff, flow_mean, flow_std] before:", np.mean(mpre, 0).round(3))
print("motion [diff, flow_mean, flow_std] after :", np.mean(mpost, 0).round(3))