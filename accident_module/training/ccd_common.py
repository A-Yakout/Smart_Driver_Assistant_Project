import numpy as np, cv2, torch

MODEL = "openai/clip-vit-base-patch32"
_t = np.load("clip_text.npz")
TEXT, SCALE = _t["text"], float(_t["scale"])
WIN, STRIDE = 16, 2
_clip = {}

def _load_clip():
    if not _clip:
        from transformers import CLIPModel, CLIPProcessor
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _clip.update(dev=dev, model=CLIPModel.from_pretrained(MODEL).to(dev).eval(),
                     proc=CLIPProcessor.from_pretrained(MODEL))
    return _clip

@torch.no_grad()
def clip_emb(frames, batch=32):
    c = _load_clip()
    out = []
    for i in range(0, len(frames), batch):
        rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames[i:i + batch]]
        x = c["proc"](images=rgb, return_tensors="pt")["pixel_values"].to(c["dev"])
        e = c["model"].visual_projection(c["model"].vision_model(pixel_values=x).pooler_output)
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
    return np.concatenate(out).astype(np.float16)

def motion_feats(frames):
    g = [cv2.cvtColor(cv2.resize(f, (160, 90)), cv2.COLOR_BGR2GRAY) for f in frames]
    out = np.zeros((len(g), 3), np.float32)       # diff, flow_mean, flow_std
    for i in range(1, len(g)):
        flow = cv2.calcOpticalFlowFarneback(g[i - 1], g[i], None, 0.5, 2, 15, 2, 5, 1.1, 0)
        mag = np.linalg.norm(flow, axis=2)
        out[i] = [np.abs(g[i].astype(np.float32) - g[i - 1]).mean(), mag.mean(), mag.std()]
    out[0] = out[1]
    return out

def read_subsampled(path, target_fps=10.0):
    """Read a video and keep ~target_fps frames/s (CCD is 10 FPS)."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps < 1:
        fps = 30.0
    step = max(1, round(fps / target_fps))
    frames, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            if f.shape[1] > 1280:
                f = cv2.resize(f, (1280, int(f.shape[0] * 1280 / f.shape[1])))
            frames.append(f)
        i += 1
    cap.release()
    return frames, fps, step

def window_vector(emb, mot, s, e):
    """Must stay identical to window_feats in step5_train.py (order: motion, clip, emb)."""
    E, M, h = emb[s:e].astype(np.float32), mot[s:e], (e - s) // 2
    lg = SCALE * E @ TEXT.T
    p = np.exp(lg - lg.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    clip = np.r_[p.mean(0), p[:, 0].max(), p[h:, 0].mean() - p[:h, 0].mean()]
    motion = np.r_[M.mean(0), M.max(0), M.std(0), M[h:].mean(0) - M[:h].mean(0)]
    embf = np.r_[E.mean(0), E[h:].mean(0) - E[:h].mean(0)]
    return np.r_[motion, clip, embf]

def context_vector(emb, mot, s, e):
    """Change relative to the window right before this one (needs s >= e - s)."""
    ps = s - (e - s)
    E_cur = emb[s:e].astype(np.float32).mean(0); E_prev = emb[ps:s].astype(np.float32).mean(0)
    return np.r_[E_cur - E_prev, mot[s:e].mean(0) - mot[ps:s].mean(0)]

def full_vector(emb, mot, s, e):
    return np.r_[window_vector(emb, mot, s, e), context_vector(emb, mot, s, e)]