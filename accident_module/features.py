"""
Runtime feature extraction for the accident model.

IMPORTANT: this file must stay numerically identical to training/ccd_common.py.
If you change a feature here, the model must be retrained.

Per-frame features : CLIP ViT-B/32 image embedding (512, L2-normalised) + 3 motion values.
Per-window features: 16 frames (1.6 s at 10 FPS) -> 1041 values (window_vector).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

MODEL_ID = "openai/clip-vit-base-patch32"
WIN = 16            # frames per window (1.6 s at 10 FPS)
STRIDE = 2          # a new decision every 2 sampled frames (0.2 s)
TARGET_FPS = 10.0   # the model was trained on CCD clips (10 FPS)
MAX_WIDTH = 1280

_MODELS_DIR = Path(__file__).resolve().parent / "models"
_text_cache: dict = {}


def validate_frame(frame: np.ndarray) -> np.ndarray:
    if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("frame must be a non-empty HxWx3 BGR image")
    if frame.shape[0] <= 0 or frame.shape[1] <= 0:
        raise ValueError("frame must have positive height and width")
    if not (np.issubdtype(frame.dtype, np.integer) or np.issubdtype(frame.dtype, np.floating)):
        raise ValueError("frame must contain numeric pixel values")
    if np.issubdtype(frame.dtype, np.floating) and not np.isfinite(frame).all():
        raise ValueError("frame must contain finite pixel values")
    return frame


def _text():
    """CLIP text embeddings of the 3 prompts + logit scale (created by training/step4b_text.py)."""
    if not _text_cache:
        path = _MODELS_DIR / "clip_text.npz"
        if not path.is_file():
            raise FileNotFoundError(f"CLIP text embedding file not found: {path}")
        try:
            with np.load(path) as data:
                text = np.array(data["text"], copy=True)
                scale = float(data["scale"])
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(f"CLIP text embedding file is unreadable or invalid: {path}") from exc
        if text.shape != (3, 512) or not np.isfinite(text).all():
            raise ValueError(f"CLIP text embeddings must be finite with shape (3, 512): {path}")
        if not np.isfinite(scale):
            raise ValueError(f"CLIP text embedding scale must be finite: {path}")
        _text_cache["text"], _text_cache["scale"] = text, scale
    return _text_cache["text"], _text_cache["scale"]


class ClipEmbedder:
    """CLIP ViT-B/32 image embedder (BGR frames in, (n, 512) float16 out). Loaded lazily."""

    def __init__(self, device: str | None = None, batch: int = 32):
        self.batch = batch
        self._device = device
        self._model = None
        self._proc = None

    def _load(self):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self._torch = torch
        dev = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._device = dev
        self._model = CLIPModel.from_pretrained(MODEL_ID).to(dev).eval()
        self._proc = CLIPProcessor.from_pretrained(MODEL_ID)

    def __call__(self, frames_bgr) -> np.ndarray:
        if len(frames_bgr) == 0:
            raise ValueError("at least one frame is required for CLIP embedding")
        for frame in frames_bgr:
            validate_frame(frame)
        if self._model is None:
            self._load()
        torch = self._torch
        out = []
        with torch.no_grad():
            for i in range(0, len(frames_bgr), self.batch):
                rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames_bgr[i:i + self.batch]]
                x = self._proc(images=rgb, return_tensors="pt")["pixel_values"].to(self._device)
                # projection computed explicitly: get_image_features() returns different types across versions
                e = self._model.visual_projection(self._model.vision_model(pixel_values=x).pooler_output)
                out.append(torch.nn.functional.normalize(e, dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float16)


class MotionTracker:
    """Frame-to-frame motion: [mean abs diff, mean optical-flow magnitude, std of magnitude]."""

    def __init__(self):
        self._prev = None

    def reset(self):
        self._prev = None

    def update(self, frame_bgr) -> np.ndarray:
        validate_frame(frame_bgr)
        g = cv2.cvtColor(cv2.resize(frame_bgr, (160, 90)), cv2.COLOR_BGR2GRAY)
        if self._prev is None:
            self._prev = g
            return np.zeros(3, np.float32)
        flow = cv2.calcOpticalFlowFarneback(self._prev, g, None, 0.5, 2, 15, 2, 5, 1.1, 0)
        mag = np.linalg.norm(flow, axis=2)
        out = np.array([np.abs(g.astype(np.float32) - self._prev).mean(), mag.mean(), mag.std()], np.float32)
        self._prev = g
        return out


def window_vector(emb: np.ndarray, mot: np.ndarray, s: int, e: int) -> np.ndarray:
    """Feature vector of the window [s, e). Order: motion(12) + clip(5) + embedding(1024) = 1041."""
    if (emb.ndim != 2 or mot.ndim != 2 or s < 0 or e - s != WIN
            or e > len(emb) or e > len(mot) or emb.shape[1] != 512 or mot.shape[1] != 3):
        raise ValueError("window features require 16 embeddings of width 512 and 16 motion rows of width 3")
    text, scale = _text()
    E, M, h = emb[s:e].astype(np.float32), mot[s:e], (e - s) // 2
    if not np.isfinite(E).all() or not np.isfinite(M).all():
        raise ValueError("window features must contain only finite values")
    lg = scale * E @ text.T
    p = np.exp(lg - lg.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    clip = np.r_[p.mean(0), p[:, 0].max(), p[h:, 0].mean() - p[:h, 0].mean()]
    motion = np.r_[M.mean(0), M.max(0), M.std(0), M[h:].mean(0) - M[:h].mean(0)]
    embf = np.r_[E.mean(0), E[h:].mean(0) - E[:h].mean(0)]
    return np.r_[motion, clip, embf]


def resize_max(frame: np.ndarray, max_width: int = MAX_WIDTH) -> np.ndarray:
    validate_frame(frame)
    h, w = frame.shape[:2]
    if w > max_width:
        return cv2.resize(frame, (max_width, int(h * max_width / w)))
    return frame
