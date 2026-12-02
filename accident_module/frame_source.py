from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass
class FramePacket:
    frame: np.ndarray
    frame_index: int
    timestamp_sec: float


class FrameSource:
    def __init__(self, source: str | int, realtime: bool = False) -> None:
        self.realtime = realtime
        self.source = source
        self.capture: cv2.VideoCapture | None = None
        self.fps = 25.0
        self.width = 0
        self.height = 0

    @classmethod
    def video(cls, path: str | Path, realtime: bool = False) -> "FrameSource":
        return cls(str(path), realtime=realtime)

    @classmethod
    def webcam(cls, index: int = 0) -> "FrameSource":
        return cls(index, realtime=False)

    @classmethod
    def rtsp(cls, url: str) -> "FrameSource":
        return cls(url, realtime=False)

    def __enter__(self) -> "FrameSource":
        if isinstance(self.source, int):
            self.capture = cv2.VideoCapture(self.source)
        else:
            self.capture = cv2.VideoCapture(self.source)
        if not self.capture.isOpened():
            raise RuntimeError(f"Unable to open frame source: {self.source}")
        fps = float(self.capture.get(cv2.CAP_PROP_FPS))
        self.fps = fps if fps > 0 else 25.0
        self.width = int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return self

    def __iter__(self) -> Iterator[FramePacket]:
        if self.capture is None:
            raise RuntimeError("FrameSource is not opened")
        frame_index = 0
        while True:
            loop_start = time.perf_counter()
            ok, frame = self.capture.read()
            if not ok:
                break
            yield FramePacket(
                frame=frame,
                frame_index=frame_index,
                timestamp_sec=frame_index / self.fps,
            )
            frame_index += 1
            if self.realtime:
                remaining = (1.0 / self.fps) - (time.perf_counter() - loop_start)
                if remaining > 0:
                    time.sleep(remaining)

    def __exit__(self, *_: object) -> None:
        if self.capture is not None:
            self.capture.release()
