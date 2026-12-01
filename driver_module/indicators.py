from collections import deque
from dataclasses import dataclass
from typing import Optional


@dataclass
class Indicators:
    ear: Optional[float] = None
    mar: Optional[float] = None
    perclos: Optional[float] = None
    blink_rate: Optional[float] = None       # رمشة في الدقيقة
    blink_duration: Optional[float] = None   # مدة آخر رمشة (ثانية)
    closure_duration: Optional[float] = None # مدة الإغلاق الحالي (0 لو العين مفتوحة)
    prolonged_closure: bool = False


class IndicatorEngine:
    def __init__(self, smooth_n=5, closed_ratio=0.6, window_s=60.0, prolonged_s=1.0):
        # closed_ratio: العين "مقفولة" لو EAR أقل من 60% من baseline (اضبطوه بالتجربة)
        self.ear_buf = deque(maxlen=smooth_n)
        self.mar_buf = deque(maxlen=smooth_n)
        self.closed_ratio, self.window_s, self.prolonged_s = closed_ratio, window_s, prolonged_s
        self.samples = deque()      # (t, is_closed) لـ PERCLOS
        self.blinks = deque()       # (t, duration)
        self.closed_since = None
        self.last_blink_dur = None

    def _reset(self):
        self.ear_buf.clear(); self.mar_buf.clear()
        self.samples.clear(); self.blinks.clear()
        self.closed_since = None

    def update(self, res) -> Indicators:
        # no_face: كله None، مفيش أرقام مضللة
        if res.face_status != "ok" or res.raw_ear is None or res.baseline_ear is None:
            self._reset()
            return Indicators()

        t = res.timestamp
        self.ear_buf.append(res.raw_ear)
        ear = sum(self.ear_buf) / len(self.ear_buf)
        mar = None
        if res.raw_mar is not None:
            self.mar_buf.append(res.raw_mar)
            mar = sum(self.mar_buf) / len(self.mar_buf)

        # الإغلاق بنحسبه على القيمة الخام عشان نلقط الرمشة القصيرة
        is_closed = res.raw_ear < self.closed_ratio * res.baseline_ear

        closure = 0.0
        if is_closed:
            if self.closed_since is None:
                self.closed_since = t
            closure = t - self.closed_since
        elif self.closed_since is not None:
            dur = t - self.closed_since
            self.closed_since = None
            if dur < self.prolonged_s:          # رمشة عادية
                self.blinks.append((t, dur))
                self.last_blink_dur = dur

        # PERCLOS على نافذة زمنية بالـ timestamps
        self.samples.append((t, is_closed))
        while self.samples and t - self.samples[0][0] > self.window_s:
            self.samples.popleft()
        perclos = sum(c for _, c in self.samples) / len(self.samples)

        while self.blinks and t - self.blinks[0][0] > self.window_s:
            self.blinks.popleft()
        span = min(self.window_s, t - self.samples[0][0])
        blink_rate = len(self.blinks) * 60.0 / span if span >= 10 else None  # مبدأياً مش دقيق

        return Indicators(ear, mar, perclos, blink_rate,
                          self.last_blink_dur, closure, closure >= self.prolonged_s)
