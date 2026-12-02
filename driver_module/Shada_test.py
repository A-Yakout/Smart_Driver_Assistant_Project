import time
import uuid


class PhoneDetectorModule:
    def __init__(
        self,
        model,
        conf_threshold: float = 0.40,
        confirm_seconds: float = 0.8,
        target_label: str = "cell phone",
        module_name: str = "driver_monitoring.role4",
    ):
        self.model = model
        self.conf_threshold = conf_threshold
        self.confirm_seconds = confirm_seconds
        self.target_label = target_label
        self.module_name = module_name

        self.phone_start_time = None
        self.event_emitted = False

    def reset(self):
        self.phone_start_time = None
        self.event_emitted = False

    def process_frame(self, frame, fps: float, now: float | None = None):
        if now is None:
            now = time.perf_counter()

        results = self.model(frame, conf=self.conf_threshold, verbose=False)

        phone_detected = False
        best_conf = 0.0
        boxes_info = []

        for result in results:
            names = result.names

            for box in result.boxes:
                cls_id = int(box.cls[0])
                cls_name = names.get(cls_id, "")
                conf = float(box.conf[0])

                if cls_name == self.target_label and conf >= self.conf_threshold:
                    phone_detected = True
                    best_conf = max(best_conf, conf)

                    x1, y1, x2, y2 = map(
                        int, box.xyxy[0].tolist()
                    )
                    boxes_info.append((x1, y1, x2, y2, conf))

        status_text = "Status: Normal"
        status_color = (0, 160, 0)
        event = None

        if phone_detected:
            if self.phone_start_time is None:
                self.phone_start_time = now

            elapsed = now - self.phone_start_time

            if elapsed >= self.confirm_seconds:
                status_text = f"DISTRACTION: PHONE ({elapsed:.1f}s)"
                status_color = (0, 0, 220)

                if not self.event_emitted:
                    self.event_emitted = True

                    event = {
                        "event_id": str(uuid.uuid4()),
                        "type": "distraction",
                        "timestamp": now,
                        "severity": 2,
                        "confidence": round(best_conf, 3),
                        "module": self.module_name,
                        "status": "new",
                        "data": {
                            "reason": "phone_use",
                            "duration_sec": round(elapsed, 2),
                            "fps": round(fps, 1),
                        },
                    }
            else:
                status_text = f"Phone seen... ({elapsed:.1f}s)"
                status_color = (0, 120, 255)

        else:
            self.reset()

        return {
            "boxes": boxes_info,
            "status_text": status_text,
            "status_color": status_color,
            "event": event,
        }