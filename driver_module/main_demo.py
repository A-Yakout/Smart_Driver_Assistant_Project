import cv2
from shahd_test import FaceTracker
from indicators import IndicatorEngine

SOURCE = 0   # أو "test_video.mp4" لفيديو مسجل

cap = cv2.VideoCapture(SOURCE, cv2.CAP_DSHOW) if isinstance(SOURCE, int) else cv2.VideoCapture(SOURCE)
tracker, engine = FaceTracker(), IndicatorEngine()

while True:
    ok, frame = cap.read()
    if not ok:
        print("camera_error / end of video")
        break
    res = tracker.process_frame(frame)
    ind = engine.update(res)

    def f(v): return "--" if v is None else f"{v:.2f}"
    lines = [f"status: {res.face_status} | calib: {res.calib_state}",
             f"EAR {f(ind.ear)}  MAR {f(ind.mar)}  PERCLOS {f(ind.perclos)}",
             f"blinks/min {f(ind.blink_rate)}  closure {f(ind.closure_duration)}s"]
    if ind.prolonged_closure:
        lines.append("PROLONGED CLOSURE!")
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (15, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
    cv2.imshow("Driver Monitoring", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()