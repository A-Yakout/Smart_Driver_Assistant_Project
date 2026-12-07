import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from accident_module import features
from accident_module.accident_monitor import AccidentMonitor
from accident_module.run_demo import _output_file, resolve_out_dir, run_with_window


class StubModel:
    def __init__(self, scores=None):
        self.scores = np.array(scores if scores is not None else [[0.9, 0.1]])

    def predict_proba(self, _features):
        return self.scores


def make_monitor(**kwargs):
    kwargs.setdefault("model", StubModel())
    kwargs.setdefault("embedder", lambda frames: np.zeros((len(frames), 512), np.float32))
    return AccidentMonitor(**kwargs)


class InputHardeningTests(unittest.TestCase):
    def test_invalid_operating_parameters_are_rejected(self):
        for kwargs, message in (
            ({"threshold": 0.0}, "threshold"),
            ({"threshold": float("nan")}, "threshold"),
            ({"persistence": 0}, "persistence"),
            ({"persistence": 1.5}, "persistence"),
            ({"cooldown_s": -0.1}, "cooldown_s"),
            ({"cooldown_s": float("inf")}, "cooldown_s"),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaisesRegex(ValueError, message):
                make_monitor(**kwargs)

    def test_missing_config_is_reported_before_loading(self):
        with self.assertRaisesRegex(FileNotFoundError, "model config file not found"):
            make_monitor(cfg_path=Path("missing-accident-config.json"))

    def test_missing_weights_and_clip_text_are_reported(self):
        with self.assertRaisesRegex(FileNotFoundError, "model weights file not found"):
            AccidentMonitor(model_path="missing-accident-weights.json")
        previous_cache = dict(features._text_cache)
        try:
            features._text_cache.clear()
            with tempfile.TemporaryDirectory() as model_dir, \
                    patch.object(features, "_MODELS_DIR", Path(model_dir)), \
                    self.assertRaisesRegex(FileNotFoundError, "CLIP text embedding file not found"):
                features._text()
        finally:
            features._text_cache.clear()
            features._text_cache.update(previous_cache)

    def test_invalid_frame_and_timestamp_are_rejected(self):
        monitor = make_monitor()
        with self.assertRaisesRegex(ValueError, "frame"):
            monitor.process_frame(None, 0.0)
        with self.assertRaisesRegex(ValueError, "height and width"):
            monitor.process_frame(np.zeros((0, 2, 3), np.uint8), 0.0)
        with self.assertRaisesRegex(ValueError, "timestamp"):
            monitor.process_frame(np.zeros((2, 2, 3), np.uint8), float("nan"))

    def test_invalid_max_seconds_is_rejected_before_opening_video(self):
        monitor = make_monitor()
        with self.assertRaisesRegex(ValueError, "max_seconds"):
            monitor.analyze_video("not-opened.mp4", max_seconds=0)

    def test_non_finite_model_score_is_rejected(self):
        monitor = make_monitor(model=StubModel([[float("nan"), 0.0]]))
        frame = np.zeros((8, 8, 3), np.uint8)
        for index in range(15):
            monitor.process_frame(frame, index / 10)
        with self.assertRaisesRegex(ValueError, "finite class scores"):
            monitor.process_frame(frame, 1.5)

    def test_relative_output_cannot_escape_module(self):
        self.assertEqual(resolve_out_dir("demo_out"), Path(__file__).resolve().parents[1] / "demo_out")
        with self.assertRaisesRegex(ValueError, "inside accident_module"):
            resolve_out_dir("..\\outside")
        with tempfile.TemporaryDirectory() as output_dir:
            path = _output_file(Path(output_dir), "events.jsonl")
            self.assertEqual(path.parent, Path(output_dir).resolve())
            with self.assertRaisesRegex(ValueError, "must remain inside"):
                _output_file(Path(output_dir), "..\\outside.jsonl")

    def test_window_exit_releases_capture_and_closes_windows(self):
        cap = Mock()
        cap.isOpened.return_value = True
        cap.get.return_value = 30.0
        cap.read.side_effect = [(True, np.zeros((8, 8, 3), np.uint8))]
        monitor = Mock()
        monitor.threshold = 0.288
        monitor.process_frame.return_value = SimpleNamespace(
            prob=None, alarm=False, new_window=False, event=None
        )
        with patch("accident_module.run_demo.cv2.VideoCapture", return_value=cap), \
                patch("accident_module.run_demo.cv2.namedWindow"), \
                patch("accident_module.run_demo.cv2.getWindowProperty", side_effect=[1.0, 0.0]), \
                patch("accident_module.run_demo.cv2.imshow"), \
                patch("accident_module.run_demo.cv2.waitKey", return_value=-1), \
                patch("accident_module.run_demo.cv2.destroyAllWindows") as destroy:
            result = run_with_window(monitor, "clip.mp4")
        cap.release.assert_called_once()
        destroy.assert_called_once()
        self.assertEqual(result["frames_read"], 1)

    def test_window_quit_keys_release_capture(self):
        for key in (ord("q"), 27):
            with self.subTest(key=key):
                cap = Mock()
                cap.isOpened.return_value = True
                cap.get.return_value = 30.0
                cap.read.return_value = (True, np.zeros((8, 8, 3), np.uint8))
                monitor = Mock()
                monitor.threshold = 0.288
                monitor.process_frame.return_value = SimpleNamespace(
                    prob=None, alarm=False, new_window=False, event=None
                )
                with patch("accident_module.run_demo.cv2.VideoCapture", return_value=cap), \
                        patch("accident_module.run_demo.cv2.namedWindow"), \
                        patch("accident_module.run_demo.cv2.getWindowProperty", return_value=1.0), \
                        patch("accident_module.run_demo.cv2.imshow"), \
                        patch("accident_module.run_demo.cv2.waitKey", return_value=key), \
                        patch("accident_module.run_demo.cv2.destroyAllWindows"):
                    run_with_window(monitor, "clip.mp4")
                cap.release.assert_called_once()


if __name__ == "__main__":
    unittest.main()
