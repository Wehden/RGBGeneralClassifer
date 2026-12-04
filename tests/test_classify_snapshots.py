from unittest.mock import Mock

import numpy as np

from board import classify_snapshots


def test_classify_runs_the_detector_once_per_distinct_frame(monkeypatch):
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    snapshots = iter([("first", frame), ("first", frame), ("second", frame)])
    monkeypatch.setattr(classify_snapshots, "snapshot", lambda url: next(snapshots))
    monkeypatch.setattr(classify_snapshots.time, "sleep", lambda _: None)
    detector = Mock()
    detector.detect.return_value = ([{"label": "cup"}], 7)
    rows = list(classify_snapshots.classify(detector, "http://example.invalid", 2))
    assert [row["frame"] for row in rows] == ["first", "second"]
    assert rows[0]["detections"] == [{"label": "cup"}]
    assert detector.detect.call_count == 2
