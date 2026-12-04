"""Run RGB Console's detector on distinct JPEG snapshots from a running console."""
import argparse
import json
import time
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np

from board.yoloe import Detector


def snapshot(url):
    with urllib.request.urlopen(url, timeout=8) as response:
        if response.headers.get_content_type() != "image/jpeg":
            raise ValueError("Expected an RGB Console JPEG snapshot")
        frame_id = response.headers.get("X-RGB-Frame-ID")
        data = response.read(8 * 1024 * 1024 + 1)
    if not frame_id or len(data) > 8 * 1024 * 1024:
        raise ValueError("Missing frame identity or oversized snapshot")
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Cannot decode JPEG snapshot")
    return frame_id, frame


def classify(detector, url, count):
    seen = set()
    while len(seen) < count:
        deadline = time.monotonic() + 20
        while True:
            frame_id, frame = snapshot(url)
            if frame_id not in seen:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError("Camera stopped delivering new frames")
            time.sleep(0.25)
        detections, latency = detector.detect(frame)
        seen.add(frame_id)
        yield {"frame": frame_id, "inference_ms": latency, "detections": detections}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="RGB Console application base URL")
    parser.add_argument("--frames", type=int, default=3)
    parser.add_argument("--model-dir", type=Path, default=Path("models/yoloe-26n-pf-320"))
    args = parser.parse_args()
    base = urlsplit(args.source)
    if base.scheme not in {"https", "http"} or not base.hostname or base.username or base.password or base.query or base.fragment:
        parser.error("Supply an HTTP(S) application URL without credentials, query or fragment")
    if not 1 <= args.frames <= 1000:
        parser.error("--frames must be between 1 and 1000")
    detector = Detector(args.model_dir / "model.onnx", args.model_dir / "manifest.json")
    for row in classify(detector, args.source.rstrip("/") + "/api/camera/color/snapshot.jpg", args.frames):
        print(json.dumps(row), flush=True)
    print(json.dumps({"frames": args.frames, "model": detector.model, "provider": detector.config["provider"]}))


if __name__ == "__main__":
    main()
