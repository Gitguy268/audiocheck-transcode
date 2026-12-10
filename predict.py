"""Check audio files with the ONNX model, the same way audiocheck's src/transcode.ts does.

python predict.py song.flac other.wav [--model artifacts/transcode_detector.onnx]
"""
import argparse, json, subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort

import features as F

HERE = Path(__file__).parent


def decode(path):
    """float32 channels at the file's own rate (no resampling), like Web Audio in audiocheck."""
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels",
                                      "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout)["streams"][0]
    sr, ch = int(info["sample_rate"]), int(info["channels"])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-f", "f32le", "pipe:1"], capture_output=True, check=True).stdout
    return list(np.frombuffer(raw, "<f4").reshape(-1, ch).T), sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--model", default=str(HERE / "artifacts" / "transcode_detector.onnx"))
    ap.add_argument("--labels", default=str(HERE / "artifacts" / "labels.json"))
    a = ap.parse_args()
    labels = json.load(open(a.labels))
    sess = ort.InferenceSession(a.model, providers=["CPUExecutionProvider"])
    for f in a.files:
        x, sr = decode(f)
        ids = F.loud_chunks(x, 8) if sr in F.RATES else []
        if not ids:
            print(f"{f}: not checked (needs 44.1 or 48 kHz and at least 3 s of sound, got {sr} Hz)")
            continue
        p, _ = F.patches(x, ids)
        b, c = sess.run(None, {"patches": p[:, None].astype(np.float32) / 255})
        p_lossy = float((1 / (1 + np.exp(b[:, 0] - b[:, 1]))).mean())
        lossy = p_lossy > labels["threshold"]
        codec = labels["classes"][int(c.mean(0).argmax())]
        verdict = f"lossy or upsampled, most like {codec}" if lossy else "lossless"
        print(f"{f}: {verdict} (p_lossy {p_lossy:.3f}, threshold {labels['threshold']}, {len(ids)} patches)")


if __name__ == "__main__":
    main()
