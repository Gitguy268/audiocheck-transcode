"""Encoders and settings the model never trained on, on test-split tracks, scored like audiocheck would.

python scripts/unseen_encoders.py [--tracks 6]   -> artifacts/unseen_encoders.json
"""
import argparse, json, subprocess, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import features as F  # noqa: E402

VARIANTS = {  # name -> encoder args, container
    "lossless (original)": None,
    "MP3 192 kbps CBR (LAME)": (["-c:a", "libmp3lame", "-b:a", "192k"], "mp3"),
    "MP3 V0 (LAME VBR)": (["-c:a", "libmp3lame", "-q:a", "0"], "mp3"),
    "AAC 256 kbps (Apple AudioToolbox)": (["-c:a", "aac_at", "-b:a", "256k"], "m4a"),
    "AAC 192 kbps (FFmpeg)": (["-c:a", "aac", "-b:a", "192k"], "m4a"),
    "Opus 128 kbps": (["-c:a", "libopus", "-b:a", "128k"], "ogg"),
    "Vorbis q6 (~192 kbps)": (["-c:a", "libvorbis", "-q:a", "6"], "ogg"),
}


def run(args):
    return subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-y", *args], capture_output=True, check=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", type=int, default=8)
    a = ap.parse_args()
    labels = json.load(open(ROOT / "artifacts" / "labels.json"))
    sess = ort.InferenceSession(str(ROOT / "artifacts" / "transcode_detector.onnx"), providers=["CPUExecutionProvider"])
    man = {j["id"]: j for j in map(json.loads, open(ROOT / "raw" / "manifest.jsonl"))}
    test = [t for t in json.load(open(ROOT / "data" / "test_meta.json"))["tracks"] if t["id"] in man]
    tmp = ROOT / "tmp" / "unseen"
    tmp.mkdir(parents=True, exist_ok=True)
    scores = defaultdict(list)
    for t in test[:: max(1, len(test) // a.tracks)][: a.tracks]:
        src = ROOT / "raw" / man[t["id"]]["path"]
        sr = 48000 if t["sr"] == 48000 else 44100
        orig = tmp / "orig.wav"
        run(["-ss", "15", "-t", "60", "-i", str(src), "-ar", str(sr), "-c:a", "pcm_s16le", str(orig)])
        for name, v in VARIANTS.items():
            path = orig
            if v:
                enc = tmp / f"x.{v[1]}"
                run(["-i", str(orig), *v[0], str(enc)])
                path = tmp / "y.wav"
                run(["-i", str(enc), "-ar", str(sr), "-c:a", "pcm_s16le", str(path)])
            raw = run(["-i", str(path), "-f", "f32le", "-ac", "2", "pipe:1"])
            x = list(np.frombuffer(raw, "<f4").reshape(-1, 2).T)
            p, _ = F.patches(x, F.loud_chunks(x, 8))
            b, _ = sess.run(None, {"patches": p[:, None].astype(np.float32) / 255})
            scores[name].append(float((1 / (1 + np.exp(b[:, 0] - b[:, 1]))).mean()))
    thr = labels["threshold"]
    out = {name: {"files": len(s), "flagged_lossy": int(sum(v > thr for v in s)), "mean_p_lossy": round(float(np.mean(s)), 3)}
           for name, s in scores.items()}
    json.dump({"threshold": thr, "note": "60 s excerpts of test-split tracks, 16-bit WAV, at 44.1 or 48 kHz", "results": out},
              open(ROOT / "artifacts" / "unseen_encoders.json", "w"), indent=1)
    for name, r in out.items():
        print(f"{name:<36} {r['flagged_lossy']}/{r['files']} flagged, mean p {r['mean_p_lossy']}")


if __name__ == "__main__":
    main()
