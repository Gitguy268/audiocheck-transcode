"""Score a checkpoint on the test split, next to audiocheck's cutoff heuristic, and pick the binary threshold on val.

python eval.py --ckpt runs/main/best.pt --data data --out artifacts
"""
import argparse, json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import features as F
from train import CLASSES, Detector, Patches, to_tensor


@torch.no_grad()
def predict(model, data, device, batch=256):
    pb, cl = [], []
    for i in range(0, len(data), batch):
        b, c = model(to_tensor(data.get(np.arange(i, min(i + batch, len(data)))), device))
        pb.append(b.float().softmax(1)[:, 1].cpu().numpy())
        cl.append(c.float().cpu().numpy())
    return np.concatenate(pb), np.concatenate(cl)


def rate(pred, mask):
    return None if not mask.any() else round(float(pred[mask].mean()), 4)


ACOUSTIC = {"classical", "folk", "jazz", "guitarset", "ambient", "field"}


def file_level(y, p_lossy, codec_logits, track_of, tracks, k=8):
    """One file = one (track, class). Like src/transcode.ts: k evenly spaced chunks, mean p, mean codec logits.
    Stored chunks are already in time order and loud, so F.pick on them is the JS rule."""
    groups = defaultdict(list)
    for i, (t, c) in enumerate(zip(track_of, y)):
        groups[(t, c)].append(i)
    fy, fp, fc, tags = [], [], [], []
    for (t, c), ids in groups.items():
        ids = F.pick(ids, k)
        fy.append(c)
        fp.append(p_lossy[ids].mean())
        fc.append(codec_logits[ids].mean(0).argmax())
        tags.append(tracks[t]["tag"])
    return np.array(fy), np.array(fp), np.array(fc), np.array(tags)


def report(y, p_lossy, codec_logits, cutoff, sr, tracks, track_of, thr, file_thr):
    """Chunk- and file-level numbers for the model and for the cutoff heuristic."""
    lossless = y == 0
    model_lossy = p_lossy > thr
    base = {lim: np.array([F.baseline_lossy(c or None, s, lim) for c, s in zip(cutoff, sr)]) for lim in (21000, 19500)}
    tag = np.array([tracks[t]["tag"] for t in track_of])
    acoustic = np.array([tracks[t]["acoustic"] for t in track_of])
    trusted = np.array([tracks[t]["trusted"] for t in track_of])
    synth_roll = tag == "synthetic-rolloff"
    real = ~np.char.startswith(tag.astype(str), "synthetic")
    subsets = {
        "all lossless": lossless,
        "real-music lossless (pre-filtered by the heuristic)": lossless & real,
        "acoustic/ambient real lossless": lossless & acoustic & real,
        "trusted studio lossless (Musopen, GuitarSet)": lossless & trusted & real,
        "synthetic gentle-rolloff lossless": lossless & synth_roll,
    }
    fp = {k: {"model": rate(model_lossy, m), "cutoff_21k": rate(base[21000], m), "cutoff_19k5": rate(base[19500], m),
              "chunks": int(m.sum())} for k, m in subsets.items()}

    pred = codec_logits.argmax(1)
    cm = np.zeros((len(CLASSES), len(CLASSES)), int)
    np.add.at(cm, (y, pred), 1)
    out = {
        "chunk_threshold": thr,
        "chunk": {
            "codec_accuracy": round(float((pred == y).mean()), 4),
            "binary_accuracy": round(float((model_lossy == ~lossless).mean()), 4),
            "binary_accuracy_cutoff_21k": round(float((base[21000] == ~lossless).mean()), 4),
            "recall_per_class": {c: {"model": rate(model_lossy, y == k) if k else None,
                                     "cutoff_21k": rate(base[21000], y == k) if k else None,
                                     "codec_top1": rate(pred == k, y == k)} for k, c in enumerate(CLASSES)},
            "by_rate": {str(r): {"codec_accuracy": rate(pred == y, sr == r), "binary_accuracy": rate(model_lossy == ~lossless, sr == r),
                                 "lossless_fp": rate(model_lossy, lossless & (sr == r))} for r in F.RATES},
            "false_positive_rate": fp,
        },
        "confusion_matrix": {"labels": CLASSES, "rows_true_cols_pred": cm.tolist()},
    }
    fy, fp_, fc, tags = file_level(y, p_lossy, codec_logits, track_of, tracks)
    fl = fp_ > file_thr
    acoustic_real = np.array([t not in ("synthetic", "synthetic-rolloff") and t in ACOUSTIC for t in tags])
    out["file"] = {"threshold": file_thr, "files": len(fy), "lossless_files": int((fy == 0).sum()),
                   "codec_accuracy": round(float((fc == fy).mean()), 4),
                   "binary_accuracy": round(float((fl == (fy != 0)).mean()), 4),
                   "lossless_fp": rate(fl, fy == 0), "acoustic_ambient_lossless_fp": rate(fl, (fy == 0) & acoustic_real),
                   "acoustic_ambient_lossless_files": int(((fy == 0) & acoustic_real).sum()),
                   "synthetic_rolloff_fp": rate(fl, (fy == 0) & (tags == "synthetic-rolloff")),
                   "transcode_recall": rate(fl, fy != 0),
                   "recall_per_class": {c: rate(fl, fy == k) for k, c in enumerate(CLASSES) if k}}
    return out


def pick_threshold(y, p, max_fp=0.02):
    """Lowest threshold whose val lossless FP rate is at most max_fp (more recall for the same FP budget)."""
    for t in np.linspace(0.05, 0.995, 190):
        if (p[y == 0] > t).mean() <= max_fp:
            return round(float(t), 3)
    return 0.995


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/main/best.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    dev = torch.device(a.device)
    model = Detector().to(dev).eval()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    d = Path(a.data)

    vm = json.load(open(d / "val_meta.json"))
    pv, _ = predict(model, Patches(d / "val_x.npy"), dev)
    yv = np.array(vm["y"])
    # Picked on val chunks (~1,150 lossless) and used for file means too: on ~40 val lossless files a
    # "2% FP" rule only means "above every one of them", which overfits (0.24 here, 14/65 test files flagged).
    thr = pick_threshold(yv, pv)
    file_thr = thr

    tm = json.load(open(d / "test_meta.json"))
    pt, ct = predict(model, Patches(d / "test_x.npy"), dev)
    y, cut, sr = np.array(tm["y"]), np.array(tm["cutoff"]), np.array(tm["sr"])
    args = (y, pt, ct, cut, sr, tm["tracks"], np.array(tm["track"]))
    res = {"checkpoint_step": ck["step"], "test_tracks": len(tm["tracks"]), "test_chunks": len(y),
           "at_chosen_thresholds": report(*args, thr, file_thr), "at_0.5": report(*args, 0.5, 0.5)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "metrics.json", "w"), indent=1)
    json.dump({"classes": CLASSES, "binary": ["lossless", "transcoded_or_upsampled"], "threshold": file_thr,
               "threshold_note": "compare with the mean p over up to 8 loud chunks of a file (classifyTranscode); chosen on validation chunks for <=2% false positives",
               "input": {"shape": [1, F.ROWS, F.FRAMES], "fft": F.N, "hop": F.HOP, "pool": F.POOL, "db_range": [F.DB_LO, F.DB_HI],
                         "rates": list(F.RATES), "chunk_samples": F.CHUNK, "value": "uint8 patch / 255"}},
              open(out / "labels.json", "w"), indent=1)
    r = res["at_chosen_thresholds"]
    print(json.dumps({"chunk_threshold": thr, "file_threshold": file_thr, "chunk": {k: r["chunk"][k] for k in ("codec_accuracy", "binary_accuracy", "binary_accuracy_cutoff_21k")},
                      "fp": r["chunk"]["false_positive_rate"], "file": r["file"]}, indent=1))
    print("confusion matrix, rows = true, columns = predicted, same order")
    for k, row in enumerate(r["confusion_matrix"]["rows_true_cols_pred"]):
        print(f"{CLASSES[k]:>10}", " ".join(f"{v:6d}" for v in row))


if __name__ == "__main__":
    main()
