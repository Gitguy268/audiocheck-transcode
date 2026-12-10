"""Build train/val/test spectrogram patches for 8 classes from raw/manifest.jsonl + synthetic tracks.

Per track: decode an excerpt at 44.1 or 48 kHz, drop it if it already has a brick-wall cutoff,
apply a random gain, then make every class through ffmpeg pipes (nothing but patches hits disk).
Every variant is quantised to the source bit depth, like a real fake FLAC, so classes differ only by codec.

python build_dataset.py --smoke      # 2 real + 2 synthetic tracks, into data-smoke/
python build_dataset.py              # everything, resumable (data/tracks/*.npz)
"""
import argparse, hashlib, json, os, subprocess
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import features as F

HERE = Path(__file__).parent
RAW = HERE / "raw"
CLASSES = ["lossless", "mp3_128", "mp3_320", "aac_128", "aac_256", "opus_96", "opus_160", "upsampled"]
CODECS = {  # class -> (encoder args, container)
    "mp3_128": (["-c:a", "libmp3lame", "-b:a", "128k"], "mp3"),
    "mp3_320": (["-c:a", "libmp3lame", "-b:a", "320k"], "mp3"),
    "aac_128": (["-c:a", "aac", "-b:a", "128k"], "adts"),
    "aac_256": (["-c:a", "aac", "-b:a", "256k"], "adts"),
    "opus_96": (["-c:a", "libopus", "-b:a", "96k", "-ar", "48000"], "ogg"),
    "opus_160": (["-c:a", "libopus", "-b:a", "160k", "-ar", "48000"], "ogg"),
}
EXCERPT_S = 150
MAX_CHUNKS = 40
# no ffmpeg here has soxr: swr with a long, steep filter instead
RESAMPLE = "resampler=swr:filter_size=128:phase_shift=12:cutoff=0.98"
ACOUSTIC = {"classical", "folk", "jazz", "guitarset", "ambient", "field", "synthetic-rolloff"}


def seed_of(s):
    return int(hashlib.sha1(s.encode()).hexdigest()[:8], 16)


def ff(args, data=None):
    r = subprocess.run(["ffmpeg", "-v", "error", *(["-nostdin"] if data is None else []), *args], input=data, capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr.decode()[-400:])
    return r.stdout


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
                          "stream=sample_rate,channels,bits_per_raw_sample,sample_fmt:format=duration",
                          "-of", "json", str(path)], capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    s = j["streams"][0]
    bits = int(s.get("bits_per_raw_sample") or 0) or (16 if s.get("sample_fmt", "").startswith("s16") else 24)
    return int(s["sample_rate"]), int(s["channels"]), 16 if bits <= 16 else 24, float(j["format"].get("duration", 0))


def quantise(x, bits):
    q = 2.0 ** (bits - 1)
    return (np.clip(np.round(x * q), -q, q - 1) / q).astype(np.float32)


def to_raw(x):  # [C, T] -> interleaved f32le bytes
    return np.ascontiguousarray(x.T).astype("<f4").tobytes()


def from_raw(b, ch, length):
    y = np.frombuffer(b, "<f4").reshape(-1, ch).T
    out = np.zeros((ch, length), np.float32)  # codecs add or drop a few hundred samples
    n = min(length, y.shape[1])
    out[:, :n] = y[:, :n]
    return out


def variant(x, sr, cls, bits, rng):
    ch, n = x.shape
    pcm = ["-f", "f32le", "-ar", str(sr), "-ac", str(ch)]
    if cls == "lossless":
        return x
    if cls == "upsampled":
        low = int(rng.choice([22050, 32000] if sr == 44100 else [24000, 32000]))
        y = ff([*pcm, "-i", "pipe:0", "-af", f"aresample={low}:{RESAMPLE},aresample={sr}:{RESAMPLE}", *pcm, "pipe:1"], to_raw(x))
    else:
        args, fmt = CODECS[cls]
        enc = ff([*pcm, "-i", "pipe:0", *args, "-f", fmt, "pipe:1"], to_raw(x))
        y = ff(["-f", "aac" if fmt == "adts" else fmt, "-i", "pipe:0", "-af", f"aresample={sr}:{RESAMPLE}", *pcm, "pipe:1"], enc)
    return quantise(from_raw(y, ch, n), bits)


def synth(name, sr, rolloff, seconds=60):
    """Seeded music-like signal: harmonic notes up to Nyquist, drum transients, noise bursts."""
    rng = np.random.default_rng(seed_of(name))
    n = sr * seconds
    t = np.arange(n) / sr
    out = np.zeros((2, n))
    for _ in range(rng.integers(40, 90)):  # notes and chords
        f0 = 55 * 2 ** rng.uniform(0, 5)
        s, d = rng.integers(0, n - sr // 4), int(sr * rng.uniform(0.15, 2.0))
        tt = t[: min(d, n - s)]
        harm = int(min(80, (sr / 2 - 200) // f0))
        tilt = rng.uniform(0.5, 1.5)  # 1/k^tilt: saw-like to softer
        sig = sum(np.sin(2 * np.pi * f0 * k * tt + rng.uniform(0, 6.3)) / k ** tilt for k in range(1, harm + 1))
        env = np.exp(-tt * rng.uniform(0.5, 6)) * np.minimum(1, tt * 200)
        pan = rng.uniform(0.2, 0.8)
        out[:, s:s + len(tt)] += np.array([[pan], [1 - pan]]) * sig * env * rng.uniform(0.05, 0.3)
    for _ in range(rng.integers(60, 200)):  # drums and noise bursts (white or pink)
        s, d = rng.integers(0, n - sr // 2), int(sr * rng.uniform(0.02, 0.5))
        z = rng.standard_normal((2, d))
        if rng.random() < 0.5:
            spec = np.fft.rfft(z, axis=1)
            spec[:, 1:] /= np.sqrt(np.arange(1, spec.shape[1]))
            z = np.fft.irfft(spec, d, axis=1) * 8
        out[:, s:s + d] += z * np.exp(-np.arange(d) / sr * rng.uniform(5, 60)) * rng.uniform(0.02, 0.3)
    if rolloff:  # gentle natural rolloff, 6-18 dB/oct above 2-8 kHz: still lossless
        spec = np.fft.rfft(out, axis=1)
        f = np.fft.rfftfreq(n, 1 / sr)
        spec *= 1 / np.sqrt(1 + (f / rng.uniform(2000, 8000)) ** (2 * rng.integers(1, 4)))
        out = np.fft.irfft(spec, n, axis=1)
    out *= 0.9 / (np.abs(out).max() + 1e-9)
    return out.astype(np.float32), int(rng.choice([16, 24]))


def process(job, out_dir):
    dest = out_dir / f"{seed_of(job['id']):08x}.npz"
    if dest.exists():
        return job["id"], "done"
    rng = np.random.default_rng(seed_of(job["id"]))
    try:
        if job["tag"].startswith("synthetic"):
            sr = job["rate"]
            x, bits = synth(job["id"], sr, job["tag"] == "synthetic-rolloff")
        else:
            src_sr, ch, bits, dur = probe(RAW / job["path"])
            if src_sr < 44100:
                return job["id"], f"drop: {src_sr} Hz"
            # native 48k/96k stay at 48k; ~30% of 44.1k-family tracks are resampled up to 48k
            sr = 48000 if src_sr % 48000 == 0 or seed_of(job["id"] + "rate") % 10 < 3 else 44100
            start = 15 if dur > 180 else 0
            raw = ff(["-ss", str(start), "-t", str(EXCERPT_S), "-i", str(RAW / job["path"]),
                      "-af", f"aresample={sr}:{RESAMPLE}", "-f", "f32le", "-ac", str(min(ch, 2)), "pipe:1"])
            x = np.frombuffer(raw, "<f4").reshape(-1, min(ch, 2)).T.copy()
        ids = F.pick_chunks(x.shape[1], MAX_CHUNKS)
        # provenance: a "lossless" upload that is really a lossy file would poison the label
        if not job["tag"].startswith("synthetic"):
            _, m = F.patches(list(x), ids[:: max(1, len(ids) // 12)])
            cut = F.find_cutoff(F.bands(m.mean(0), sr))
            if F.baseline_lossy(cut, sr):
                return job["id"], f"drop: cutoff {cut} Hz"
        x = quantise(x * 10 ** (rng.uniform(-6, 0) / 20), bits)
        loud = set(F.loud_chunks(list(x), len(ids) + 10**6))
        ids = [c for c in ids if c in loud]
        if len(ids) < 3:
            return job["id"], "drop: silent"
        X = np.empty((len(CLASSES), len(ids), F.ROWS, F.FRAMES), np.uint8)
        cutoffs = np.zeros((len(CLASSES), len(ids)), np.int32)  # 0 = no cutoff found
        for k, cls in enumerate(CLASSES):
            y = variant(x, sr, cls, bits, rng)
            X[k], means = F.patches(list(y), ids)
            cutoffs[k] = [F.find_cutoff(F.bands(mp, sr)) or 0 for mp in means]
        tmp = dest.with_name(dest.stem + ".part.npz")
        np.savez(tmp, x=X, cutoff=cutoffs, sr=sr, bits=bits)
        tmp.rename(dest)
        return job["id"], "ok"
    except Exception as e:
        return job["id"], f"drop: error {str(e)[:200]}"


def native_cutoff(job):
    """Provenance check at the file's own rate on up to 16 loud chunks of the excerpt. The check inside
    process() ran after resampling and on fewer chunks, and missed quiet tracks with a wall (e.g. 18.65 kHz)."""
    try:
        sr, ch, _, dur = probe(RAW / job["path"])
        raw = ff(["-ss", str(15 if dur > 180 else 0), "-t", str(EXCERPT_S), "-i", str(RAW / job["path"]),
                  "-f", "f32le", "-ac", str(min(ch, 2)), "pipe:1"])
        x = list(np.frombuffer(raw, "<f4").reshape(-1, min(ch, 2)).T)
        ids = F.loud_chunks(x, 16)
        if not ids:
            return job["id"], sr, None
        _, m = F.patches(x, ids)
        return job["id"], sr, F.find_cutoff(F.bands(m.mean(0), sr))
    except Exception as e:
        return job["id"], 0, f"error {str(e)[:100]}"


def split_of(items_by_tag, seed=0):
    """Items (album/upload) never cross splits; 80/10/10 within each tag so every split sees every tag."""
    out = {}
    for tag, items in sorted(items_by_tag.items()):
        items = sorted(items)
        np.random.default_rng(seed + seed_of(tag)).shuffle(items)
        n = len(items)
        n_test = (max(2, round(n * 0.1)) if n >= 8 else 1) if n >= 3 else 0
        n_val = max(1, round(n * 0.1)) if n >= 3 else 0
        for i, it in enumerate(items):
            out[it] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--synthetic", type=int, default=150)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = HERE / ("data-smoke" if a.smoke else "data")
    (out / "tracks").mkdir(parents=True, exist_ok=True)

    jobs = [json.loads(line) for line in open(RAW / "manifest.jsonl")] if (RAW / "manifest.jsonl").exists() else []
    n_syn = 2 if a.smoke else a.synthetic
    for i in range(n_syn):
        tag = "synthetic-rolloff" if i % 3 == 0 else "synthetic"
        jobs.append({"id": f"synth/{i:04d}", "item": f"synth-{i:04d}", "tag": tag, "rate": 48000 if i % 10 < 3 else 44100,
                     "trusted": True, "licence": "Apache-2.0 (generated)"})
    if a.smoke:
        jobs = [j for j in jobs if not j["tag"].startswith("synthetic")][:2] + jobs[-2:]

    status = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (jid, st) in enumerate(ex.map(process, jobs, [out / "tracks"] * len(jobs))):
            status[jid] = st
            if st != "done":
                print(f"[{i + 1}/{len(jobs)}] {st:<10} {jid}", flush=True)
    drops = Counter(s.split(":")[1].split()[0] if s.startswith("drop") else s for s in status.values())
    print("status:", dict(drops))
    with open(out / "dropped.jsonl", "w") as f:
        for jid, st in status.items():
            if st.startswith("drop"):
                f.write(json.dumps({"id": jid, "reason": st[6:]}) + "\n")

    cache = out / "native_cutoffs.jsonl"
    done = {r["id"]: r for r in map(json.loads, open(cache))} if cache.exists() else {}
    todo = [j for j in jobs if not j["tag"].startswith("synthetic") and j["id"] not in done]
    with ProcessPoolExecutor(a.workers) as ex, open(cache, "a") as f:
        for jid, sr, cut in ex.map(native_cutoff, todo):
            done[jid] = {"id": jid, "sr": sr, "cutoff": cut}
            f.write(json.dumps(done[jid]) + "\n")
    bad = {r["id"]: r for r in done.values()
           if isinstance(r["cutoff"], str) or (r["cutoff"] is not None and F.baseline_lossy(r["cutoff"], r["sr"]))}
    with open(out / "dropped.jsonl", "a") as f:
        for r in bad.values():
            print(f"drop: native cutoff {r['cutoff']} Hz at {r['sr']} {r['id']}")
            f.write(json.dumps({"id": r["id"], "reason": f"native-rate cutoff {r['cutoff']} Hz at {r['sr']} Hz"}) + "\n")
    kept = [j for j in jobs if j["id"] not in bad and (out / "tracks" / f"{seed_of(j['id']):08x}.npz").exists()]
    # Group by upload so one album never spans splits, except the few huge uploads (Musopen
    # collections): those split by track, or all their tracks would land in one split.
    per_item = Counter(j["item"] for j in kept)
    for j in kept:
        j["group"] = j["item"] if per_item[j["item"]] <= 3 else j["id"]
    items_by_tag = defaultdict(set)
    for j in kept:
        items_by_tag[j["tag"]].add(j["group"])
    split = split_of(items_by_tag)

    for name in ("train", "val", "test"):
        js = [j for j in kept if split[j["group"]] == name]
        arrs = [np.load(out / "tracks" / f"{seed_of(j['id']):08x}.npz") for j in js]
        total = sum(z["x"].shape[0] * z["x"].shape[1] for z in arrs)
        X = np.lib.format.open_memmap(out / f"{name}_x.npy", "w+", np.uint8, (total, F.ROWS, F.FRAMES))
        meta = {"y": [], "track": [], "cutoff": [], "sr": []}
        o = 0
        for ti, (j, z) in enumerate(zip(js, arrs)):
            k, c = z["x"].shape[:2]
            X[o:o + k * c] = z["x"].reshape(-1, F.ROWS, F.FRAMES)
            o += k * c
            meta["y"] += np.repeat(np.arange(k), c).tolist()
            meta["track"] += [ti] * (k * c)
            meta["cutoff"] += z["cutoff"].reshape(-1).tolist()
            meta["sr"] += [int(z["sr"])] * (k * c)
        X.flush()
        tracks = [{"id": j["id"], "item": j["item"], "group": j["group"], "tag": j["tag"], "trusted": j.get("trusted", False),
                   "acoustic": j["tag"] in ACOUSTIC, "sr": int(z["sr"]), "bits": int(z["bits"])} for j, z in zip(js, arrs)]
        json.dump({"classes": CLASSES, "tracks": tracks, **meta}, open(out / f"{name}_meta.json", "w"))
        cnt = Counter(meta["y"])
        print(name, "tracks", len(js), "patches", total, "per class", [cnt[i] for i in range(len(CLASSES))],
              "48k tracks", sum(t["sr"] == 48000 for t in tracks), "tags", dict(Counter(t["tag"] for t in tracks)))

    # checks: no leak, balanced classes, enough hard negatives in test
    seen = {}
    for name in ("train", "val", "test"):
        for t in json.load(open(out / f"{name}_meta.json"))["tracks"]:
            assert seen.setdefault(t["id"], name) == name, f"{t['id']} in two splits"
            assert seen.setdefault("group:" + t["group"], name) == name, f"group {t['group']} in two splits"
    for name in ("train", "val", "test"):
        m = json.load(open(out / f"{name}_meta.json"))
        cnt = Counter(m["y"])
        assert len(set(cnt.values())) <= 1, f"{name} classes unbalanced {cnt}"
        if not a.smoke and name == "test":
            ts = m["tracks"]
            assert sum(t["tag"] in ("ambient", "field") for t in ts) >= 5, "too few ambient test tracks"
            assert sum(t["acoustic"] and not t["tag"].startswith("synthetic") for t in ts) >= 10, "too few acoustic test tracks"
            assert sum(t["sr"] == 48000 for t in ts) >= 10, "too few 48 kHz test tracks"
    print("checks ok")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    main()
