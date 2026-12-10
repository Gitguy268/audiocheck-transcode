"""Download permissively licensed lossless music into raw/ and write raw/manifest.jsonl.

Sources: archive.org FLAC items under CC0, CC BY or CC BY-SA (public-domain mark only for Musopen,
because commercial albums get uploaded with that mark), and GuitarSet (CC BY 4.0, Zenodo).
python fetch_sources.py [--items 12] [--tracks 3]
"""
import argparse, json, random, re, urllib.parse, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RAW = Path(__file__).parent / "raw"
UA = {"User-Agent": "audiocheck-transcode-dataset/0.1"}
TAGS = {  # tag -> archive.org query; acoustic/ambient tags feed the false-positive metric
    "classical": "musopen",
    "electronic": "subject:electronic",
    "rock": "subject:rock",
    "pop": "subject:pop",
    "jazz": "subject:jazz",
    "hiphop": 'subject:"hip hop"',
    "folk": "subject:folk OR subject:acoustic",
    "ambient": "subject:ambient",
    "field": 'subject:"field recording"',
}
# Radio shows, compilations and vinyl rips are often re-uploads of other people's work.
SKIP = re.compile(r"radio|show|best.?of|vinyl|78rpm|podcast|hpr\d|episode|bollywood|aceofbase|compil|cd.?rip"
                  # commercial releases found uploaded under a CC licence by someone else (checked by hand)
                  r"|zappa|garth.?brooks|nujabes|casiopea|mraz|machina|ayesha|crowley"
                  # by file names: an upload of commercial rock, a covers album, a mashup archive
                  r"|rockmusic_201906|urbanguerrillas|radocksoundcloud|mashup", re.I)
TRUSTED = {"classical", "guitarset"}  # studio sources recorded and released as lossless


def get(url):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return r.read()


def licence_ok(url, ident):
    if any(s in url for s in ("publicdomain/zero", "licenses/by/", "licenses/by-sa/")):
        return True
    return "publicdomain" in url and ident.lower().startswith("musopen")


def search(q, rows=300):
    qs = urllib.parse.urlencode([("q", f"({q}) AND format:FLAC AND mediatype:audio AND licenseurl:[* TO *]"),
                                 ("fl[]", "identifier"), ("fl[]", "licenseurl"), ("fl[]", "item_size"),
                                 ("sort[]", "downloads desc"), ("rows", rows), ("output", "json")])
    return json.loads(get("https://archive.org/advancedsearch.php?" + qs))["response"]["docs"]


def download(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)


def archive_jobs(items_per_tag, tracks_per_item, rng, tags=TAGS, max_bytes=150e6):
    jobs, seen = [], set()
    for tag, q in tags.items():
        n = 0
        for d in search(q):
            ident, lic = d["identifier"], d.get("licenseurl", "")
            if ident in seen or not licence_ok(lic, ident) or SKIP.search(ident):
                continue
            meta = json.loads(get(f"https://archive.org/metadata/{urllib.parse.quote(ident)}"))
            md = meta.get("metadata", {})
            if SKIP.search(f"{md.get('title', '')} {md.get('creator', '')}"):
                continue
            flacs = [f for f in meta.get("files", []) if f.get("format", "").lower().startswith("flac")
                     and 3e6 < int(f.get("size", 0)) < max_bytes]
            if not flacs:
                continue
            seen.add(ident)
            for f in rng.sample(flacs, min(tracks_per_item, len(flacs))):
                jobs.append({"id": f"{ident}/{f['name']}", "item": ident, "tag": tag, "licence": lic,
                             "title": md.get("title"), "creator": md.get("creator"),
                             "url": f"https://archive.org/download/{urllib.parse.quote(ident)}/{urllib.parse.quote(f['name'])}",
                             "path": str(Path("archive") / ident / Path(f["name"]).name), "trusted": tag in TRUSTED})
            n += 1
            if n >= items_per_tag:
                break
        print(tag, n, "items", flush=True)
    return jobs


def guitarset(max_tracks, rng):
    """GuitarSet mono-mic recordings, 44.1 kHz, CC BY 4.0 (Xi et al., ISMIR 2018)."""
    z = RAW / "guitarset" / "audio_mono-mic.zip"
    z.parent.mkdir(parents=True, exist_ok=True)
    download("https://zenodo.org/records/3371780/files/audio_mono-mic.zip?download=1", z)
    with zipfile.ZipFile(z) as zf:
        names = sorted(n for n in zf.namelist() if n.endswith(".wav"))
        # one player per take name prefix (00_..05_) so items group by player
        jobs = []
        for n in rng.sample(names, min(max_tracks, len(names))):
            out = z.parent / Path(n).name
            if not out.exists():
                out.write_bytes(zf.read(n))
            jobs.append({"id": f"guitarset/{Path(n).name}", "item": "guitarset-player" + Path(n).name[:2], "tag": "guitarset",
                         "licence": "https://creativecommons.org/licenses/by/4.0/", "title": "GuitarSet",
                         "creator": "Xi, Bittner, Pauwels, Ye, Bello (ISMIR 2018)", "url": "https://zenodo.org/records/3371780",
                         "path": str(Path("guitarset") / Path(n).name), "trusted": True})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=int, default=12, help="archive.org items per tag")
    ap.add_argument("--tracks", type=int, default=3, help="tracks per item")
    ap.add_argument("--guitarset", type=int, default=60)
    ap.add_argument("--refilter", action="store_true", help="only re-apply SKIP to the existing manifest")
    ap.add_argument("--only", help="one tag, appended to the existing manifest (e.g. --only classical --tracks 12)")
    a = ap.parse_args()
    rng = random.Random(0)
    if a.refilter:
        jobs = []
    elif a.only:
        jobs = archive_jobs(a.items, a.tracks, rng, {a.only: TAGS[a.only]}, max_bytes=300e6)
    else:
        jobs = archive_jobs(a.items, a.tracks, rng)
    for j in jobs:
        (RAW / j["path"]).parent.mkdir(parents=True, exist_ok=True)

    def run(j):
        try:
            download(j["url"], RAW / j["path"])
            return j
        except Exception as e:  # a dead link costs one track, not the run
            print("skip", j["id"], e, flush=True)

    with ThreadPoolExecutor(6) as ex:
        done = [j for j in ex.map(run, jobs) if j]
    if a.only or a.refilter:
        old = [json.loads(line) for line in open(RAW / "manifest.jsonl")]
        ids = {j["id"] for j in old}
        done = old + [j for j in done if j["id"] not in ids]
    else:
        done += guitarset(a.guitarset, rng)
    done = [j for j in done if j["tag"] == "guitarset" or not SKIP.search(f"{j['item']} {j.get('title') or ''} {j.get('creator') or ''}")]
    with open(RAW / "manifest.jsonl", "w") as f:
        for j in done:
            f.write(json.dumps(j) + "\n")
    print(len(done), "tracks in manifest")


if __name__ == "__main__":
    main()
