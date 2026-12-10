"""Write ATTRIBUTION.md: every real recording in the built dataset, with creator, source and licence.

python scripts/attribution.py data
"""
import json, sys
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent.parent
data = Path(sys.argv[1] if len(sys.argv) > 1 else root / "data")
man = {j["id"]: j for j in map(json.loads, open(root / "raw" / "manifest.jsonl"))}
used = defaultdict(list)
for split in ("train", "val", "test"):
    for t in json.load(open(data / f"{split}_meta.json"))["tracks"]:
        if t["id"] in man:
            used[man[t["id"]]["item"]].append(man[t["id"]])

lines = ["# Attribution", "",
         "The model was trained on spectrograms of the recordings below (plus generated signals).",
         "No audio is redistributed here or in the model. Each item keeps its own licence.", ""]
for item, tracks in sorted(used.items(), key=lambda kv: kv[0].lower()):
    j = tracks[0]
    lic = j["licence"]
    if j["tag"] == "guitarset":
        lines.append(f"- GuitarSet, Xi, Bittner, Pauwels, Ye, Bello (ISMIR 2018), {j['url']}, [CC BY 4.0]({lic}): {len(tracks)} recordings")
        continue
    creator = j.get("creator") or "unknown creator"
    creator = ", ".join(creator) if isinstance(creator, list) else creator
    lines.append(f"- {j.get('title') or item}, {creator}, https://archive.org/details/{item}, [{lic.split('.org/')[-1].rstrip('/')}]({lic}): {len(tracks)} track(s)")
(root / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n")
print(len(used), "items,", sum(map(len, used.values())), "tracks")
