"""Write the fixture audiocheck's tests/unit/transcode.test.ts checks against.

python scripts/js_fixture.py artifacts/parity_fixture.npz /path/to/audiocheck/tests/unit/transcode-fixture.json
The JS test rebuilds the same two signals, so only their patches and the model's logits are stored.
"""
import base64, json, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import features as F  # noqa: E402


def signal(sr, length, lead):
    """Two channels: `lead` samples of silence, then tones, a chirp and 15/19 kHz parts (same formula in the JS test)."""
    t = np.arange(length) / sr
    a = 0.3 * np.sin(2 * np.pi * 440 * t) + 0.05 * np.sin(2 * np.pi * 15000 * t) + 0.02 * np.sin(2 * np.pi * (200 * t + 2000 * t * t))
    b = 0.2 * np.sin(2 * np.pi * 1000 * t) + 0.01 * np.sin(2 * np.pi * 19000 * t)
    a[:lead] = b[:lead] = 0
    return [a.astype(np.float32), b.astype(np.float32)]


def main():
    model_fixture, dest = sys.argv[1], sys.argv[2]
    lead = 2 * F.STRIDE + 1000  # chunks 0 and 1 silent, chunk 2 partly
    length = lead + F.CHUNK + 4 * F.STRIDE
    out = {"length": length, "lead": lead, "max": 3, "signals": {}}
    for sr in F.RATES:
        sig = signal(sr, length, lead)
        ids = F.loud_chunks(sig, 3)
        p, _ = F.patches(sig, ids)
        out["signals"][str(sr)] = {"chunks": ids, "patches": base64.b64encode(p.tobytes()).decode()}
    z = np.load(model_fixture)
    out["model"] = {"patches": base64.b64encode(z["x"].tobytes()).decode(), "count": int(len(z["x"])),
                    "binary": z["binary"].round(6).tolist(), "codec": z["codec"].round(6).tolist()}
    Path(dest).write_text(json.dumps(out) + "\n")
    print("wrote", dest, {k: v["chunks"] for k, v in out["signals"].items()})


if __name__ == "__main__":
    main()
