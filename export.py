"""Export the detector to ONNX (opset 17, dynamic batch) + safetensors, and check ORT matches PyTorch.

python export.py --ckpt runs/main/best.pt --data data --out artifacts
"""
import argparse, json, statistics, time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from safetensors.torch import save_file

from train import Detector, Patches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="runs/main/best.pt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="artifacts")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = Detector().eval().cpu()
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["model"])
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, out / "model.safetensors")

    path = out / "transcode_detector.onnx"
    torch.onnx.export(model, (torch.rand(2, 1, 512, 32),), str(path), opset_version=17, dynamo=False,
                      input_names=["patches"], output_names=["binary_logits", "codec_logits"],
                      dynamic_axes={"patches": {0: "batch"}, "binary_logits": {0: "batch"}, "codec_logits": {0: "batch"}})
    onnx.checker.check_model(onnx.load(str(path)))

    # parity on 64 real test patches, at batch 1 and batch 64
    data = Patches(Path(a.data) / "test_x.npy")
    idx = np.random.default_rng(0).choice(len(data), size=min(64, len(data)), replace=False)
    x = data.get(np.sort(idx)).astype(np.float32) / 255
    with torch.no_grad():
        tb, tc = (t.numpy() for t in model(torch.from_numpy(x)))
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    ob, oc = sess.run(None, {"patches": x})
    np.testing.assert_allclose(ob, tb, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(oc, tc, rtol=1e-3, atol=1e-4)
    o1 = sess.run(None, {"patches": x[:1]})
    np.testing.assert_allclose(o1[1], tc[:1], rtol=1e-3, atol=1e-4)
    diff = float(max(np.abs(ob - tb).max(), np.abs(oc - tc).max()))

    ts = []
    for _ in range(50):
        t = time.perf_counter()
        sess.run(None, {"patches": x[:8]})
        ts.append((time.perf_counter() - t) * 1000)
    info = {"onnx_bytes": path.stat().st_size, "opset": 17, "parity_max_abs_diff": diff, "parity": "rtol=1e-3 atol=1e-4 passed",
            "ort_cpu_ms_batch8_p50": round(statistics.median(ts), 2)}
    json.dump(info, open(out / "export.json", "w"), indent=1)
    # fixture for scripts/check_fixture.py, CI and the audiocheck JS test: 2 patches + expected logits
    (Path(__file__).parent / "tests").mkdir(exist_ok=True)
    np.savez_compressed(Path(__file__).parent / "tests" / "parity_fixture.npz", x=(x[:2] * 255).round().astype(np.uint8), binary=tb[:2], codec=tc[:2])
    print(json.dumps(info))


if __name__ == "__main__":
    main()
