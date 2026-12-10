"""Check an ONNX file against the PyTorch logits saved by export.py (tests/parity_fixture.npz).

python scripts/check_fixture.py artifacts/transcode_detector.onnx
"""
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

z = np.load(Path(__file__).resolve().parent.parent / "tests" / "parity_fixture.npz")
sess = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])
b, c = sess.run(None, {"patches": z["x"].astype(np.float32) / 255})
np.testing.assert_allclose(b, z["binary"], rtol=1e-3, atol=1e-4)
np.testing.assert_allclose(c, z["codec"], rtol=1e-3, atol=1e-4)
print("parity ok:", len(z["x"]), "patches")
