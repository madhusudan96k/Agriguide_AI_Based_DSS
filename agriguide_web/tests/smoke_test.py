"""Wiring test with a DUMMY model (not the real one). Run: python tests/smoke_test.py"""
import io, json, os, sys, tempfile
from pathlib import Path
import numpy as np, onnx
from onnx import TensorProto as T, helper as H, numpy_helper as N

root = Path(__file__).resolve().parents[1]
classes = json.load(open(root / "backend/models/classes.json"))
d = tempfile.mkdtemp()
w = N.from_array(np.random.randn(3, len(classes)).astype(np.float32), "w")
g = H.make_graph([H.make_node("ReduceMean", ["input"], ["m"], axes=[2, 3], keepdims=0),
                  H.make_node("MatMul", ["m", "w"], ["logits"])], "g",
                 [H.make_tensor_value_info("input", T.FLOAT, ["b", 3, 224, 224])],
                 [H.make_tensor_value_info("logits", T.FLOAT, ["b", len(classes)])], [w])
onnx.save(H.make_model(g, opset_imports=[H.make_opsetid("", 13)], ir_version=8), f"{d}/effnet_b0.onnx")
json.dump(classes, open(f"{d}/classes.json", "w"))
os.environ["MODEL_DIR"] = d
sys.path.insert(0, str(root / "backend"))
from fastapi.testclient import TestClient
from PIL import Image
import main
from m3.weather import parse_hourly

c = TestClient(main.app)
buf = io.BytesIO(); Image.fromarray(np.random.randint(0, 255, (300, 400, 3), dtype=np.uint8)).save(buf, "JPEG")
files = lambda: {"image": ("leaf.jpg", buf.getvalue(), "image/jpeg")}
r = c.post("/api/m3/predict", files=files(), data=dict(crop="Tomato", temp=18, rh=92, rain=35)); j = r.json()
assert r.status_code == 200 and j["crop"] == "Tomato" and len(j["top_k"]) == 3 and j["weather"]["rain_7d"] == 35, j
r = c.post("/api/m3/predict", files=files(), data={}); assert r.status_code == 200 and r.json()["risk_level"] is None
assert c.post("/api/m3/predict", files=files(), data=dict(crop="Banana")).status_code == 400
assert c.post("/api/m3/predict", files={"image": ("x.txt", b"hello", "text/plain")}).status_code == 400
assert c.get("/api/health").json()["status"] == "ok"
hrs = 8 * 24
p = parse_hourly({"hourly": {"temperature_2m": [20.0] * hrs, "relative_humidity_2m": [80] * hrs, "precipitation": [0.1] * hrs}})
assert p == dict(temp_mean=20.0, rh_mean=80.0, rain_7d=16.8), p
print("smoke test passed")
