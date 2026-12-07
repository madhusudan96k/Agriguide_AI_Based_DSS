"""Run on Kaggle inside /kaggle/working/m3_disease (needs: pip install onnx onnxruntime).
    python export_onnx.py outputs/effnet_b0/best.pt outputs/effnet_b0.onnx"""
import json, os, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, os.getcwd())
from model_utils import load_checkpoint

ckpt, out = sys.argv[1], sys.argv[2]
model, classes = load_checkpoint(ckpt, "cpu")
x = torch.randn(1, 3, 224, 224)
kw = dict(input_names=["input"], output_names=["logits"], opset_version=17,
          dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}})
try:
    torch.onnx.export(model, x, out, dynamo=False, **kw)
except TypeError:
    torch.onnx.export(model, x, out, **kw)
json.dump(classes, open(Path(out).with_name("classes.json"), "w"), indent=2)
import onnxruntime as ort
a = ort.InferenceSession(out).run(None, {"input": x.numpy()})[0]
print("max difference vs PyTorch:", float(np.abs(a - model(x).detach().numpy()).max()), "(should be ~0)")
