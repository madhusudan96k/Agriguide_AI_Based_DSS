import json
import numpy as np
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class DiseaseModel:
    """ONNX version of the trained EfficientNet-B0 (light on RAM, no PyTorch needed)."""

    def __init__(self, onnx_path, classes_path):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.inp = self.sess.get_inputs()[0].name
        with open(classes_path, encoding="utf-8") as fh:
            self.classes = json.load(fh)
        if not isinstance(self.classes, list) or not self.classes or not all(isinstance(c, str) for c in self.classes):
            raise ValueError("Disease model classes.json must contain a non-empty list of class names.")

    @staticmethod
    def preprocess(img):
        w, h = img.size                       # Resize(256) on the short side, CenterCrop(224)
        s = 256 / min(w, h)
        img = img.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BILINEAR)
        w, h = img.size
        l, t = (w - 224) // 2, (h - 224) // 2
        a = np.asarray(img.crop((l, t, l + 224, t + 224)), dtype=np.float32) / 255.0
        return ((a - MEAN) / STD).transpose(2, 0, 1)[None]

    def probs(self, img, crop=None):
        logits = self.sess.run(None, {self.inp: self.preprocess(img.convert("RGB"))})[0][0]
        if len(logits) != len(self.classes):
            raise ValueError("Model output does not match the class list. Re-export the model and classes.json together.")
        if crop:                               # farmer knows the crop: ignore other crops' classes
            mask = np.array([c.split("___")[0] == crop for c in self.classes])
            if not mask.any():
                raise ValueError(f"Unknown crop: {crop}")
            logits = np.where(mask, logits, -1e9)
        e = np.exp(logits - logits.max())
        return (e / e.sum()).tolist()
