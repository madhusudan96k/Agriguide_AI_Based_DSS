"""End-to-end Module 3 inference: image + weather -> disease, confidence, severity, risk, alert, guidelines."""
import argparse, json

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from fusion import fuse
from model_utils import IMG_SIZE, MEAN, STD, load_checkpoint


def lesion_severity(img: Image.Image):
    """PLACEHOLDER severity: share of brown/yellow pixels among leaf-coloured pixels (HSV heuristic).
    Calibrate against expert-scored images before reporting it as a result."""
    hsv = np.asarray(img.convert("RGB").resize((256, 256)).convert("HSV")).astype(float)
    h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    leaf = s > 0.25
    green = leaf & (h > 70) & (h < 170)
    lesion = leaf & (((h >= 10) & (h <= 70)) | (v < 0.25))
    total = green.sum() + lesion.sum()
    frac = float(lesion.sum() / total) if total else 0.0
    label = "None/Low" if frac < 0.05 else "Mild" if frac < 0.15 else "Moderate" if frac < 0.35 else "Severe"
    return round(frac, 3), label


def predict(image_path, ckpt, weather, topk=3, with_guidelines=False):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load_checkpoint(ckpt, device)
    tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(IMG_SIZE),
                             transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    img = Image.open(image_path).convert("RGB")
    with torch.no_grad():
        probs = torch.softmax(model(tf(img).unsqueeze(0).to(device)), 1)[0].cpu().tolist()
    result = fuse(probs, classes, weather)
    order = sorted(range(len(probs)), key=lambda i: -probs[i])[:topk]
    result["top_k"] = [(classes[i], round(probs[i], 4)) for i in order]
    result["lesion_fraction"], result["severity"] = lesion_severity(img)
    if with_guidelines and result["disease"]:
        from guidelines_rag import retrieve
        result["guidelines"] = retrieve(f"{result['crop']} {result['disease']} management", k=3)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--temp", type=float, required=True, help="7-day mean temperature (C)")
    ap.add_argument("--rh", type=float, required=True, help="7-day mean relative humidity (%)")
    ap.add_argument("--rain", type=float, required=True, help="7-day total rain (mm)")
    ap.add_argument("--guidelines", action="store_true")
    a = ap.parse_args()
    print(json.dumps(predict(a.image, a.ckpt, dict(temp_mean=a.temp, rh_mean=a.rh, rain_7d=a.rain),
                             with_guidelines=a.guidelines), indent=2))
