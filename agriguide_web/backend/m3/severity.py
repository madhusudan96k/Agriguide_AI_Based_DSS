import numpy as np


def lesion_severity(img):
    """EXPERIMENTAL: share of brown/yellow pixels among leaf-coloured pixels. Not calibrated."""
    hsv = np.asarray(img.convert("RGB").resize((256, 256)).convert("HSV")).astype(float)
    h, s, v = hsv[..., 0] * 360 / 255, hsv[..., 1] / 255, hsv[..., 2] / 255
    leaf = s > 0.25
    green = leaf & (h > 70) & (h < 170)
    lesion = leaf & (((h >= 10) & (h <= 70)) | (v < 0.25))
    tot = green.sum() + lesion.sum()
    f = float(lesion.sum() / tot) if tot else 0.0
    return dict(fraction=round(f, 3), label="Low" if f < 0.05 else "Mild" if f < 0.15 else "Moderate" if f < 0.35 else "Severe")
