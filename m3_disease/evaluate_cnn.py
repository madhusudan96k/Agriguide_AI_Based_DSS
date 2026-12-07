"""Evaluate the CNN on a held-out folder (class sub-folders) and save per-image probabilities.

Run once on the PlantVillage test split and once on PlantDoc / your field photos to measure
the lab -> field accuracy drop. Classes the model does not know are skipped.
"""
import argparse, json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torchvision import transforms

from model_utils import IMG_SIZE, MEAN, STD, load_checkpoint

IMG_EXT = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True, help="folder with class sub-folders")
    ap.add_argument("--out", required=True, help="output folder")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, classes = load_checkpoint(args.ckpt, device)
    idx = {c: i for i, c in enumerate(classes)}
    tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(IMG_SIZE),
                             transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    paths, truth = [], []
    for d in sorted(Path(args.data).iterdir()):
        if d.is_dir() and d.name in idx:
            for f in d.iterdir():
                if f.suffix.lower() in IMG_EXT:
                    paths.append(f); truth.append(idx[d.name])
    print(f"{len(paths)} images in {len(set(truth))} known classes")

    probs = []
    with torch.no_grad():
        for i in range(0, len(paths), 64):
            x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i + 64]]).to(device)
            probs.append(torch.softmax(model(x), 1).cpu().numpy())
    probs = np.concatenate(probs)
    pred = probs.argmax(1)

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    print("accuracy:", round(accuracy_score(truth, pred), 4), " macro-F1:", round(f1_score(truth, pred, average="macro"), 4))
    present = sorted(set(truth) | set(pred))
    print(classification_report(truth, pred, labels=present, target_names=[classes[i] for i in present], zero_division=0))

    df = pd.DataFrame(probs, columns=[f"p_{c}" for c in classes])
    df.insert(0, "path", [str(p) for p in paths])
    df.insert(1, "true", [classes[i] for i in truth])
    df.insert(2, "pred", [classes[i] for i in pred])
    df.to_csv(out / "probs.csv", index=False)

    cm = confusion_matrix(truth, pred, labels=present)
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(present))); ax.set_yticks(range(len(present)))
    ax.set_xticklabels([classes[i] for i in present], rotation=90, fontsize=6)
    ax.set_yticklabels([classes[i] for i in present], fontsize=6)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=150)
    print("Saved", out / "probs.csv", "and confusion_matrix.png")


if __name__ == "__main__":
    main()
