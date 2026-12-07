"""Transfer-learning CNN for leaf disease classification (PyTorch), with resume support.

Every epoch writes <out>/last.pt (model + optimizer + scheduler + progress) and, when the
validation macro-F1 improves, <out>/best.pt. If a session dies, run again with
    --resume <out>/last.pt
and training continues from the next epoch.
"""
import argparse, json, shutil, time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import config
from model_utils import IMG_SIZE, MEAN, STD, build_model, set_backbone_trainable


def make_loaders(data_dir, bs, workers):
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.RandomRotation(25),
        transforms.ColorJitter(0.4, 0.4, 0.4, 0.05),   # helps the lab -> field gap
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
        transforms.RandomErasing(p=0.25),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize(256), transforms.CenterCrop(IMG_SIZE),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    tr = datasets.ImageFolder(Path(data_dir) / "train", train_tf)
    va = datasets.ImageFolder(Path(data_dir) / "val", eval_tf)
    return (tr, va,
            DataLoader(tr, bs, shuffle=True, num_workers=workers, pin_memory=True),
            DataLoader(va, bs, shuffle=False, num_workers=workers, pin_memory=True))


@torch.no_grad()
def run_eval(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps += model(x.to(device)).argmax(1).cpu().tolist()
        ys += y.tolist()
    return accuracy_score(ys, ps), f1_score(ys, ps, average="macro")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.PROCESSED_DIR))
    ap.add_argument("--arch", default="resnet50", choices=["resnet50", "efficientnet_b0"])
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=2, help="epochs with frozen backbone")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default=str(config.OUTPUT_DIR / "cnn"))
    ap.add_argument("--resume", default="", help="path to a last.pt to continue from")
    args = ap.parse_args()

    torch.manual_seed(config.SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    tr_ds, va_ds, tr_dl, va_dl = make_loaders(args.data, args.bs, args.workers)
    classes = tr_ds.classes
    model = build_model(args.arch, len(classes)).to(device)

    counts = Counter(tr_ds.targets)
    weights = torch.tensor([len(tr_ds) / (len(classes) * counts[i]) for i in range(len(classes))],
                           dtype=torch.float, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")

    def make_opt_sched(ep):
        """Phase 1 (ep < warmup): head only. Phase 2: whole network at a lower LR."""
        if ep < args.warmup:
            set_backbone_trainable(model, False)
            o = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=args.lr, weight_decay=1e-4)
        else:
            set_backbone_trainable(model, True)
            o = torch.optim.AdamW(model.parameters(),
                                  lr=args.lr / 5 if args.warmup > 0 else args.lr, weight_decay=1e-4)
        s = torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=max(1, args.epochs - args.warmup))
        return o, s

    start_ep, best, log = 0, -1.0, []
    ck = None
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        assert ck["arch"] == args.arch and ck["classes"] == classes, "checkpoint does not match this run"
        model.load_state_dict(ck["state_dict"])
        start_ep, best, log = ck["epoch"], ck["best"], ck["log"]
        prev_best = Path(args.resume).parent / "best.pt"
        if prev_best.exists() and prev_best.resolve() != (out / "best.pt").resolve():
            shutil.copy2(prev_best, out / "best.pt")
        print(f"Resuming from epoch {start_ep} (best val macro-F1 so far {best:.4f})")

    phase2 = start_ep >= args.warmup
    opt, sched = make_opt_sched(start_ep)
    if ck is not None:
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        if "scaler" in ck:
            scaler.load_state_dict(ck["scaler"])

    for ep in range(start_ep, args.epochs):
        if (ep >= args.warmup) != phase2:      # entering phase 2: unfreeze and rebuild optimizer
            phase2 = True
            opt, sched = make_opt_sched(ep)
        model.train(); t0, tot = time.time(), 0.0
        for x, y in tr_dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * len(y)
        sched.step()
        acc, f1 = run_eval(model, va_dl, device)
        log.append(dict(epoch=ep + 1, loss=tot / len(tr_ds), val_acc=acc, val_macro_f1=f1))
        print(f"epoch {ep+1}/{args.epochs}  loss {tot/len(tr_ds):.4f}  val_acc {acc:.4f}  val_f1 {f1:.4f}  ({time.time()-t0:.0f}s)", flush=True)
        if f1 > best:
            best = f1
            torch.save({"state_dict": model.state_dict(), "arch": args.arch, "classes": classes}, out / "best.pt")
        torch.save({"state_dict": model.state_dict(), "arch": args.arch, "classes": classes,
                    "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": ep + 1, "best": best, "log": log}, out / "last.pt")
        (out / "train_log.json").write_text(json.dumps(log, indent=2))

    (out / "classes.json").write_text(json.dumps(classes, indent=2))
    print("Best val macro-F1:", round(best, 4), "-> saved", out / "best.pt")


if __name__ == "__main__":
    main()
