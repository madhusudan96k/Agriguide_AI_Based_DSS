"""Split PlantVillage into train/val/test WITHOUT leakage.

PlantVillage contains many augmented copies of the same leaf photo. A random image-level
split puts near-duplicates in both train and test and inflates accuracy. Original file
names look like '<uuid>___RS_HL 1817.JPG', so we group by the part before '___' and split
by group (best effort; check your copy of the dataset).
"""
import argparse, csv, random, re, shutil
from collections import defaultdict
from pathlib import Path
import config

IMG_EXT = {".jpg", ".jpeg", ".png"}


def group_key(p: Path) -> str:
    stem = p.stem
    if "___" in stem:
        return stem.split("___")[0]
    return re.sub(r"(_flip.*|_rotate.*|_crop.*|_contrast.*|_brightness.*)$", "", stem, flags=re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=str(config.RAW_DIR))
    ap.add_argument("--out", default=str(config.PROCESSED_DIR))
    ap.add_argument("--crops", nargs="+", default=config.SELECTED_CROPS)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    args = ap.parse_args()
    if not 0 < args.val < 1 or not 0 < args.test < 1 or args.val + args.test >= 1:
        raise SystemExit("--val and --test must be positive fractions whose sum is below 1.")

    rng = random.Random(config.SEED)
    raw, out = Path(args.raw), Path(args.out)
    old_manifest = out / "manifest.csv"
    if old_manifest.exists():
        with open(old_manifest, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                old_path = Path(row.get("path", "")).resolve()
                try:
                    old_path.relative_to(out.resolve())
                except ValueError:
                    continue
                if old_path.is_file():
                    old_path.unlink()
    rows = []
    if not raw.is_dir():
        raise SystemExit(f"Raw dataset directory not found: {raw}")
    for cls_dir in sorted(d for d in raw.iterdir() if d.is_dir()):
        if cls_dir.name.split("___")[0] not in args.crops:
            continue
        groups = defaultdict(list)
        for f in cls_dir.iterdir():
            if f.suffix.lower() in IMG_EXT:
                groups[group_key(f)].append(f)
        keys = sorted(groups)
        rng.shuffle(keys)
        n = len(keys)
        if n < 3:
            print(f"Skipping {cls_dir.name}: at least 3 unique image groups are needed for all splits")
            continue
        n_test, n_val = max(1, int(n * args.test)), max(1, int(n * args.val))
        if n_test + n_val >= n:
            raise SystemExit(f"Split fractions leave no training groups for {cls_dir.name} ({n} groups).")
        split_of = {}
        for i, k in enumerate(keys):
            split_of[k] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
        for k, files in groups.items():
            for f in files:
                dst = out / split_of[k] / cls_dir.name / f.name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
                rows.append((str(dst), cls_dir.name, split_of[k], k))
        print(f"{cls_dir.name}: {n} groups, {sum(len(v) for v in groups.values())} images")

    if not rows:
        raise SystemExit("No images found for the selected crops. Check the raw folder and --crops values.")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "label", "split", "group"])
        w.writerows(rows)
    print("Done. Manifest written to", out / "manifest.csv")


if __name__ == "__main__":
    main()
