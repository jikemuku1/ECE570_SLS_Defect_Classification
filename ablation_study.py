"""
ablation_study.py — Data-scale ablation on VGG16 (paper's suggested future work).

Sweeps FRACTIONS = [0.25, 0.50, 0.75, 1.00] of the 2,000-per-class balanced
training set. Validation and test sets are held identical across all four
runs, so test metrics are directly comparable. SEED=42 is fixed.

This is the new result presented in CP2 beyond the bare reproduction.

Usage:
    python ablation_study.py --data-root ./data_splits --out ./runs/ablation
"""
from __future__ import annotations
import argparse, json, random, shutil
from pathlib import Path

from data_prep import get_loaders
from model_builder import build_vgg16, unfreeze_top_layers
from train import run_phase, full_evaluate, set_seed, SEED, DEVICE

FRACTIONS = [0.25, 0.50, 0.75, 1.00]
N_PER_CLASS_FULL = 1000  # balanced training size per class at 100%


# def build_subsample(full_root: Path, frac: float, out_root: Path) -> Path:
#     """Subsample train/ to `frac` per class. val/ and test/ are linked as-is."""
#     run_dir = out_root / f"frac_{int(frac*100):03d}"
#     if run_dir.exists():
#         shutil.rmtree(run_dir)
#     run_dir.mkdir(parents=True)
#
#     n_keep = int(N_PER_CLASS_FULL * frac)
#     rng = random.Random(SEED)
#
#     # train: subsample OK (unique images) and ROS DEF within the subsample
#     for cls in ("OK", "DEF"):
#         src_dir = full_root / "train" / cls
#         dst_dir = run_dir / "train" / cls
#         dst_dir.mkdir(parents=True)
#         files = sorted(src_dir.glob("*"))
#         if cls == "OK":
#             chosen = rng.sample(files, n_keep)
#             for p in chosen:
#                 (dst_dir / p.name).symlink_to(p.resolve())
#         else:
#             # Use only the unique DEF files first (no "dup" prefix), then ROS
#             unique = [p for p in files if not p.name.startswith("dup")]
#             # 306 unique DEF frames are in full_root/train/DEF before ROS
#             n_unique = min(int(306 * frac), len(unique))
#             # Ensure we keep at least 1 unique frame
#             n_unique = max(n_unique, 1)
#             chosen_unique = rng.sample(unique, n_unique)
#             for p in chosen_unique:
#                 (dst_dir / p.name).symlink_to(p.resolve())
#             # ROS: duplicate until we hit n_keep
#             i = 0
#             while len(list(dst_dir.glob("*"))) < n_keep:
#                 src = chosen_unique[i % len(chosen_unique)]
#                 dst = dst_dir / f"dup{i:05d}_{src.name}"
#                 dst.symlink_to(src.resolve())
#                 i += 1
#
#     # val/test: symlink whole directories (identical across fractions)
#     for split in ("val", "test"):
#         for cls in ("OK", "DEF"):
#             src = (full_root / split / cls).resolve()
#             dst = run_dir / split / cls
#             dst.parent.mkdir(parents=True, exist_ok=True)
#             dst.symlink_to(src)
#
#     return run_dir

def build_subsample(full_root: Path, frac: float, out_root: Path) -> Path:
    """Subsample train/ to `frac` per class. val/ and test/ are copied as-is."""
    run_dir = out_root / f"frac_{int(frac * 100):03d}"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)

    n_keep = int(N_PER_CLASS_FULL * frac)
    rng = random.Random(SEED)

    # train: subsample OK (unique images) and ROS DEF within the subsample
    for cls in ("OK", "DEF"):
        src_dir = full_root / "train" / cls
        dst_dir = run_dir / "train" / cls
        dst_dir.mkdir(parents=True, exist_ok=True)

        files = sorted([f for f in src_dir.glob("*") if f.is_file()])

        if cls == "OK":
            chosen = rng.sample(files, min(n_keep, len(files)))
            for p in chosen:
                shutil.copy2(p, dst_dir / p.name)  # 改为复制文件
        else:
            # Use only the unique DEF files first (no "dup" prefix), then ROS
            unique = [p for p in files if not p.name.startswith("dup")]
            n_unique = min(int(306 * frac), len(unique))
            n_unique = max(n_unique, 1)
            chosen_unique = rng.sample(unique, n_unique)

            # 复制唯一文件
            for p in chosen_unique:
                shutil.copy2(p, dst_dir / p.name)

            # ROS: 复制直到达到 n_keep
            existing_files = list(dst_dir.glob("*"))
            i = 0
            while len(existing_files) < n_keep:
                src = chosen_unique[i % len(chosen_unique)]
                dst = dst_dir / f"dup{i:05d}_{src.name}"
                shutil.copy2(src, dst)
                existing_files.append(dst)
                i += 1

    # val/test: 复制整个目录（而不是符号链接）
    for split in ("val", "test"):
        for cls in ("OK", "DEF"):
            src = full_root / split / cls
            dst = run_dir / split / cls
            dst.mkdir(parents=True, exist_ok=True)
            for file in src.glob("*"):
                if file.is_file():
                    shutil.copy2(file, dst / file.name)

    return run_dir

def main():
    parser = argparse.ArgumentParser()
    # parser.add_argument("--data-root", type=Path, default=Path("./data_splits"))
    parser.add_argument("--data-root", type=Path, default=Path("./data_balanced"))
    parser.add_argument("--out",       type=Path, default=Path("./runs/ablation"))
    parser.add_argument("--epochs-p1", type=int, default=30)
    parser.add_argument("--epochs-p2", type=int, default=30)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    results = {}

    for frac in FRACTIONS:
        print(f"\n============ FRACTION {int(frac*100)}% ============")
        set_seed(SEED)
        sub_root = build_subsample(args.data_root, frac, args.out)
        loaders = get_loaders(sub_root, batch_size=64)

        model = build_vgg16(pretrained=True)
        run_phase(model, loaders, "Phase1", args.epochs_p1)
        unfreeze_top_layers(model, "VGG16")
        run_phase(model, loaders, "Phase2", args.epochs_p2)

        metrics, _, _ = full_evaluate(model, loaders["test"])
        results[f"{int(frac*100)}pct"] = metrics
        print(f"[frac={frac}] {metrics}")

        with open(args.out / "results.json", "w") as f:
            json.dump(results, f, indent=2, default=float)

    # pretty summary
    print("\n=== ABLATION SUMMARY ===")
    print(f"{'Scale':<8}{'Acc':>8}{'Prec':>8}{'Rec':>8}{'F1':>8}{'AUC':>8}")
    for k, m in results.items():
        print(f"{k:<8}{m['Accuracy']:>8.3f}{m['Precision']:>8.3f}"
              f"{m['Recall']:>8.3f}{m['F1']:>8.3f}{m['ROC-AUC']:>8.3f}")


if __name__ == "__main__":
    main()
