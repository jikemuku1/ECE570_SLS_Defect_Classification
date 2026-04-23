"""
train.py — Two-phase transfer-learning trainer for SLS powder bed classification.

Phase 1: backbone frozen, train classifier head (30 epochs, lr=1e-3).
Phase 2: unfreeze top-4 conv layers, continue training head + top layers.

Hyperparameters match Westphal & Seitz (2021) Table 1:
    Adam(beta1=0.9, beta2=0.999), lr=1e-3, batch=64
    ReduceLROnPlateau(patience=5), EarlyStopping(patience=20)
    Binary cross-entropy loss, sigmoid output

Usage:
    python train.py --arch VGG16 --aug 1 --pretrained 1 --data-root ./data_splits
"""
from __future__ import annotations
import argparse, random, json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, confusion_matrix)

from data_prep import get_loaders
from model_builder import build_model, unfreeze_top_layers

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class EarlyStopping:
    def __init__(self, patience: int = 20):
        self.patience = patience
        self.best = float("inf")
        self.count = 0
        self.stop = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best - 1e-4:
            self.best = val_loss
            self.count = 0
        else:
            self.count += 1
            if self.count >= self.patience:
                self.stop = True
        return self.stop


def run_phase(model: nn.Module, loaders: dict, phase: str,
              epochs: int, lr: float = 1e-3) -> dict:
    """Train for `epochs`, return history dict."""
    model.to(DEVICE)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = Adam(trainable, lr=lr, betas=(0.9, 0.999))
    scheduler = ReduceLROnPlateau(optimizer, mode="min", patience=5, factor=0.5)
    criterion = nn.BCELoss()
    stopper = EarlyStopping(patience=20)

    history = {"train_loss": [], "val_loss": [],
               "train_acc": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        # ---- train ----
        model.train()
        tr_loss = tr_correct = tr_n = 0
        for x, y in loaders["train"]:
            x = x.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE).float().unsqueeze(1)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item() * x.size(0)
            tr_correct += ((out > 0.5).float() == y).sum().item()
            tr_n += x.size(0)

        # ---- val ----
        model.eval()
        va_loss = va_correct = va_n = 0
        with torch.no_grad():
            for x, y in loaders["val"]:
                x = x.to(DEVICE, non_blocking=True)
                y = y.to(DEVICE).float().unsqueeze(1)
                out = model(x)
                va_loss += criterion(out, y).item() * x.size(0)
                va_correct += ((out > 0.5).float() == y).sum().item()
                va_n += x.size(0)

        tr_loss /= tr_n; va_loss /= va_n
        tr_acc = tr_correct / tr_n; va_acc = va_correct / va_n
        scheduler.step(va_loss)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)

        print(f"[{phase}] epoch {epoch:02d}/{epochs}  "
              f"train_loss={tr_loss:.4f} val_loss={va_loss:.4f}  "
              f"train_acc={tr_acc:.4f} val_acc={va_acc:.4f}")

        if stopper(va_loss):
            print(f"[{phase}] early stop at epoch {epoch}")
            break

    return history


@torch.no_grad()
def full_evaluate(model: nn.Module, loader) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval().to(DEVICE)
    y_true, y_score = [], []
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        out = model(x).squeeze(1).cpu().numpy()
        y_true.append(y.numpy()); y_score.append(out)
    y_true  = np.concatenate(y_true)
    y_score = np.concatenate(y_score)
    y_pred  = (y_score > 0.5).astype(int)

    # DEF is the positive class; ImageFolder sorts alphabetically so class
    # indices are {"DEF": 0, "OK": 1}. Flip so DEF=1 is the minority/positive.
    y_true = 1 - y_true
    y_pred = 1 - y_pred
    y_score = 1 - y_score
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics = {
        "Accuracy":  accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall":    recall_score(y_true, y_pred, zero_division=0),
        "FPR":       fp / (fp + tn) if (fp + tn) else 0.0,
        "F1":        f1_score(y_true, y_pred, zero_division=0),
        "ROC-AUC":   roc_auc_score(y_true, y_score),
        "CM": {"TP": int(tp), "FP": int(fp), "FN": int(fn), "TN": int(tn)},
    }
    return metrics, y_true, y_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", choices=["VGG16", "Xception"], default="VGG16")
    # parser.add_argument("--data-root", type=Path, default=Path("./data_splits"))
    parser.add_argument("--data-root", type=Path, default=Path("./data_balanced"))
    parser.add_argument("--pretrained", type=int, default=1,
                        help="1=ImageNet init (Exp 1/2), 0=scratch (Exp 3)")
    parser.add_argument("--aug", type=int, default=1,
                        help="1=with augmentation (Exp 1/3), 0=without (Exp 2)")
    parser.add_argument("--epochs-p1", type=int, default=30)
    parser.add_argument("--epochs-p2", type=int, default=30)
    parser.add_argument("--out", type=Path, default=Path("./runs/default"))
    args = parser.parse_args()

    set_seed(SEED)
    args.out.mkdir(parents=True, exist_ok=True)

    loaders = get_loaders(args.data_root, batch_size=64)
    # Exp 2 uses eval_tf (no aug) on train set too — flip the train transform:
    if not args.aug:
        from data_prep import IMAGENET_MEAN, IMAGENET_STD
        from torchvision import transforms
        no_aug = transforms.Compose([
            transforms.Resize((180, 180)), transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        loaders["train"].dataset.transform = no_aug

    model = build_model(args.arch, pretrained=bool(args.pretrained))
    h1 = run_phase(model, loaders, "Phase1", args.epochs_p1)
    unfreeze_top_layers(model, args.arch)
    h2 = run_phase(model, loaders, "Phase2", args.epochs_p2)

    metrics, y_true, y_score = full_evaluate(model, loaders["test"])
    print("\n=== TEST METRICS ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    torch.save(model.state_dict(), args.out / "model.pt")
    with open(args.out / "metrics.json", "w") as f:
        json.dump({"metrics": metrics,
                   "phase1_history": h1,
                   "phase2_history": h2}, f, indent=2, default=float)


if __name__ == "__main__":
    main()
