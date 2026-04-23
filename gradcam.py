"""
gradcam.py — Grad-CAM via PyTorch forward/backward hooks.

Implements Selvaraju et al. (2020) on a trained VGG16 from this repo. Uses
`register_full_backward_hook` rather than the legacy `register_backward_hook`
to avoid the known input/output-shape swap bug in older PyTorch versions.

Hooks are *removed* after visualization (`gcam.remove()`), otherwise they
stay attached and corrupt future gradient computations.

Usage:
    python gradcam.py --ckpt ./runs/default/model.pt \
                       --data-root ./data_splits --out ./runs/default/cam
"""
from __future__ import annotations
import argparse
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision import transforms
from PIL import Image

from model_builder import build_vgg16
from data_prep import IMAGENET_MEAN, IMAGENET_STD

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class GradCAM:
    """Grad-CAM on a single named conv layer (hooks auto-register on init)."""
    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module):
        self.model  = model
        self.grads  = None
        self.acts   = None
        self._hooks = [
            layer.register_forward_hook(
                lambda m, i, o: setattr(self, "acts", o.detach())),
            layer.register_full_backward_hook(
                lambda m, gi, go: setattr(self, "grads", go[0].detach())),
        ]

    def generate(self, img_t: torch.Tensor) -> np.ndarray:
        self.model.eval()
        out = self.model(img_t.unsqueeze(0).to(DEVICE))
        self.model.zero_grad()
        out.squeeze().backward()
        w   = self.grads.mean(dim=(2, 3), keepdim=True)    # GAP -> per-channel weight
        cam = (w * self.acts).sum(dim=1).squeeze()          # weighted sum over channels
        cam = torch.clamp(cam, min=0)                       # ReLU
        cam = cam / (cam.max() + 1e-8)                      # normalize to [0, 1]
        return cam.cpu().numpy()

    def remove(self):
        for h in self._hooks: h.remove()


def overlay(img_pil: Image.Image, cam: np.ndarray, out_path: Path):
    """Save original + heatmap overlay side by side."""
    import matplotlib.cm as cm
    img_np = np.asarray(img_pil.resize((180, 180))).astype(np.float32) / 255.0
    # upsample cam to 180x180
    cam_up = Image.fromarray((cam * 255).astype(np.uint8)).resize((180, 180))
    cam_up = np.asarray(cam_up).astype(np.float32) / 255.0
    heat = cm.jet(cam_up)[..., :3]
    overlay_img = 0.55 * img_np + 0.45 * heat
    overlay_img = np.clip(overlay_img, 0, 1)

    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    axes[0].imshow(img_np);        axes[0].set_title("input");     axes[0].axis("off")
    axes[1].imshow(overlay_img);   axes[1].set_title("Grad-CAM");  axes[1].axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt",      type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out",       type=Path, default=Path("./cam"))
    parser.add_argument("--n-def",     type=int, default=6)
    parser.add_argument("--n-ok",      type=int, default=6)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    model = build_vgg16(pretrained=False)
    model.load_state_dict(torch.load(args.ckpt, map_location=DEVICE))
    model.to(DEVICE).eval()

    # Hook the last conv layer of VGG16 features
    # VGG16 features: conv stacks end at index 28 (conv5_3)
    target_layer = model.features[28]
    gcam = GradCAM(model, target_layer)

    preprocess = transforms.Compose([
        transforms.Resize((180, 180)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    try:
        for cls, n in [("DEF", args.n_def), ("OK", args.n_ok)]:
            img_paths = sorted((args.data_root / "test" / cls).glob("*"))[:n]
            for p in img_paths:
                pil = Image.open(p).convert("RGB")
                img_t = preprocess(pil)
                cam = gcam.generate(img_t)
                overlay(pil, cam, args.out / f"{cls}_{p.stem}.png")
                print(f"wrote {args.out / f'{cls}_{p.stem}.png'}")
    finally:
        gcam.remove()


if __name__ == "__main__":
    main()
