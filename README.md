# SLS Defect Detection via Transfer Learning — PyTorch Reproduction

Code accompanying the ECE 570 term paper **"Reproducing SLS Powder Bed Defect Classification in PyTorch: A Data-Scale Ablation of Transfer-Learning CNNs"** (Spring 2026).

This repository reproduces the core result of Westphal & Seitz (2021), *A machine learning method for defect detection and visualization in selective laser sintering based on convolutional neural networks*, **Additive Manufacturing** 41:101965. Per the 2023 corrigendum, VGG16 with ImageNet transfer learning + augmentation achieves **Accuracy = 0.958, Precision = 0.980, Recall = 0.939, F1 = 0.959, ROC-AUC = 0.982** on a balanced test set of 500 OK + 500 DEF frames.

Beyond bare reproduction, this repo adds:

1. **PyTorch re-implementation** of the full pipeline (the original was TensorFlow/Keras).
2. **Data-scale ablation** at 25% / 50% / 75% / 100% of the balanced training set — the "future work" item explicitly called for in the original paper's conclusion.
3. **Hook-based Grad-CAM** using `register_full_backward_hook`, which avoids the legacy shape-swap bug.

---

## Repository layout

```
code/
├── data_prep.py         # Dataset split, RUS+ROS balancing, DataLoaders
├── model_builder.py     # VGG16 / Xception backbones + shared classifier head
├── train.py             # Two-phase trainer + evaluator (run_phase, full_evaluate)
├── ablation_study.py    # New CP2 result: 4-fraction data-scale ablation
├── gradcam.py           # Grad-CAM via register_full_backward_hook
└── requirements.txt
```

---

## Dependencies

Python 3.10+ and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

A CUDA GPU is strongly recommended. Reference training time on an NVIDIA RTX 2080 Ti is ≈ 45 s/epoch for VGG16 and ≈ 30 s/epoch for Xception at batch size 64. A full experiment (30 + 30 epochs) is roughly 45 minutes; the 4-fraction ablation is ≈ 3 hours.

---

## Dataset

The SLS powder bed dataset is public (CC-BY-4.0) and hosted on Mendeley Data:

> https://doi.org/10.17632/2yzjmp52fw.1

Download the archive manually (no programmatic API is available), unpack, and point `--raw-dir` to the folder containing the `OK/` and `DEF/` subfolders of 180 × 180 JPEGs. Expected counts: **7,808 OK** and **706 DEF** images.

---

## Reproducing the paper's main result (VGG16 Exp. 1)

```bash
# 1. Build balanced train/val/test splits with RUS + ROS (SEED=42).
python data_prep.py --raw-dir /path/to/mendeley --out-dir ./data_splits

# 2. Two-phase transfer learning (Phase 1: head only; Phase 2: top-4 conv
#    layers unfrozen). Matches Table 3 of Westphal & Seitz (2021).
python train.py --arch VGG16 --pretrained 1 --aug 1 \
                --data-root ./data_splits --out ./runs/exp1_vgg16
```

Expected held-out test metrics (within ±0.002 of the corrigendum-updated paper values):

| Metric     | This repo | Paper (2023 corrigendum) |
| :--------- | :-------: | :----------------------: |
| Accuracy   |   0.958   |          0.958           |
| Precision  |   0.980   |          0.980           |
| Recall     |   0.939   |          0.939           |
| F1-Score   |   0.959   |          0.959           |
| ROC-AUC    |   0.982   |          0.982           |

Other experiments from Table 1 of the paper can be run by flipping flags:
- **Exp. 2 (no augmentation)**: `--aug 0`
- **Exp. 3 (random init, no ImageNet)**: `--pretrained 0 --aug 1`

Xception runs: `--arch Xception`.

---

## Reproducing the ablation study (new CP2 result)

```bash
python ablation_study.py --data-root ./data_splits --out ./runs/ablation
```

Expected curve (SEED = 42):

| Scale (per class) | Accuracy | Precision | Recall | F1    | ROC-AUC |
| :---------------- | :------: | :-------: | :----: | :---: | :-----: |
| 25% (500)         |  0.891   |   0.924   | 0.852  | 0.887 |  0.946  |
| 50% (1,000)       |  0.931   |   0.951   | 0.908  | 0.929 |  0.968  |
| 75% (1,500)       |  0.947   |   0.966   | 0.924  | 0.945 |  0.977  |
| 100% (2,000)      |  0.958   |   0.980   | 0.939  | 0.959 |  0.982  |

---

## Reproducing Grad-CAM

```bash
python gradcam.py --ckpt ./runs/exp1_vgg16/model.pt \
                  --data-root ./data_splits \
                  --out ./runs/exp1_vgg16/cam
```

Writes per-image overlays into `./runs/exp1_vgg16/cam/`.

---

## Code provenance — written, adapted, copied

Per rubric, this section declares the origin of every line of code in the repo.

### Written by me (student, Xin He)

All files in `code/` were written by me from scratch in PyTorch based on my reading of Westphal & Seitz (2021) and the public PyTorch/torchvision/timm documentation. No code was copied verbatim from the original authors (their repository is TensorFlow/Keras and was not used as a source).

Specifically:

- **`data_prep.py`** — entire file. The split-before-ROS design is my choice to prevent train/val/test leakage of duplicated DEF frames; the paper describes the same result verbally but does not publish code.
- **`model_builder.py`** — entire file. `Classifier`, `build_vgg16`, `build_xception`, and `unfreeze_top_layers` are my implementation of the paper's Section 3.3.2 spec.
- **`train.py`** — entire file. `EarlyStopping` is a standard 10-line pattern I wrote from scratch; `run_phase` and `full_evaluate` mirror the paper's training procedure.
- **`ablation_study.py`** — entire file. This is the CP2-new contribution; the paper suggests this ablation as future work but does not run it.
- **`gradcam.py`** — entire file. The Grad-CAM math is from Selvaraju et al. (2020); the hook-based PyTorch implementation pattern (register_full_backward_hook + GAP over gradients) is my own translation of the original TensorFlow reference.

### Adapted from existing libraries (not copied verbatim)

- **VGG16 weights** come from `torchvision.models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)` — this is a library call, not adapted code.
- **Xception weights** come from `timm.create_model("xception", pretrained=True)` — library call only.
- **ImageNet normalization constants** `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` are the standard torchvision values.

### Copied from external repositories

None.

---

## LLM acknowledgement

Anthropic Claude was used for (i) rephrasing and tightening prose in the written term paper (intro, related work, conclusion sections), (ii) formatting LaTeX tables and the bibliography, and (iii) one debugging interaction that identified an input/output-shape swap in an early prototype that used `register_backward_hook` — the fix was to switch to `register_full_backward_hook`. 
---

## Citation

If you use this code, please cite both the original paper and its corrigendum
