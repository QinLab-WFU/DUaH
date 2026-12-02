# DUaH

This repository contains the implementation of **Deep Uncertainty-aware Hashing via Adaptive Supervision for Image Retrieval with Noisy Labels**

## Environment

```text
Python 3.8
PyTorch 2.5.1 (CUDA 11.8)
torchvision
numpy
loguru
timm
scipy
scikit-learn
```

## Dataset metadata

The default metadata directory is `./_datasets`:

```text
_datasets/
├── cifar/
├── coco/
├── flickr/
└── nuswide/
    ├── train.txt
    ├── query.txt
    ├── dbase.txt
    ├── concepts.txt
    └── images/location.ini
```

## Fixed NRCH noisy labels

The code reads fixed dataset-level PKLs and never generates noise during
training:

```text
noisy_labels/
├── noise_rate=0.2/
│   ├── cifar_0.2_noisy_labels.pkl
│   ├── coco_0.2_noisy_labels.pkl
│   ├── flickr_0.2_noisy_labels.pkl
│   └── nuswide_0.2_noisy_labels.pkl
├── noise_rate=0.4/
├── noise_rate=0.6/
└── noise_rate=0.8/
```

## Run one setting

From the repository root, run for example MIRFLICKR-25K with 32-bit codes and
40% noise:

```bash
python train.py \
  --datasets flickr \
  --bits 32 \
  --noise-rate 0.4 \
  --data-dir ./_datasets \
  --noise-dir ./noisy_labels \
  --save-dir ./output
```

## Run the standard grid

Omitting `--noise-rate` runs noise rates 0.2, 0.4, 0.6, and 0.8:

```bash
python train.py \
  --datasets cifar coco flickr nuswide \
  --bits 16 32 64 128 \
  --data-dir ./_datasets \
  --noise-dir ./noisy_labels \
  --save-dir ./output
```

