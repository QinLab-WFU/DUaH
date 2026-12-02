# DUaH with Fixed Noisy Labels

This directory contains the DUaH implementation adapted to the common noisy
label evaluation protocol. The DUaH network, uncertainty branch, proxy losses,
mixup strategy, optimizer parameter groups, and validation method are unchanged.
Only the experiment driver and supervision source are standardized.

## Environment

Use a CUDA-enabled Python environment with mutually compatible PyTorch and
torchvision builds. Main dependencies include:

```text
torch
torchvision
timm
numpy
scipy
scikit-learn
pillow
loguru
tqdm
pynvml
```

If importing torchvision reports that `torchvision::nms` does not exist,
reinstall matching PyTorch and torchvision versions before training.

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

Set the `SLURM`, `Linux`, or `Windows` entry in every `images/location.ini` to
the actual image directory. A different metadata root can be supplied with
`--data-dir`.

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

Each file must contain an `N x C` binary matrix aligned row-by-row with the
corresponding `train.txt`. Before training, the loader validates the shape and
binary values. During shuffled training it uses the dataset sample indices to
select the correct noisy labels for each batch.

The original DUaH loss and its mixup loss both receive noisy labels. Clean
labels are used only for training diagnostics and query/database evaluation.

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

Use `--skips` to omit selected items, for example:

```bash
python train.py --skips cifar 16 0.8
```

Each grid point resets the configured random seed and rebuilds its DataLoaders.
Results are saved under:

```text
output/<dataset>_nr=<rate>/<bits>/
├── config.json
├── train.log
└── e<epoch>_<mAP>.pth
```

Validation uses clean query/database labels every five epochs, and the best-mAP
checkpoint is retained.

## Main files

```text
train.py       standardized noisy-label training and experiment grid
config.py      command-line configuration
network.py     DUaH semantic and uncertainty branches
loss.py        ProxyNCA/ProxyAnchor uncertainty-aware objectives
utils.py       original mixup operation
_data.py       datasets and DataLoaders
_utils.py      metrics, validation, logging, seeding, and checkpoints
```
