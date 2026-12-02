import argparse
from os import path as osp


def get_config():
    parser = argparse.ArgumentParser(description=osp.basename(osp.dirname(__file__)))

    # common settings
    parser.add_argument("--backbone", type=str, default="resnet50_frozen_double_normalize", help="see network.py")
    parser.add_argument("--data-dir", type=str, default="./_datasets", help="directory to dataset")
    parser.add_argument("--n-workers", type=int, default=4, help="number of dataloader workers")
    parser.add_argument("--n-epochs", type=int, default=100, help="number of epochs to train for")
    parser.add_argument("--batch-size", type=int, default=120, help="batch size for training")
    parser.add_argument("--optimizer", type=str, default="adamw", help="sgd/rmsprop/adam/amsgrad/adamw")
    parser.add_argument("--lr", type=float, default=6e-4, help="learning rate")
    parser.add_argument("--wd", type=float, default=1e-4, help="weight decay")
    parser.add_argument("--device", type=str, default="cuda:0", help="device (accelerator) to use")
    parser.add_argument("--multi-thread", type=bool, default=True, help="use a separate thread for validation")

    # changed at runtime
    parser.add_argument("--dataset", type=str, default="cifar", help="cifar/nuswide/flickr/coco")
    parser.add_argument("--datasets", nargs="+", default=["cifar", "coco", "flickr", "nuswide"],
                        help="datasets to run")
    parser.add_argument("--n-classes", type=int, default=10, help="number of dataset classes")
    parser.add_argument("--topk", type=int, default=None, help="mAP@topk")
    parser.add_argument("--save-dir", type=str, default="./output", help="directory to output results")
    parser.add_argument("--n-bits", type=int, default=16, help="length of hashing binary")
    parser.add_argument("--bits", nargs="+", type=int, default=[16, 32, 64, 128],
                        help="hash-code lengths to run")

    # fixed noisy-label protocol
    parser.add_argument("--noise-rate", "--noise_rate", dest="noise_rate", type=float, default=None,
                        help="single noise rate; omit to run 0.2, 0.4, 0.6 and 0.8")
    parser.add_argument("--noise-dir", type=str, default=None,
                        help="root of NRCH noisy labels (default: <project>/noisy_labels)")
    parser.add_argument("--skips", nargs="+", type=str, default=[],
                        help="datasets, hash bits, or noise rates to skip")
    parser.add_argument("--seed", type=int, default=42, help="random seed")

    # special settings
    parser.add_argument("--loss_type", type=str, default="panc", help="panc/pnca")
    parser.add_argument("--alpha", type=int, default=32, help="hyper-parameter for ProxyAnchor")
    parser.add_argument("--delta", type=float, default=0.1, help="hyper-parameter for ProxyAnchor")
    parser.add_argument("--scale", type=int, default=9, help="hyper-parameter for ProxyNCA")

    args = parser.parse_args()

    # mods
    # args.rename = True
    args.optimizer = "adam"
    args.lr = 1e-5
    args.loss_type = "pnca"
    # args.alpha = 1
    args.scale = 1

    return args
