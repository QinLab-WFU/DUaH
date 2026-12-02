import json
import os
import pickle
import time

import torch
from loguru import logger
from timm.utils import AverageMeter

from _data import build_loaders, get_topk, get_class_num
from _utils import (
    build_optimizer,
    calc_learnable_params,
    calc_map_eval,
    EarlyStopping,
    init,
    print_in_md,
    save_checkpoint,
    seed_everything,
    validate_smart,
    rename_output,
)
from config import get_config
from loss import ProxyAnchorMod, ProxyNCAMod
from network import build_model
from utils import mixup


def train_epoch(args, dataloader, net, criterion, optimizer, epoch, noisy_labels):
    tic = time.time()

    stat_meters = {}
    for x in ["loss_ori", "loss_mix", "loss", "mAP"]:
        stat_meters[x] = AverageMeter()

    net.train()
    for images, clean_labels, indices in dataloader:
        images = images.to(args.device)
        clean_labels = clean_labels.to(args.device)
        batch_labels = noisy_labels[indices].to(args.device)

        # Compute original loss
        m_ori, v_ori = net(images)
        loss_ori = criterion(m_ori, v_ori, batch_labels)
        stat_meters["loss_ori"].update(loss_ori)

        # Compute mixed loss
        x_mix, y_1, y_2, _lambda = mixup(images, batch_labels, 1.0)
        m_mix, v_mix = net(x_mix)

        loss_mix1 = criterion(m_mix, v_mix, y_1)
        loss_mix2 = criterion(m_mix, v_mix, y_2)
        loss_mix = _lambda * loss_mix1 + (1 - _lambda) * loss_mix2
        stat_meters["loss_mix"].update(loss_mix)

        loss = loss_ori + loss_mix
        stat_meters["loss"].update(loss)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # to check overfitting
        map_v = calc_map_eval(m_ori.sign(), clean_labels)
        stat_meters["mAP"].update(map_v)

        torch.cuda.empty_cache()

    toc = time.time()
    sm_str = ""
    for x in stat_meters.keys():
        sm_str += f"[{x}:{stat_meters[x].avg:.1f}]" if "n_" in x else f"[{x}:{stat_meters[x].avg:.4f}]"
    logger.info(
        f"[Training][dataset:{args.dataset}][bits:{args.n_bits}][epoch:{epoch}/{args.n_epochs - 1}][time:{(toc - tic):.3f}]{sm_str}"
    )


def train_init(args):
    # setup net
    net, out_idx = build_model(args, True)

    # setup criterion
    if args.loss_type == "panc":
        criterion = ProxyAnchorMod(args.n_classes, args.n_bits, args.alpha, args.delta).to(args.device)
    elif args.loss_type == "pnca":
        criterion = ProxyNCAMod(args.n_classes, args.n_bits, args.scale).to(args.device)
    else:
        raise NotImplementedError

    logger.info(f"number of learnable params: {calc_learnable_params(net, criterion)}")

    # setup optimizer
    to_optim = [
        {"params": net.parameters(), "lr": args.lr, "weight_decay": args.wd},
        {"params": criterion.parameters(), "lr": args.lr * 100},
    ]
    optimizer = build_optimizer(args.optimizer, to_optim)

    return net, out_idx, criterion, optimizer


def train(args, train_loader, query_loader, dbase_loader):
    net, out_idx, criterion, optimizer = train_init(args)
    noisy_labels = load_noisy_labels(args, train_loader)

    early_stopping = EarlyStopping()

    for epoch in range(args.n_epochs):
        train_epoch(args, train_loader, net, criterion, optimizer, epoch, noisy_labels)

        # we monitor mAP@topk validation accuracy every 5 epochs
        if (epoch + 1) % 5 == 0 or (epoch + 1) == args.n_epochs:
            early_stop = validate_smart(
                args,
                query_loader,
                dbase_loader,
                early_stopping,
                epoch,
                model=net,
                out_idx=out_idx,
                multi_thread=args.multi_thread,
            )
            if early_stop:
                break

    if early_stopping.counter == early_stopping.patience:
        logger.info(
            f"without improvement, will save & exit, best mAP: {early_stopping.best_map:.3f}, best epoch: {early_stopping.best_epoch}"
        )
    else:
        logger.info(
            f"reach epoch limit, will save & exit, best mAP: {early_stopping.best_map:.3f}, best epoch: {early_stopping.best_epoch}"
        )

    save_checkpoint(args, early_stopping.best_checkpoint)

    return early_stopping.best_epoch, early_stopping.best_map


def load_noisy_labels(args, train_loader):
    """Load one fixed NRCH label matrix aligned with the training split."""
    if args.noise_rate is None or not 0 < args.noise_rate < 1:
        raise ValueError(f"noise_rate must lie in (0, 1), got {args.noise_rate}")

    root = args.noise_dir
    if root is None:
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "noisy_labels")
    root = os.path.abspath(os.path.expanduser(root))
    rate = f"{args.noise_rate:g}"
    label_path = os.path.join(
        root,
        f"noise_rate={rate}",
        f"{args.dataset}_{rate}_noisy_labels.pkl",
    )
    if not os.path.isfile(label_path):
        raise FileNotFoundError(
            "NRCH noisy-label file was not found:\n"
            f"  {label_path}\n"
            "Generate or copy the fixed NRCH PKL before training."
        )

    with open(label_path, "rb") as f:
        noisy_labels = torch.as_tensor(pickle.load(f), dtype=torch.float32).cpu()
    clean_labels = torch.as_tensor(
        train_loader.dataset.get_all_labels(), dtype=torch.float32
    ).cpu()
    if noisy_labels.shape != clean_labels.shape:
        raise ValueError(
            f"Noisy-label shape mismatch for {args.dataset}: expected "
            f"{tuple(clean_labels.shape)}, got {tuple(noisy_labels.shape)} from {label_path}. "
            "The PKL and train.txt must use the same split and sample ordering."
        )
    if not torch.all((noisy_labels == 0) | (noisy_labels == 1)):
        raise ValueError(f"NRCH labels must be binary (0/1): {label_path}")

    changed_rate = (noisy_labels != clean_labels).any(dim=1).float().mean().item()
    logger.info(
        f"Loaded fixed NRCH labels: requested_rate={args.noise_rate:g}, "
        f"changed_sample_rate={changed_rate:.6f}, shape={tuple(noisy_labels.shape)}, "
        f"path={label_path}"
    )
    return noisy_labels


def main():
    init()
    args = get_config()

    if getattr(args, "rename", False):
        rename_output(args)

    dummy_logger_id = None
    output_root = args.save_dir
    noise_rates = [args.noise_rate] if args.noise_rate is not None else [0.2, 0.4, 0.6, 0.8]
    for noise_rate in noise_rates:
        if str(noise_rate) in args.skips:
            continue
        print(f"processing noise-rate: {noise_rate}")
        args.noise_rate = noise_rate
        rst = []

        for hash_bit in args.bits:
            if str(hash_bit) in args.skips:
                continue
            print(f"processing hash-bit: {hash_bit}")
            args.n_bits = hash_bit

            for dataset in args.datasets:
                if dataset in args.skips:
                    continue
                print(f"processing dataset: {dataset}")
                args.dataset = dataset
                args.n_classes = get_class_num(dataset)
                args.topk = get_topk(dataset)

                # Every grid point is an independent reproducible run.
                seed_everything(args.seed)
                train_loader, query_loader, dbase_loader = build_loaders(
                    dataset, args.data_dir,
                    batch_size=args.batch_size,
                    num_workers=args.n_workers,
                )

                args.save_dir = os.path.join(
                    output_root, f"{dataset}_nr={noise_rate:g}", str(hash_bit)
                )
                os.makedirs(args.save_dir, exist_ok=True)
                if any(x.endswith(".pth") for x in os.listdir(args.save_dir)):
                    print(f"*.pth exists in {args.save_dir}, will pass")
                    continue

                if dummy_logger_id is not None:
                    logger.remove(dummy_logger_id)
                dummy_logger_id = logger.add(f"{args.save_dir}/train.log", mode="w", level="INFO")

                with open(f"{args.save_dir}/config.json", "w") as f:
                    json.dump(vars(args), f, indent=4, sort_keys=True)

                best_epoch, best_map = train(args, train_loader, query_loader, dbase_loader)
                rst.append(
                    {"dataset": dataset, "hash_bit": hash_bit,
                     "best_epoch": best_epoch, "best_map": best_map}
                )

        print(f"noise_rate: {noise_rate}")
        print_in_md(rst)


if __name__ == "__main__":
    main()
