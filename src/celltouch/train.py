"""Train the 3D U-Net on one fold, in whichever target mode the config sets.

    python -m celltouch.train --fold 0
    python -m celltouch.train --fold 0 --set train.epochs=50 train.device=cuda:0
"""

import argparse
import gc
import json
import resource
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import load_config, plain
from .dataset import PatchDataset, VolumeStore, densest_crop
from .decode import decode, expected_num_classes, inference_spec, target_mode
from .inference import predict_volume
from .losses import (BinaryLoss, CombinedLoss, FlowLoss,
                     ThreeClassAuxLoss)
from .metrics import instance_scores, semantic_dice, summarise
from .model import build_model
from .preprocess import relabel_consecutive


def load_split(splits_file, fold):
    splits = json.loads(Path(splits_file).read_text())
    for split in splits:
        if split["fold"] == fold:
            return split["train"], split["val"]
    raise SystemExit(f"fold {fold} not found in {splits_file}")


def poly_lr(optimiser, epoch, total_epochs, initial_lr, exponent=0.9):
    """nnU-Net's polynomial decay."""
    lr = initial_lr * (1 - epoch / total_epochs) ** exponent
    for group in optimiser.param_groups:
        group["lr"] = lr
    return lr


def train_one_epoch(model, loader, criterion, optimiser, device, use_amp,
                    epoch=None, total_epochs=None):
    """One epoch. bfloat16 autocast needs no gradient scaling, unlike float16."""
    model.train()
    losses = []
    desc = f"epoch {epoch}/{total_epochs - 1}" if epoch is not None else "train"
    progress = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    for images, *target_parts in progress:
        images = images.to(device, non_blocking=True)
        moved = [t.to(device, non_blocking=True) for t in target_parts]
        # 3-class yields one tensor, flows yield (vectors, foreground).
        targets = moved[0] if len(moved) == 1 else tuple(moved)

        optimiser.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16,
                            enabled=use_amp):
            loss = criterion(model(images), targets)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 12.0)
        optimiser.step()
        losses.append(loss.item())
        progress.set_postfix(loss=f"{loss.item():.4f}",
                             mean=f"{np.mean(losses):.4f}")
    return float(np.mean(losses))


@torch.no_grad()
def validate(model, cache_dir, val_stems, cfg, device):
    """Sliding-window inference + instance recovery on each val volume.

    Flow-based instance recovery (follow_flows) scales with foreground voxel
    count and has been measured taking up to ~1 hour and 30+ GB per volume on
    the largest fold-0 volume, running inside the same process as the
    persistent DataLoader workers, model and optimiser - see
    predictions/debug_suppression/findings.md. That is both too slow to pay
    every val_every epochs and a real OOM risk. ``train.val_crop`` (Z, Y, X),
    when set, scores a bounded crop of the densest region instead of the full
    volume - representative for tracking relative progress during training,
    not a substitute for a full-volume eval on the final checkpoint.
    """
    mode = target_mode(cfg)
    flow_method = cfg.preprocess.get("flow_method") if mode == "flows" else None
    activation, flow_channels = inference_spec(cfg)
    val_crop = cfg.train.get("val_crop")
    per_volume_instances, per_volume_dice = {}, {}
    for stem in val_stems:
        store = VolumeStore(cache_dir, stem, flow_method=flow_method)
        window = densest_crop(store.instances, val_crop) if val_crop else \
            tuple(slice(None) for _ in store.shape)
        image = np.asarray(store.image[window], dtype=np.float32)
        # Ground-truth ids are numbered 1..N over the *whole* volume; a crop
        # only ever contains a sparse subset of that range. instance_scores
        # takes n_gt from labels.max(), so without relabelling, every id
        # above the crop's own count - even ones that do not exist in the
        # crop at all - would silently count as a missed detection.
        truth, _ = relabel_consecutive(np.asarray(store.instances[window]), 1)
        target = np.asarray(store.target[window])

        output = predict_volume(
            model, image, cfg.train.patch_size, device,
            num_classes=cfg.model.num_classes,
            tile_step=cfg.inference.tile_step,
            mirror_tta=False,                     # too slow to run every val pass
            batch_size=cfg.inference.batch_size,
            activation=activation,
            flow_channels=flow_channels)

        truth_foreground = (target > 0).astype(np.uint8)
        if mode in ("flows", "foreground_aux"):
            # The foreground channel is a raw logit, not a probability: these
            # heads blend with no activation, so the decision threshold is 0
            # rather than 0.5. `flow_channels` from inference_spec is also its
            # index - 3 behind the vectors, 0 when there are none.
            foreground = (output[flow_channels] >= 0).astype(np.uint8)
            per_volume_dice[stem] = semantic_dice(foreground, truth_foreground, 2)
        elif mode == "binary":
            foreground = (output[0] >= cfg.postprocess.foreground_threshold
                          ).astype(np.uint8)
            per_volume_dice[stem] = semantic_dice(foreground, truth_foreground, 2)
        else:
            # three_class_aux carries auxiliary channels after the softmax, so
            # the argmax and the Dice must both be taken over 0-2 only -
            # otherwise an aux logit outranks a class probability and the
            # semantic score is nonsense.
            n_semantic = 3 if mode == "three_class_aux" else cfg.model.num_classes
            semantic = output[:n_semantic].argmax(0).astype(np.uint8)
            per_volume_dice[stem] = semantic_dice(semantic, target, n_semantic)
        predicted = decode(output, cfg, stem)

        per_volume_instances[stem] = instance_scores(truth, predicted)
        del output, predicted, store, image, truth, target
        gc.collect()
        peak_rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
        print(f"    validated {stem[:50]:50} peak RSS so far: {peak_rss_gb:.1f} GB")

    summary = summarise(per_volume_instances)
    # Only the 3-class head has a boundary class; the flow and binary heads
    # report foreground Dice alone rather than a nan column. Class 1 is the
    # interior for three_class and the foreground for the other two.
    summary["dice_interior"] = float(np.mean([d[1] for d in per_volume_dice.values()]))
    if mode in ("three_class", "three_class_aux"):
        summary["dice_boundary"] = float(np.mean([d[2] for d in per_volume_dice.values()]))
    summary["per_volume"] = {
        stem: {"mean_ap": scores["mean_ap"],
               "ap50": scores["ap"][0.5],
               "pq": scores["pq"],
               "aji": scores["aji"],
               "n_gt": scores["n_gt"],
               "n_pred": scores["n_pred"]}
        for stem, scores in per_volume_instances.items()}
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--name", default=None, help="run directory name")
    parser.add_argument("--resume", default=None, help="checkpoint to continue from")
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    device = cfg.train.device
    torch.backends.cudnn.benchmark = True

    train_stems, val_stems = load_split(cfg.data.splits_file, args.fold)
    print(f"fold {args.fold}: {len(train_stems)} train / {len(val_stems)} val volumes")

    run_dir = Path(cfg.train.output_dir) / (args.name or f"fold{args.fold}")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(dict(cfg), sort_keys=False))

    mode = target_mode(cfg)
    flow_method = cfg.preprocess.get("flow_method") if mode == "flows" else None
    aux_targets = (cfg.preprocess.get("aux_targets") or ()
                   if mode in ("flows", "foreground_aux", "three_class_aux")
                   else ())
    # Catch a config whose head is the wrong width before spending an epoch
    # training channels the loss never reads - or, for the binary arm, before
    # training three channels of which the loss reads one.
    needed = expected_num_classes(cfg)
    if cfg.model.num_classes != needed:
        raise SystemExit(
            f"target {mode!r} with aux_targets {list(aux_targets)} needs "
            f"model.num_classes={needed}, got {cfg.model.num_classes}")
    dataset = PatchDataset(cfg.data.cache_dir, train_stems, cfg.train.patch_size,
                           cfg.train.iters_per_epoch * cfg.train.batch_size,
                           oversample_foreground=cfg.train.oversample_foreground,
                           augment_data=True, seed=cfg.data.seed,
                           target_mode=mode, flow_method=flow_method,
                           aux_targets=aux_targets,
                           contact_footprint=tuple(
                               cfg.preprocess.get("contact_footprint", (3, 3, 3))))
    loader = DataLoader(dataset, batch_size=cfg.train.batch_size, shuffle=False,
                        num_workers=cfg.train.num_workers, pin_memory=True,
                        persistent_workers=cfg.train.num_workers > 0,
                        drop_last=True)

    model = build_model(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"UNet3D: {n_params / 1e6:.1f}M parameters, features {model.features}")

    if mode in ("flows", "foreground_aux"):
        criterion = FlowLoss(cfg.train.get("flow_weight", 1.0),
                             cfg.train.get("foreground_weight", 1.0),
                             cfg.train.get("flow_scale", 5.0),
                             aux_targets=aux_targets,
                             aux_weights={
                                 "distance": cfg.train.get("distance_weight", 1.0),
                                 "boundary": cfg.train.get("boundary_weight", 1.0),
                                 "separation": cfg.train.get("separation_weight", 1.0),
                                 "contact": cfg.train.get("contact_weight", 1.0),
                             },
                             distance_scale=cfg.train.get("distance_scale", 5.0),
                             boundary_pos_weight=cfg.train.get("boundary_pos_weight"),
                             contact_pos_weight=cfg.train.get("contact_pos_weight"),
                             flow_channels=0 if mode == "foreground_aux" else 3,
                             ).to(device)
    elif mode == "binary":
        criterion = BinaryLoss(cfg.train.get("bce_weight", 1.0),
                               cfg.train.get("dice_weight", 1.0),
                               pos_weight=cfg.train.get("foreground_pos_weight"),
                               ).to(device)
    elif mode == "three_class_aux":
        criterion = ThreeClassAuxLoss(
            cfg.train.class_weights, cfg.train.ce_weight, cfg.train.dice_weight,
            aux_targets=aux_targets,
            aux_weights={"distance": cfg.train.get("distance_weight", 1.0),
                         "boundary": cfg.train.get("boundary_weight", 1.0),
                         "separation": cfg.train.get("separation_weight", 1.0),
                         "contact": cfg.train.get("contact_weight", 1.0)},
            distance_scale=cfg.train.get("distance_scale", 5.0),
            separation_scale=cfg.train.get("separation_scale", 40.0),
            boundary_pos_weight=cfg.train.get("boundary_pos_weight"),
            contact_pos_weight=cfg.train.get("contact_pos_weight"),
        ).to(device)
    else:
        criterion = CombinedLoss(cfg.train.class_weights, cfg.train.ce_weight,
                                 cfg.train.dice_weight).to(device)
    aux_suffix = "".join(f" + {n}" for n in getattr(criterion, "aux_targets", ()))
    heads = {"flows": "flows(3) + foreground" + aux_suffix,
             "foreground_aux": "foreground" + aux_suffix,
             "binary": "foreground",
             "three_class": "background + interior + boundary",
             "three_class_aux": "background + interior + boundary" + aux_suffix}[mode]
    print(f"target: {mode}, {cfg.model.num_classes} output channels [{heads}]")
    optimiser = torch.optim.SGD(model.parameters(), lr=cfg.train.lr,
                                momentum=cfg.train.momentum, nesterov=True,
                                weight_decay=cfg.train.weight_decay)

    start_epoch, best_ap = 0, -1.0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device,
                                weights_only=False)   # our own checkpoint; older ones hold Config
        model.load_state_dict(checkpoint["model"])
        optimiser.load_state_dict(checkpoint["optimiser"])
        start_epoch = checkpoint["epoch"] + 1
        best_ap = checkpoint.get("best_ap", -1.0)
        print(f"resumed from {args.resume} at epoch {start_epoch}")

    log_path = run_dir / "log.jsonl"
    for epoch in range(start_epoch, cfg.train.epochs):
        lr = poly_lr(optimiser, epoch, cfg.train.epochs, cfg.train.lr)
        started = time.time()
        loss = train_one_epoch(model, loader, criterion, optimiser,
                               device, cfg.train.amp,
                               epoch=epoch, total_epochs=cfg.train.epochs)
        record = {"epoch": epoch, "lr": lr, "loss": loss,
                  "seconds": round(time.time() - started, 1)}

        is_last = epoch == cfg.train.epochs - 1
        if (epoch + 1) % cfg.train.val_every == 0 or is_last:
            val_started = time.time()
            summary = validate(model, cfg.data.cache_dir, val_stems, cfg, device)
            record["val_seconds"] = round(time.time() - val_started, 1)
            record.update({k: v for k, v in summary.items() if k != "per_volume"})
            record["per_volume"] = summary["per_volume"]
            if summary["mean_ap"] > best_ap:
                best_ap = summary["mean_ap"]
                torch.save({"model": model.state_dict(), "config": plain(cfg),
                            "epoch": epoch, "best_ap": best_ap,
                            "fold": args.fold},
                           run_dir / "best.pt")
            if "dice_boundary" in summary:
                dice = (f"dice_int {summary['dice_interior']:.4f} "
                        f"dice_bnd {summary['dice_boundary']:.4f}")
            else:
                dice = f"dice_fg {summary['dice_interior']:.4f}"
            print(f"epoch {epoch:4d} loss {loss:.4f} lr {lr:.5f} "
                  f"mAP {summary['mean_ap']:.4f} AP50 {summary['ap'][0.5]:.4f} "
                  f"{dice} "
                  f"({record['seconds']}s train + {record['val_seconds']}s val)")
        else:
            print(f"epoch {epoch:4d} loss {loss:.4f} lr {lr:.5f} ({record['seconds']}s)")

        with log_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")

        torch.save({"model": model.state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "config": plain(cfg), "epoch": epoch, "best_ap": best_ap,
                    "fold": args.fold},
                   run_dir / "last.pt")

    print(f"done. best mean AP {best_ap:.4f} -> {run_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
