"""Released models: where they are downloaded from (Hugging Face Hub), and how a training run becomes one.

    celltouch export runs/flow_fg_contact_f0/last.pt general_f0.pt --preset general

A released checkpoint holds only what inference needs - the weights, the training config and the
Settings it is applied with (the decoder settings chosen on validation volumes in the paper) - so it
is a fraction of the size of a training checkpoint, which also carries the optimiser state.
"""

import hashlib
import os
import urllib.request
from dataclasses import asdict
from pathlib import Path

import torch

from .api import Settings

# Decoder settings chosen on validation volumes (paper, Methods: CellTouch inference).
PRESETS = {
    # isotropic grid, nucleus ~24 voxels; fg/contact/min size/confidence tuned on the general validation set
    "general": Settings(grid="general", tile_step=0.5, foreground_threshold=0.5, contact_threshold=0.7,
                        min_voxels=1400, min_conf=0.8),
    # native anisotropic light-sheet grid; thresholds untouched, the general model's minimum size as a
    # fraction of the median object (1400 / 7085 voxels on the training volumes)
    "native": Settings(grid="native", tile_step=0.5, foreground_threshold=0.5, contact_threshold=0.5,
                       min_frac=round(1400 / 7085, 3), min_conf=0.8),
}

# Released weights live on the Hugging Face Hub, one file per model and fold: <HF_REPO>/<name>_f<fold>.pt.
# sha256 per fold is filled in at upload (celltouch export prints it); None skips the check.
HF_REPO = "grexai/CellTouch"
HF_REVISION = "main"          # pin to a tag (e.g. "v1.0.0") at release, so a model can never change under a paper
MODELS = {
    "general": dict(preset="general", folds={
        0: "e8b472b7d6f18fff44d3f11317033a11dd77e7912ed191d66f19a0487180996a",
        1: "117e9ca1f9bb3a85a8712972fbf918a2ec3b635c071cc7a8c95e90ff3f2dfb0d",
        2: "5f9bc5aa7c10970452c7d76f27fde0ee6ab65bd884b01fb6ead2d557851b7782"}),
    "spheroid": dict(preset="native", folds={
        0: "b92713655e35acb346aa89e5f6af609a8d60f83bc09fd293adaf9b224be1eccf",
        1: "96543af47348bacc5702a300af33fc47404a27d4894cbc260fcd6cedcc6346a6",
        2: "d130e032368a730808c74ed4ae67e80e4e6023a9e78bf836a10b87eb04f93fd3"}),
}


ALIASES = {"inhouse": "spheroid"}      # the paper's name for the spheroid model


def url(name, fold):
    return f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}/{name}_f{fold}.pt"

CACHE = Path(os.environ.get("CELLTOUCH_CACHE", Path.home() / ".cache" / "celltouch"))


def portable(config):
    """The training config without the machine it ran on: data and output paths relative, no dataset groups."""
    cfg = {k: dict(v) if isinstance(v, dict) else v for k, v in config.items()}
    if "paths" in cfg:
        cfg["paths"] = {k: ("." if k == "work" else "datasets" if k == "raw_root" else v)
                        for k, v in cfg["paths"].items()}
    data = cfg.get("data", {})
    for k in ("voxel_size_file", "cache_dir", "splits_file"):
        if isinstance(data.get(k), str):
            data[k] = "data/" + Path(data[k]).name
    if "raw_root" in data:
        data["raw_root"] = "datasets"
    if "duplicate_groups" in data:
        data["duplicate_groups"] = []
    if isinstance(cfg.get("train", {}).get("output_dir"), str):
        cfg["train"]["output_dir"] = "runs"
    return cfg


def export(checkpoint, out, preset):
    """Training checkpoint -> released checkpoint (weights + config + Settings)."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    rel = dict(model=ck["model"], config=portable(ck["config"]), celltouch=asdict(PRESETS[preset]),
               source=dict(file="/".join(Path(checkpoint).parts[-2:]), epoch=ck.get("epoch")))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(rel, out)
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name, fold=0):
    """Local path of a released model, downloading it on first use."""
    name = ALIASES.get(name, name)
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; available: {sorted(MODELS)}")
    folds = MODELS[name]["folds"]
    if fold not in folds:
        raise KeyError(f"model {name!r} has folds {sorted(folds)}, not {fold}")
    digest, src = folds[fold], url(name, fold)
    path = CACHE / HF_REVISION / f"{name}_f{fold}.pt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        print(f"downloading {src} -> {path}")
        urllib.request.urlretrieve(src, tmp)
        if digest and sha256(tmp) != digest:
            tmp.unlink()
            raise RuntimeError(f"checksum mismatch for {src}")
        tmp.rename(path)
    return path
