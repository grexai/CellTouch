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
        0: "4a6b3a7a3a1e2d2612aa4c8506e1f3cb17bffa8fb912da46e3004f2f70b8c374",
        1: "4b919a492f82b1faed05b9a813139f97b9b8eb138360f0b68f51d0f297353051",
        2: "48491a1cbf91bdb6b60ea43277c0b478fc39070665e057094348445dc6755a6d"}),
    "spheroid": dict(preset="native", folds={
        0: "8c84ac891fa63c3277b035f9e1302e930462db572e63281d227b418707756d00",
        1: "2ac4720fa9900a4222af3611f940bd2d1ad60c75ae0180071ea0ec02ae4b031b",
        2: "89c6b20d70ce8c03c58645909b423e5b42f84f82b843f91899efb94fa6bea27d"}),
}


ALIASES = {"inhouse": "spheroid"}      # the paper's name for the spheroid model


def url(name, fold):
    return f"https://huggingface.co/{HF_REPO}/resolve/{HF_REVISION}/{name}_f{fold}.pt"

CACHE = Path(os.environ.get("CELLTOUCH_CACHE", Path.home() / ".cache" / "celltouch"))


def export(checkpoint, out, preset):
    """Training checkpoint -> released checkpoint (weights + config + Settings)."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    rel = dict(model=ck["model"], config=dict(ck["config"]), celltouch=asdict(PRESETS[preset]),
               source=dict(file=str(checkpoint), epoch=ck.get("epoch")))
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
