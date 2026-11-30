"""Segment a 3D image with a trained CellTouch model.

    from celltouch import CellTouch
    model = CellTouch.from_pretrained("general", device="cuda:0")
    labels = model.segment(image, voxel_size=(2.0, 0.144, 0.144))      # (z, y, x) in um

Two kinds of model, which differ only in the grid they run on:

  general   trained on isotropic grids on which a nucleus spans ~24 voxels. The image is resampled to
            that grid (voxel = nucleus diameter / 24, default diameter 12 um -> 0.5 um), segmented, and
            the labels are mapped back to the input grid.
  native    trained on the native anisotropic grid of light-sheet stacks (in-house models). The image is
            segmented as it is; only the z:xy ratio of the voxel size is used.

Pipeline (the settings used for every result in the paper): percentile clip and z-score per volume,
sliding-window prediction without test-time augmentation, carve decoder (foreground minus the predicted
contact surface, connected components, carved shell regrown in physical units), then objects below a
minimum size or a minimum mean foreground probability are dropped.
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

from .carve_post import post as carve_post
from .config import Config
from .decode import inference_spec, target_mode
from .flows import instances_from_contact
from .inference import predict_volume
from .model import build_model
from .preprocess import normalise

NUCLEUS_VOXELS = 24.0        # nucleus diameter in voxels on the general models' grid


@dataclass
class Settings:
    """How a checkpoint is applied. Stored in released checkpoints under "celltouch"."""
    grid: str = "general"                       # "general" (isotropic, nucleus ~24 voxels) or "native"
    clip_percentiles: tuple = (0.5, 99.5)       # p99.99 for sparse volumes (paper: BlastoSPIM, Z-step stacks)
    invert: bool = False                        # dark nuclei on a bright background (paper: NucMM micro-CT)
    tile_step: float = 0.5                      # window step as a fraction of the patch
    foreground_threshold: float = 0.5
    contact_threshold: float = 0.5
    smooth_sigma: tuple = (0.0, 0.0, 0.0)       # Gaussian on the contact map before carving
    min_voxels: int = 0                         # on the grid the model runs on
    min_frac: float = 0.0                       # native grids: min size as a fraction of the median object
    min_conf: float = 0.8                       # min mean foreground probability of an object
    smooth_um: float = 0.0                      # output masks: Gaussian per nucleus, in um (0 = off, as in the paper)
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d):
        known = {k: v for k, v in (d or {}).items() if k in cls.__dataclass_fields__}
        for k in ("clip_percentiles", "smooth_sigma"):
            if k in known:
                known[k] = tuple(known[k])
        return cls(**known)


def to_shape(labels, shape):
    """Nearest-neighbour map of a label volume onto another grid of the same physical extent."""
    idx = [np.minimum(((np.arange(n) + 0.5) * m / n).astype(np.int64), m - 1)
           for n, m in zip(shape, labels.shape)]
    return labels[np.ix_(*idx)]


class CellTouch:
    def __init__(self, model, cfg, settings, device="cpu"):
        self.model, self.cfg, self.settings, self.device = model, cfg, settings, device
        self.mode = target_mode(cfg)
        if self.mode != "flows" or "contact" not in (cfg.preprocess.get("aux_targets") or ()):
            raise ValueError(f"not a CellTouch checkpoint (target {self.mode!r}, "
                             f"aux {cfg.preprocess.get('aux_targets')}); expected flows + contact")

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_checkpoint(cls, path, device=None, **overrides):
        """A checkpoint written by ``celltouch train`` or a released one (``celltouch.weights``).
        Keyword arguments override the stored Settings, e.g. min_conf=0.5."""
        device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        cfg = Config(ck["config"])
        settings = Settings.from_dict(ck.get("celltouch"))
        for k, v in overrides.items():
            if not hasattr(settings, k):
                raise TypeError(f"unknown setting {k!r}")
            setattr(settings, k, v)
        model = build_model(cfg)
        model.load_state_dict(ck["model"])
        model.to(device).eval()
        return cls(model, cfg, settings, device)

    @classmethod
    def from_pretrained(cls, name="general", fold=0, device=None, **overrides):
        """A released model by name (see ``celltouch.weights.MODELS``), downloaded once and cached."""
        from .weights import fetch
        return cls.from_checkpoint(fetch(name, fold), device=device, **overrides)

    # -------------------------------------------------------------- inference
    def model_grid(self, voxel_size, diameter=None):
        """zoom factors (z, y, x) from the input grid to the model's grid, and the z:xy ratio there."""
        vz, vy, vx = map(float, voxel_size)
        if self.settings.grid == "native":
            return (1.0, 1.0, 1.0), vz / ((vy + vx) / 2)
        target = (diameter or 12.0) / NUCLEUS_VOXELS
        return (vz / target, vy / target, vx / target), 1.0

    @torch.no_grad()
    def predict(self, image, voxel_size, diameter=None, batch_size=2, tta=False, progress=None):
        """Raw network output on the model grid: (channels, z, y, x) float32, and the z:xy ratio."""
        img = np.asarray(image, dtype=np.float32)
        if self.settings.invert:
            img = img.max() - img
        img, _ = normalise(img, self.settings.clip_percentiles)
        zoom, ratio = self.model_grid(voxel_size, diameter)
        if any(abs(z - 1) > 1e-3 for z in zoom):
            img = ndimage.zoom(img, zoom, order=1, mode="nearest")
        act, fc = inference_spec(self.cfg)
        out = predict_volume(self.model, img, self.cfg.train.patch_size, self.device,
                             num_classes=self.cfg.model.num_classes, tile_step=self.settings.tile_step,
                             mirror_tta=tta, batch_size=batch_size, activation=act, flow_channels=fc,
                             progress=progress)
        return np.asarray(out, dtype=np.float32), ratio

    def decode(self, output, ratio):
        """Instance labels on the model grid from the raw output."""
        s = self.settings
        aux = tuple(self.cfg.preprocess.get("aux_targets") or ())
        lab = instances_from_contact(
            output, aux, foreground_threshold=s.foreground_threshold, contact_threshold=s.contact_threshold,
            smooth_sigma=tuple(s.smooth_sigma), z_anisotropy=ratio,
            min_instance_voxels=self.cfg.postprocess.get("min_instance_voxels", 50))
        return carve_post(lab, output, minv=s.min_voxels, min_conf=s.min_conf, min_frac=s.min_frac)

    def segment(self, image, voxel_size, diameter=None, batch_size=2, tta=False, progress=None):
        """Instance labels (uint16 or uint32) on the input grid.

        image        (z, y, x) array, any numeric dtype
        voxel_size   (z, y, x) in um
        diameter     typical nucleus diameter in um (general models only; default 12)
        """
        image = np.asarray(image)
        if image.ndim != 3:
            raise ValueError(f"expected a (z, y, x) volume, got shape {image.shape}")
        out, ratio = self.predict(image, voxel_size, diameter, batch_size, tta, progress)
        lab = self.decode(out, ratio)
        del out
        if lab.shape != image.shape:
            lab = to_shape(lab, image.shape)
        if self.settings.smooth_um > 0:
            from .smooth import smooth_labels
            lab = smooth_labels(lab, voxel_size, self.settings.smooth_um)
        return lab.astype(np.uint16 if lab.max() < 65536 else np.uint32)

    def __repr__(self):
        return f"CellTouch({self.settings.grid}, device={self.device}, settings={asdict(self.settings)})"


def segment(image, voxel_size, model="general", diameter=None, device=None, **kw):
    """One-call convenience: ``celltouch.segment(image, (2, 0.144, 0.144))``."""
    m = (CellTouch.from_checkpoint(model, device=device) if Path(str(model)).suffix == ".pt"
         else CellTouch.from_pretrained(model, device=device))
    return m.segment(image, voxel_size, diameter=diameter, **kw)
