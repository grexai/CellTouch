"""Patch sampling over the preprocessed cache.

Volumes stay on disk as .npy and are opened with ``mmap_mode='r'`` inside each
worker, so a 150x2048x2048 stack costs no RAM and only the sampled patch is
read. Foreground is 1-13% of voxels, so a fraction of every batch is forced to
be centred on an interior voxel; purely random patches would mostly be empty.
"""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .flows import aux_layout, contact_suffix, flow_cache_key


class VolumeStore:
    """Lazily memory-maps the cached arrays for one volume."""

    def __init__(self, cache_dir, stem, flow_method=None,
                 contact_footprint=(3, 3, 3)):
        self.cache_dir = Path(cache_dir)
        self.stem = stem
        self.flow_method = flow_method
        self.contact_suffix = contact_suffix(contact_footprint)
        self.meta = json.loads((self.cache_dir / f"{stem}.json").read_text())
        self.shape = tuple(self.meta["shape"])
        self._image = self._target = self._instances = self._fg = None
        self._flows = self._distance = self._separation = None
        self._contact = None

    def _open(self, suffix):
        return np.load(self.cache_dir / f"{self.stem}_{suffix}.npy", mmap_mode="r")

    @property
    def image(self):
        if self._image is None:
            self._image = self._open("img")
        return self._image

    @property
    def target(self):
        if self._target is None:
            self._target = self._open("tgt")
        return self._target

    @property
    def instances(self):
        if self._instances is None:
            self._instances = self._open("inst")
        return self._instances

    @property
    def fg_coords(self):
        if self._fg is None:
            self._fg = self._open("fg")
        return self._fg

    @property
    def flows(self):
        if self._flows is None:
            if self.flow_method is None:
                raise ValueError(f"{self.stem}: flows requested without a flow_method")
            self._flows = self._open(f"flow_{flow_cache_key(self.flow_method)}")
        return self._flows

    @property
    def contact(self):
        if self._contact is None:
            path = self.cache_dir / f"{self.stem}_{self.contact_suffix}.npy"
            if not path.exists():
                raise FileNotFoundError(
                    f"{self.stem}: no {path.name}; re-run celltouch.preprocess with "
                    f"preprocess.aux_targets including 'contact'")
            self._contact = self._open(self.contact_suffix)
        return self._contact

    @property
    def separation(self):
        if self._separation is None:
            path = self.cache_dir / f"{self.stem}_sep.npy"
            if not path.exists():
                raise FileNotFoundError(
                    f"{self.stem}: no {path.name}; re-run celltouch.preprocess with "
                    f"preprocess.aux_targets including 'separation'")
            self._separation = self._open("sep")
        return self._separation

    @property
    def distance(self):
        if self._distance is None:
            path = self.cache_dir / f"{self.stem}_dist.npy"
            if not path.exists():
                raise FileNotFoundError(
                    f"{self.stem}: no {path.name}; re-run celltouch.preprocess with "
                    f"preprocess.aux_targets including 'distance'")
            self._distance = self._open("dist")
        return self._distance


def load_stores(cache_dir, stems, flow_method=None, contact_footprint=(3, 3, 3)):
    return [VolumeStore(cache_dir, stem, flow_method=flow_method,
                        contact_footprint=contact_footprint) for stem in stems]


def densest_crop(instances, crop):
    """Crop centred on the densest foreground region, clamped to the volume."""
    foreground = instances > 0
    z = int(np.argmax(foreground.sum(axis=(1, 2))))
    ys, xs = np.nonzero(foreground[z])
    cy = int(ys.mean()) if len(ys) else instances.shape[1] // 2
    cx = int(xs.mean()) if len(xs) else instances.shape[2] // 2

    extents = []
    for centre, size, limit in zip((z, cy, cx), crop, instances.shape):
        size = min(size, limit)
        start = int(np.clip(centre - size // 2, 0, limit - size))
        extents.append(slice(start, start + size))
    return tuple(extents)


def _patch_origin(shape, patch_size, centre, rng):
    """Top-left-front corner of a patch, clamped inside the volume.

    Volumes smaller than the patch along an axis get origin 0 and are padded
    later; ``fair_charm_crop`` is only 13 slices deep, shallower than any
    sensible patch.
    """
    origin = []
    for axis, size in enumerate(patch_size):
        extent = shape[axis]
        if extent <= size:
            origin.append(0)
            continue
        if centre is None:
            origin.append(int(rng.integers(0, extent - size + 1)))
        else:
            lo = int(np.clip(centre[axis] - size // 2, 0, extent - size))
            origin.append(lo)
    return origin


def _crop_and_pad(array, origin, patch_size, pad_value):
    """Crop a patch, zero/constant padding where the volume runs out."""
    slices = tuple(slice(o, min(o + s, array.shape[a]))
                   for a, (o, s) in enumerate(zip(origin, patch_size)))
    patch = np.asarray(array[slices])
    pad = [(0, s - patch.shape[a]) for a, s in enumerate(patch_size)]
    if any(after for _, after in pad):
        patch = np.pad(patch, pad, mode="constant", constant_values=pad_value)
    return patch


def augment_with_flows(image, flows, scalars, rng):
    """Flips and in-plane rotations that also rotate the flow *vectors*.

    Geometry alone is not enough here: mirroring z has to negate the z
    component of every vector, and a 90-degree turn in the plane has to mix the
    y and x components. Getting this wrong trains the network on a field that
    points the wrong way, which no amount of tuning recovers.

    ``scalars`` is the list of per-voxel scalar targets that ride along with
    the same geometry (foreground, and any aux target such as the distance
    field or boundary shell). They are scalars, not vectors, so they only need
    the transform - never the sign flip the flow components take.

    ``flows`` may be None, for a foreground-only head whose auxiliary channels
    are all scalars. The geometry applied to the scalars is identical either
    way, so a run with and without flows sees the same augmented patches.
    """
    scalars = list(scalars)
    for axis in range(3):
        if rng.random() < 0.5:
            image = np.flip(image, axis)
            scalars = [np.flip(s, axis) for s in scalars]
            if flows is not None:
                flows = np.flip(flows, axis + 1)   # +1: axis 0 is the component
                flows[axis] = -flows[axis]

    if image.shape[1] == image.shape[2]:
        k = int(rng.integers(0, 4))
        if k:
            image = np.rot90(image, k, axes=(1, 2))
            scalars = [np.rot90(s, k, axes=(1, 2)) for s in scalars]
            if flows is not None:
                flows = np.rot90(flows, k, axes=(2, 3))
                for _ in range(k):
                    # np.rot90 on axes (y, x) sends (vy, vx) -> (-vx, vy).
                    flow_y, flow_x = flows[1].copy(), flows[2].copy()
                    flows[1], flows[2] = -flow_x, flow_y

    image = np.ascontiguousarray(image, dtype=np.float32)
    if flows is not None:
        flows = np.ascontiguousarray(flows, dtype=np.float32)
    scalars = [np.ascontiguousarray(s) for s in scalars]

    image = _intensity_jitter(image, rng)
    return image, flows, scalars


def _intensity_jitter(image, rng):
    """Brightness, contrast, noise and gamma - geometry-free, so shared."""
    if rng.random() < 0.3:
        image = image * rng.uniform(0.75, 1.25) + rng.uniform(-0.25, 0.25)
    if rng.random() < 0.2:
        image = image + rng.normal(0.0, rng.uniform(0.0, 0.15), image.shape)
    if rng.random() < 0.2:
        lo, hi = image.min(), image.max()
        if hi > lo:
            scaled = (image - lo) / (hi - lo)
            image = scaled ** rng.uniform(0.7, 1.5) * (hi - lo) + lo
    return image.astype(np.float32)


def augment(image, target, rng):
    """Flips, in-plane 90-degree rotations and intensity jitter.

    Rotation is xy only: the z axis has a different physical spacing, so
    rotating it into the plane would produce volumes the model never sees.
    """
    for axis in range(3):
        if rng.random() < 0.5:
            image = np.flip(image, axis)
            target = np.flip(target, axis)

    if image.shape[1] == image.shape[2]:
        k = int(rng.integers(0, 4))
        if k:
            image = np.rot90(image, k, axes=(1, 2))
            target = np.rot90(target, k, axes=(1, 2))

    image = np.ascontiguousarray(image, dtype=np.float32)
    target = np.ascontiguousarray(target)

    if rng.random() < 0.3:                                  # brightness / contrast
        image = image * rng.uniform(0.75, 1.25) + rng.uniform(-0.25, 0.25)
    if rng.random() < 0.2:                                  # additive noise
        image = image + rng.normal(0.0, rng.uniform(0.0, 0.15), image.shape)
    if rng.random() < 0.2:                                  # gamma on a 0-1 rescale
        lo, hi = image.min(), image.max()
        if hi > lo:
            scaled = (image - lo) / (hi - lo)
            image = scaled ** rng.uniform(0.7, 1.5) * (hi - lo) + lo
    return image.astype(np.float32), target


class PatchDataset(Dataset):
    """Yields (1, Z, Y, X) float32 patches plus the target for ``target_mode``.

    ``three_class``  (Z, Y, X) int64 class labels
    ``binary``       (1, Z, Y, X) float32 foreground mask
    ``flows``        (3, Z, Y, X) float32 vectors, then one (Z, Y, X) float32
                     scalar per head: foreground first, then ``aux_targets``
    """

    def __init__(self, cache_dir, stems, patch_size, iters_per_epoch,
                 oversample_foreground=0.5, augment_data=True, seed=0,
                 target_mode="three_class", flow_method=None, aux_targets=(),
                 contact_footprint=(3, 3, 3)):
        self.stores = load_stores(cache_dir, stems, flow_method=flow_method,
                                  contact_footprint=contact_footprint)
        if not self.stores:
            raise ValueError("PatchDataset got no volumes")
        self.patch_size = tuple(patch_size)
        self.iters_per_epoch = iters_per_epoch
        self.oversample_foreground = oversample_foreground
        self.augment_data = augment_data
        self.seed = seed
        self.target_mode = target_mode
        # Kept in AUX_ORDER so the tensors this yields line up with the output
        # channels the loss slices, whatever order the config listed them in.
        self.aux_targets = [name for name, _ in aux_layout(aux_targets)]
        self._rng = None

        # Sample volumes proportional to sqrt(voxels): plain uniform ignores the
        # 2048^2 stacks, plain volume-weighted starves the small ones.
        sizes = np.array([np.prod(s.shape) for s in self.stores], dtype=np.float64)
        self.volume_probs = np.sqrt(sizes) / np.sqrt(sizes).sum()

    @property
    def rng(self):
        """One long-lived generator per worker.

        Seeding per (epoch, index) instead would repeat the same patches every
        epoch: with persistent_workers the worker processes never see an
        updated epoch counter, they hold a copy of this object from startup.
        """
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            self._rng = np.random.default_rng([self.seed, 0 if info is None else info.id])
        return self._rng

    def __len__(self):
        return self.iters_per_epoch

    def _aux_crop(self, name, store, origin, classes):
        """One auxiliary target, cropped to the patch. Shared by every head."""
        if name == "boundary":
            return (classes == 2).astype(np.float32)
        if name == "distance":
            return _crop_and_pad(store.distance, origin, self.patch_size,
                                 0.0).astype(np.float32)
        if name == "contact":
            return _crop_and_pad(store.contact, origin, self.patch_size,
                                 0).astype(np.float32)
        if name == "separation":
            # pad with the cap: outside the volume is "far from any contact",
            # which is what a padded region represents
            return _crop_and_pad(store.separation, origin, self.patch_size,
                                 float(np.asarray(store.separation).max())
                                 ).astype(np.float32)
        raise ValueError(f"no crop defined for aux target {name!r}")

    def __getitem__(self, index):
        rng = self.rng
        store = self.stores[rng.choice(len(self.stores), p=self.volume_probs)]

        centre = None
        if rng.random() < self.oversample_foreground and len(store.fg_coords):
            centre = store.fg_coords[rng.integers(len(store.fg_coords))]

        origin = _patch_origin(store.shape, self.patch_size, centre, rng)
        image = _crop_and_pad(store.image, origin, self.patch_size, 0.0).astype(np.float32)

        if self.target_mode == "three_class_aux":
            # The class map rides through augmentation as a float scalar and is
            # cast back afterwards: flips and 90-degree rotations are exact on
            # integers, so this costs nothing and reuses the tested geometry
            # path instead of a second one that could drift from it.
            classes = _crop_and_pad(store.target, origin, self.patch_size, 0)
            scalars = [classes.astype(np.float32)]
            for name in self.aux_targets:
                scalars.append(self._aux_crop(name, store, origin, classes))
            if self.augment_data:
                image, _, scalars = augment_with_flows(image, None, scalars, rng)
            return (np.ascontiguousarray(image[None]),
                    np.ascontiguousarray(scalars[0]).astype(np.int64),
                    *[np.ascontiguousarray(s).astype(np.float32)
                      for s in scalars[1:]])

        if self.target_mode in ("flows", "foreground_aux"):
            flows = np.stack([
                _crop_and_pad(store.flows[c], origin, self.patch_size, 0.0)
                for c in range(3)]).astype(np.float32) \
                if self.target_mode == "flows" else None
            # One crop of the 3-class target serves both channels: >0 is the
            # foreground mask, ==2 the boundary shell that sits between
            # touching nuclei.
            classes = _crop_and_pad(store.target, origin, self.patch_size, 0)
            scalars = [(classes > 0).astype(np.float32)]
            for name in self.aux_targets:
                scalars.append(self._aux_crop(name, store, origin, classes))
            if self.augment_data:
                image, flows, scalars = augment_with_flows(
                    image, flows, scalars, rng)
            scalars = [np.ascontiguousarray(s).astype(np.float32) for s in scalars]
            if flows is None:                    # foreground-only head
                return (np.ascontiguousarray(image[None]), *scalars)
            return (np.ascontiguousarray(image[None]),
                    np.ascontiguousarray(flows), *scalars)

        target = _crop_and_pad(store.target, origin, self.patch_size, 0)
        if self.augment_data:
            image, target = augment(image, target, rng)

        if self.target_mode == "binary":
            # Foreground is every non-zero class of the 3-class target, which
            # is exactly (instances > 0) - the same mask the flow head
            # supervises on its foreground channel. So this arm differs from
            # the others in what it predicts, never in what counts as an
            # object. Binarised after augmentation: flips and rotations are
            # label-preserving, and thresholding first would only cost a pass.
            return (np.ascontiguousarray(image[None]),
                    np.ascontiguousarray(target[None] > 0).astype(np.float32))

        return (np.ascontiguousarray(image[None]),
                np.ascontiguousarray(target).astype(np.int64))
