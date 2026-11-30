"""Turn the raw TIFF collection into a memory-mappable training cache.

For every volume we write, into ``cache_dir``:

``<stem>_img.npy``   float16 (Z, Y, X)  percentile-clipped, z-scored intensities
``<stem>_tgt.npy``   uint8   (Z, Y, X)  0 background / 1 interior / 2 boundary
``<stem>_inst.npy``  uint16  (Z, Y, X)  consecutively relabelled instances
``<stem>_dist.npy``  float16 (Z, Y, X)  multi-label distance field (aux target)
``<stem>.json``                        shape, stats and sampled foreground coords

The three-class target is derived from the instance labels with a multi-label
Euclidean distance transform: every voxel closer than ``boundary_width_xy`` to
the surface of *its own* instance becomes boundary. Because the stacks are
strongly anisotropic the transform is run with a z anisotropy factor so the
boundary shell stays thin in z, where there are only a few dozen slices.
"""

import argparse
import json
from pathlib import Path

import edt
import numpy as np
import tifffile
from scipy import ndimage

from .config import load_config
from .flows import (contact_field, contact_suffix, distance_field, flow_cache_key,
                    masks_to_flows, separation_field)
from .voxel_size import resolve as resolve_anisotropy

# Synology drops these metadata directories into every share.
IGNORED_NAMES = {"@eaDir"}


def list_volumes(raw_root):
    """Return (stem, image_path, mask_path) for every usable pair."""
    raw_root = Path(raw_root)
    pairs = []
    for img_path in sorted((raw_root / "images").glob("*.tif")):
        if not img_path.is_file() or img_path.name in IGNORED_NAMES:
            continue
        mask_path = raw_root / "masks" / img_path.name
        if not mask_path.is_file():
            print(f"  skipping {img_path.name}: no matching mask")
            continue
        pairs.append((img_path.stem, img_path, mask_path))
    return pairs


def normalise(image, clip_percentiles):
    """Percentile-clip then z-score. Per volume, because the collection mixes
    uint8 [0, 85] with uint16 [0, 65535] and no shared intensity scale exists."""
    lo, hi = np.percentile(image, clip_percentiles)
    if hi <= lo:  # flat volume, nothing to stretch
        hi = lo + 1.0
    clipped = np.clip(image, lo, hi).astype(np.float32)
    mean, std = clipped.mean(), clipped.std()
    normalised = (clipped - mean) / max(std, 1e-8)
    return normalised, {"clip_lo": float(lo), "clip_hi": float(hi),
                        "mean": float(mean), "std": float(std)}


def relabel_consecutive(instances, min_voxels):
    """Drop instances below ``min_voxels`` and renumber the rest from 1.

    bincount rather than unique: these arrays reach 6e8 voxels and unique
    would sort every one of them.
    """
    counts = np.bincount(instances.ravel())
    keep = np.nonzero(counts >= min_voxels)[0]
    keep = keep[keep > 0]
    if len(keep) > np.iinfo(np.uint16).max:
        raise ValueError(f"{len(keep)} instances exceeds the uint16 cache format")
    lut = np.zeros(len(counts), dtype=np.uint16)
    lut[keep] = np.arange(1, len(keep) + 1, dtype=np.uint16)
    return lut[instances], len(keep)


def three_class_target(instances, width_z, width_xy):
    """0 background, 1 instance interior, 2 instance boundary shell.

    ``edt.edt`` is multi-label aware: each voxel gets the distance to the
    nearest voxel that is *not* part of its own instance, so shells appear
    between touching nuclei as well as on the outer surface.
    """
    anisotropy = (float(width_xy) / max(width_z, 1e-6), 1.0, 1.0)
    distance = edt.edt(instances, anisotropy=anisotropy, black_border=False,
                       order="C", parallel=8)

    foreground = instances > 0
    interior = foreground & (distance > width_xy)

    # An instance thinner than the shell would erode away completely and could
    # then never be seeded by the watershed. Give each of those its single
    # most-central voxel back. Bounding boxes come from one pass over the
    # volume, so the per-instance work stays local instead of rescanning 6e8
    # voxels per starved label.
    n_labels = int(instances.max())
    if n_labels:
        interior_counts = np.bincount(instances[interior].ravel(),
                                      minlength=n_labels + 1)
        starved = np.nonzero(interior_counts[1:] == 0)[0] + 1
        if len(starved):
            boxes = ndimage.find_objects(instances)
            for label in starved:
                box = boxes[label - 1]
                if box is None:
                    continue
                local = instances[box] == label
                local_distance = np.where(local, distance[box], -1.0)
                centre = np.unravel_index(np.argmax(local_distance), local.shape)
                interior[tuple(s.start + c for s, c in zip(box, centre))] = True
            print(f"    re-seeded {len(starved)} instance(s) thinner than the "
                  f"boundary shell")

    target = np.zeros(instances.shape, dtype=np.uint8)
    target[foreground] = 2
    target[interior] = 1
    return target


def sample_foreground_coords(target, n_samples, rng):
    """Random interior voxels, used to centre foreground-biased patches."""
    coords = np.argwhere(target == 1)
    if len(coords) > n_samples:
        coords = coords[rng.choice(len(coords), n_samples, replace=False)]
    return coords.astype(np.int32)


def preprocess_volume(stem, img_path, mask_path, cache_dir, cfg, rng,
                      n_fg_samples=20000):
    image = tifffile.imread(img_path)
    instances = tifffile.imread(mask_path)
    if image.shape != instances.shape:
        raise ValueError(f"{stem}: image {image.shape} != mask {instances.shape}")
    if image.ndim != 3:
        raise ValueError(f"{stem}: expected a 3D volume, got {image.shape}")

    z_anisotropy = resolve_anisotropy(stem, cfg, "preprocess")
    image, stats = normalise(image, cfg.preprocess.clip_percentiles)
    instances, n_instances = relabel_consecutive(
        instances, cfg.preprocess.min_instance_voxels)
    target = three_class_target(instances,
                                cfg.preprocess.boundary_width_z,
                                cfg.preprocess.boundary_width_xy)

    np.save(cache_dir / f"{stem}_img.npy", image.astype(np.float16))
    np.save(cache_dir / f"{stem}_tgt.npy", target)
    np.save(cache_dir / f"{stem}_inst.npy", instances)

    flow_method = cfg.preprocess.get("flow_method")
    if flow_method:
        # Flows must be derived from whole objects, so they are computed here
        # per volume rather than per patch - a patch boundary cutting through a
        # nucleus would point its voxels at the wrong centre.
        flows = masks_to_flows(instances, method=flow_method,
                               z_anisotropy=z_anisotropy)
        np.save(cache_dir / f"{stem}_flow_{flow_cache_key(flow_method)}.npy",
                    flows.astype(np.float16))

    # Same reasoning as flows: the distance to an object's own surface is only
    # correct when the whole object is visible.
    aux = cfg.preprocess.get("aux_targets") or ()
    if "distance" in aux:
        np.save(cache_dir / f"{stem}_dist.npy",
                distance_field(instances, z_anisotropy).astype(np.float16))
    if "contact" in aux:
        # An in-plane footprint marks only contacts within a slice. At this
        # anisotropy that is a deliberate choice, not an approximation: in-plane
        # resolution is ~14x better than axial, so those are the contacts the
        # network can actually see, and they outnumber nothing - the 3D variant
        # is 97% z-interfaces, which swamp the loss with the blurriest class.
        footprint = tuple(cfg.preprocess.get("contact_footprint", (3, 3, 3)))
        np.save(cache_dir / f"{stem}_{contact_suffix(footprint)}.npy",
                contact_field(instances, z_anisotropy,
                              width_xy=cfg.preprocess.get("contact_width_xy", 3.5),
                              footprint=footprint))
    if "separation" in aux:
        np.save(cache_dir / f"{stem}_sep.npy",
                separation_field(instances, z_anisotropy,
                                 cap=cfg.preprocess.get("separation_cap", 40.0)
                                 ).astype(np.float16))

    fg_coords = sample_foreground_coords(target, n_fg_samples, rng)
    np.save(cache_dir / f"{stem}_fg.npy", fg_coords)

    meta = {
        "stem": stem,
        "shape": list(image.shape),
        "n_instances": int(n_instances),
        "n_fg_coords": int(len(fg_coords)),
        "interior_fraction": float((target == 1).mean()),
        "boundary_fraction": float((target == 2).mean()),
        "source_image": str(img_path),
        "intensity": stats,
        # Recorded because the cache is the only place this ratio survives:
        # nothing downstream can tell from the arrays alone what z spacing the
        # distance field, flows and contact shell were derived under.
        "z_anisotropy": z_anisotropy,
        "boundary_width_xy": cfg.preprocess.boundary_width_xy,
    }
    (cache_dir / f"{stem}.json").write_text(json.dumps(meta, indent=2))
    return meta


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", nargs="*", default=[], dest="overrides",
                        help="dotted config overrides, e.g. preprocess.boundary_width_xy=3")
    parser.add_argument("--force", action="store_true",
                        help="re-run volumes that are already cached")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    cache_dir = Path(cfg.data.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.data.seed)

    volumes = list_volumes(cfg.data.raw_root)
    print(f"{len(volumes)} image/mask pairs -> {cache_dir}")
    for i, (stem, img_path, mask_path) in enumerate(volumes, 1):
        if (cache_dir / f"{stem}.json").exists() and not args.force:
            # Everything else is already cached; derive the missing arrays from
            # the stored labels instead of re-reading the raw TIFF over NFS.
            z_anisotropy = resolve_anisotropy(stem, cfg, "preprocess")
            flow_method = cfg.preprocess.get("flow_method")
            flow_path = cache_dir / f"{stem}_flow_{flow_cache_key(flow_method)}.npy"
            dist_path = cache_dir / f"{stem}_dist.npy"
            want_distance = "distance" in (cfg.preprocess.get("aux_targets") or ())
            added = []
            instances = None

            if flow_method and not flow_path.exists():
                instances = np.load(cache_dir / f"{stem}_inst.npy")
                flows = masks_to_flows(instances, method=flow_method,
                                       z_anisotropy=z_anisotropy)
                np.save(flow_path, flows.astype(np.float16))
                added.append(f"{flow_method} flows")
            if want_distance and not dist_path.exists():
                if instances is None:
                    instances = np.load(cache_dir / f"{stem}_inst.npy")
                np.save(dist_path,
                        distance_field(instances, z_anisotropy).astype(np.float16))
                added.append("distance")

            if added:
                print(f"[{i}/{len(volumes)}] {stem}: added {', '.join(added)} "
                      f"{tuple(instances.shape)}")
            else:
                print(f"[{i}/{len(volumes)}] {stem}: cached, skipping")
            continue
        meta = preprocess_volume(stem, img_path, mask_path, cache_dir, cfg, rng)
        print(f"[{i}/{len(volumes)}] {stem}: shape={tuple(meta['shape'])} "
              f"instances={meta['n_instances']} "
              f"interior={meta['interior_fraction']:.3%} "
              f"boundary={meta['boundary_fraction']:.3%}")


if __name__ == "__main__":
    main()
