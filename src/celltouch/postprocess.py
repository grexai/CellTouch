"""Turn 3-class probabilities into instance labels with a seeded watershed.

The network separates touching nuclei by painting a boundary shell between
them. Connected components of the *interior* class therefore give one seed per
nucleus, and flooding those seeds over the boundary probability - constrained
to the foreground - recovers the shell voxels that were cut away.

The failure mode this module has to defend against is the thin crescent: where
a neighbour's shell clips one side of a nucleus, the interior probability dips
and leaves a sliver that is disconnected from the nucleus core. Thresholding
alone promotes that sliver to its own seed, and the watershed then grows it
into a crescent wrapped around the real object. A sliver is not necessarily
*small* - it can be long - so a voxel-count filter does not catch it. What
distinguishes it is *thickness*, which is why seeds and final instances are
both filtered on their internal distance transform rather than their volume.
"""

import edt
import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed

from .voxel_size import resolve as resolve_anisotropy


def _anisotropy(z_anisotropy):
    """Distance-transform scaling: z counts more because slices are coarser."""
    return (float(z_anisotropy), 1.0, 1.0)


def label_thickness(labels, z_anisotropy):
    """Per-label maximum internal radius, in xy voxel units.

    ``edt.edt`` is multi-label aware, so each voxel measures the distance to
    the edge of its own label without bleeding into a neighbour.
    """
    n_labels = int(labels.max())
    if n_labels == 0:
        return np.zeros(1, dtype=np.float32), None
    distance = edt.edt(labels.astype(np.uint32), anisotropy=_anisotropy(z_anisotropy),
                       black_border=False, order="C", parallel=8)
    thickness = ndimage.maximum(distance, labels,
                                index=np.arange(1, n_labels + 1))
    return np.asarray(thickness, dtype=np.float32), distance


def drop_thin_seeds(seeds, min_radius, min_voxels, z_anisotropy):
    """Remove seeds that are too thin or too small to be a nucleus core."""
    if seeds.max() == 0:
        return seeds
    counts = np.bincount(seeds.ravel())
    thickness, _ = label_thickness(seeds, z_anisotropy)

    keep = np.zeros(len(counts), dtype=bool)
    keep[1:] = (counts[1:] >= min_voxels) & (thickness >= min_radius)
    seeds = np.where(keep[seeds], seeds, 0)
    relabelled, _ = ndimage.label(seeds > 0)
    return relabelled


def merge_thin_instances(labels, min_radius, z_anisotropy):
    """Absorb crescent-shaped instances into the neighbour they wrap around.

    Deleting them instead would punch a hole in the object, and the shell
    voxels genuinely belong to the nucleus next to them - so they are merged
    into whichever neighbour they share the most surface with.
    """
    n_labels = int(labels.max())
    if n_labels == 0:
        return labels

    thickness, _ = label_thickness(labels, z_anisotropy)
    thin = np.nonzero(thickness < min_radius)[0] + 1
    if not len(thin):
        return labels

    boxes = ndimage.find_objects(labels)
    # Thinnest first, so a sliver never becomes the merge target of another.
    for label in thin[np.argsort(thickness[thin - 1])]:
        box = boxes[label - 1]
        if box is None:
            continue
        padded = tuple(slice(max(s.start - 1, 0), min(s.stop + 1, size))
                       for s, size in zip(box, labels.shape))
        local = labels[padded]
        mask = local == label
        if not mask.any():
            continue

        # One dilation reaches every voxel that touches this instance.
        border = ndimage.binary_dilation(mask) & ~mask
        neighbours = local[border]
        neighbours = neighbours[neighbours > 0]
        if not len(neighbours):
            continue
        counts = np.bincount(neighbours)
        target = int(counts.argmax())
        if target == label or target == 0:
            continue
        local[mask] = target
        labels[padded] = local

    return labels


def merge_enclosed_instances(labels, min_enclosure=0.9, max_size_ratio=0.5):
    """Absorb instances that sit *inside* another instance.

    A nucleus whose interior probability is broken by a spurious internal
    boundary yields two seeds, and the watershed turns the inner one into a
    separate object nested in the outer one - biologically impossible for
    nuclei. The test is topological, not geometric: measure what fraction of an
    object's surface touches one single neighbour. A genuine neighbour shares
    part of its surface; an enclosed object shares nearly all of it.

    ``max_size_ratio`` keeps two legitimately adjacent nuclei of similar size
    from being fused when one happens to be walled in by the other.
    """
    n_labels = int(labels.max())
    if n_labels == 0:
        return labels

    counts = np.bincount(labels.ravel(), minlength=n_labels + 1)
    boxes = ndimage.find_objects(labels)
    merged = 0

    # Smallest first: an enclosed object is absorbed before it can itself
    # become the merge target of something else.
    for label in np.argsort(counts[1:]) + 1:
        box = boxes[label - 1]
        if box is None or counts[label] == 0:
            continue
        padded = tuple(slice(max(s.start - 1, 0), min(s.stop + 1, size))
                       for s, size in zip(box, labels.shape))
        local = labels[padded]
        mask = local == label
        if not mask.any():
            continue

        border = ndimage.binary_dilation(mask) & ~mask
        neighbours = local[border]
        if not neighbours.size:
            continue

        touching = np.bincount(neighbours, minlength=n_labels + 1)
        touching[label] = 0
        target = int(touching[1:].argmax()) + 1 if n_labels else 0
        if target == 0 or touching[target] == 0:
            continue

        enclosure = touching[target] / neighbours.size
        if enclosure >= min_enclosure and counts[label] <= max_size_ratio * counts[target]:
            local[mask] = target
            labels[padded] = local
            counts[target] += counts[label]
            counts[label] = 0
            merged += 1

    if merged:
        print(f"    merged {merged} enclosed instance(s)")
    return labels


def instances_from_probabilities(probabilities, seed_threshold=0.5,
                                 foreground_threshold=0.5, min_seed_voxels=10,
                                 min_instance_voxels=50, smooth_sigma=(0.0, 0.0, 0.0),
                                 min_seed_radius=0.0, min_instance_radius=0.0,
                                 z_anisotropy=2.0):
    """(3, Z, Y, X) probabilities -> (Z, Y, X) uint16 instance labels.

    Channel order is background / interior / boundary, matching the target
    built in :mod:`celltouch.preprocess`.
    """
    interior = np.asarray(probabilities[1], dtype=np.float32)
    boundary = np.asarray(probabilities[2], dtype=np.float32)

    if any(s > 0 for s in smooth_sigma):
        # Smoothing before thresholding is what stops one noisy voxel plane
        # from pinching a seed in two.
        interior = ndimage.gaussian_filter(interior, smooth_sigma)
        boundary = ndimage.gaussian_filter(boundary, smooth_sigma)

    foreground = interior + boundary

    seeds, _ = ndimage.label(interior >= seed_threshold)
    seeds = drop_thin_seeds(seeds, min_seed_radius, min_seed_voxels, z_anisotropy)

    mask = foreground >= foreground_threshold
    # Flood uphill on the boundary probability: the shell between two nuclei is
    # the last thing each seed reaches, so the split lands on it.
    labels = watershed(boundary, markers=seeds, mask=mask)

    if min_instance_radius > 0:
        labels = merge_thin_instances(labels, min_instance_radius, z_anisotropy)
    return remove_small_instances(labels, min_instance_voxels)


def remove_small_instances(labels, min_voxels):
    """Drop tiny objects and renumber what is left from 1."""
    if labels.max() == 0:
        return labels.astype(np.uint16)
    counts = np.bincount(labels.ravel())
    keep = np.nonzero(counts >= min_voxels)[0]
    keep = keep[keep > 0]
    lut = np.zeros(len(counts), dtype=np.uint16)
    lut[keep] = np.arange(1, len(keep) + 1, dtype=np.uint16)
    return lut[labels]


def instances_from_foreground(probabilities, foreground_threshold=0.5,
                              min_instance_voxels=50, min_instance_radius=0.0,
                              smooth_sigma=(0.0, 0.0, 0.0), z_anisotropy=2.0):
    """(1, Z, Y, X) foreground probability -> connected-component instances.

    The baseline decoder for a plain binary head, and the one that makes the
    merging problem measurable: a foreground mask carries no signal on the
    surface between two touching nuclei, so every touching pair is a single
    connected component. Nothing here can recover the split - that failure IS
    the measurement, which is why there is no seeding or flooding step to tune.

    Thresholded at ``foreground_threshold`` on the sigmoid probability, so the
    same knob means the same thing as it does for the other decoders.
    """
    foreground = np.asarray(probabilities[0], dtype=np.float32)
    if any(s > 0 for s in smooth_sigma):
        foreground = ndimage.gaussian_filter(foreground, smooth_sigma)

    labels, _ = ndimage.label(foreground >= foreground_threshold)
    if min_instance_radius > 0:
        labels = merge_thin_instances(labels, min_instance_radius, z_anisotropy)
    return remove_small_instances(labels, min_instance_voxels)


def instances_from_foreground_config(probabilities, cfg, stem=None):
    post = cfg.postprocess
    method = post.get("method", "components")
    if method != "components":
        raise ValueError(
            f"postprocess.method {method!r} is not available for a binary "
            f"target: a foreground mask supports only 'components'. Seeded "
            f"flooding needs the 'distance' aux channel, which rides on the "
            f"flow head (see celltouch.flows.AUX_ORDER).")
    return instances_from_foreground(
        probabilities,
        foreground_threshold=post.foreground_threshold,
        min_instance_voxels=post.min_instance_voxels,
        min_instance_radius=post.get("min_instance_radius", 0.0),
        smooth_sigma=post.get("smooth_sigma", (0.0, 0.0, 0.0)),
        z_anisotropy=resolve_anisotropy(stem, cfg, "postprocess"),
    )


def instances_from_config(probabilities, cfg, stem=None):
    post = cfg.postprocess
    return instances_from_probabilities(
        probabilities,
        seed_threshold=post.seed_threshold,
        foreground_threshold=post.foreground_threshold,
        min_seed_voxels=post.min_seed_voxels,
        min_instance_voxels=post.min_instance_voxels,
        smooth_sigma=post.get("smooth_sigma", (0.0, 0.0, 0.0)),
        min_seed_radius=post.get("min_seed_radius", 0.0),
        min_instance_radius=post.get("min_instance_radius", 0.0),
        z_anisotropy=resolve_anisotropy(stem, cfg, "postprocess"),
    )
