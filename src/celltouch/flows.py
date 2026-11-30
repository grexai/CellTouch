"""Instance masks <-> 3D flow fields, for a Cellpose/Omnipose-style head.

Two flow definitions are provided, both producing a genuine 3-component vector
field over the volume (not 2D flows stitched from orthogonal slices):

``eikonal``   Omnipose's formulation. The normalised gradient of the distance
              field, which points from every voxel toward its instance's medial
              axis. For a distance-to-boundary field the eikonal solution *is*
              the Euclidean distance transform, so this costs one global,
              multi-label ``edt`` pass instead of a per-object solve.

``diffusion`` Cellpose's formulation. Heat is injected at each instance's centre
              and diffused inside the mask; flows are the gradient of log(1+T),
              so every voxel points back toward that single centre. Handles
              concave shapes that a straight centre-direction field would get
              wrong, but needs an iterative solve per object.

For blobby nuclei the two nearly coincide - the medial axis of an ellipsoid is
almost a point. The difference shows on elongated or bent objects.

Recovering instances inverts the field: every foreground voxel is advected
along the flow, and voxels that pile up in the same sink belong to the same
object.
"""

import edt
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.special import expit

from .voxel_size import resolve as resolve_anisotropy


# Output-channel layout of the flow head. Channels 0-2 are the flow vector and
# channel 3 the foreground logit; anything in preprocess.aux_targets is
# appended after those, in THIS order regardless of how the config lists them,
# so a checkpoint's channel meaning is fixed by its aux_targets set alone.
AUX_ORDER = ("distance", "boundary", "separation", "contact")
FLOW_CHANNELS = 3
FOREGROUND_CHANNEL = 3


def aux_layout(aux_targets, flow_channels=FLOW_CHANNELS, first=None):
    """Normalise a config's aux_targets into (name, channel_index) pairs.

    ``flow_channels`` is 3 for a flow head, where the vectors occupy 0-2 and
    foreground sits at 3, and 0 for a foreground-only head, where foreground is
    channel 0 and the auxiliary channels start at 1. Defaulting to 3 keeps
    every checkpoint trained before the foreground-only head existed decoding
    exactly as it did.
    """
    requested = set(aux_targets or ())
    unknown = requested - set(AUX_ORDER)
    if unknown:
        raise ValueError(f"unknown aux_targets {sorted(unknown)}; "
                         f"expected a subset of {list(AUX_ORDER)}")
    ordered = [name for name in AUX_ORDER if name in requested]
    # `first` states the aux start channel outright, for heads whose prefix is
    # not "vectors + foreground": a three-class head occupies 0-2 with a softmax
    # and its aux begin at 3, which no flow_channels value expresses honestly.
    base = flow_channels + 1 if first is None else first
    return [(name, base + i) for i, name in enumerate(ordered)]


def expected_num_classes(aux_targets, flow_channels=FLOW_CHANNELS, first=None):
    """How many output channels this head needs for this aux set."""
    base = flow_channels + 1 if first is None else first
    return base + len(aux_layout(aux_targets, flow_channels, first))


def _anisotropy(z_anisotropy):
    return (float(z_anisotropy), 1.0, 1.0)


def _normalise(vectors, epsilon=1e-8):
    """Scale each vector to unit length, leaving zero vectors at zero."""
    magnitude = np.sqrt((vectors ** 2).sum(axis=0))
    scale = np.where(magnitude > epsilon, 1.0 / np.maximum(magnitude, epsilon), 0.0)
    return vectors * scale


def distance_field(instances, z_anisotropy=2.0):
    """Multi-label Euclidean distance to each voxel's own instance boundary.

    Zero in background and, crucially, near-zero in the neck between two
    touching nuclei - ``edt`` measures every voxel against the edge of *its
    own* instance, so a shared surface is a boundary for both. That dip is the
    signal a binary foreground mask cannot express: two touching objects
    saturate one blob, but their distance fields stay separated by a valley.

    Returned in the same physical units the flows are built from (z counts
    ``z_anisotropy`` times an xy step).
    """
    return edt.edt(instances.astype(np.uint32),
                   anisotropy=_anisotropy(z_anisotropy),
                   black_border=False, order="C", parallel=8)


def interface_mask(instances, footprint=(3, 3, 3)):
    """Voxels where two different instances meet.

    A window holding two distinct non-zero labels straddles a contact.

    The footprint must span z. An in-plane (1, 3, 3) window cannot see two
    objects stacked in depth, and on this collection that missed 97% of the
    contacts (6k voxels and 72 of 186 nuclei, against 198k and 144 with a
    (3, 3, 3) window). The tempting argument for staying in-plane - that a
    ~14x coarser z step puts neighbouring slices far apart physically, so
    objects "cannot" touch across one - is wrong: two nuclei stacked in depth
    share a real face, and the physical gap between slices does not remove it.
    """
    labels = instances.astype(np.int32)
    # size= rather than footprint=: identical for an all-ones window, and it
    # lets scipy use separable passes. Measured no faster here (both ~40s on a
    # 5e8-voxel stack) - the cost in this function is the rank filters
    # themselves, not the footprint form.
    size = tuple(footprint)
    largest = ndimage.maximum_filter(labels, size=size)
    # minimum over non-zero labels only, so object-next-to-background is not a contact
    hidden = np.where(labels > 0, labels, np.iinfo(np.int32).max)
    smallest = ndimage.minimum_filter(hidden, size=size)
    return (labels > 0) & (largest != smallest)


def separation_field(instances, z_anisotropy=2.0, cap=40.0, footprint=(3, 3, 3)):
    """Distance from every voxel to the nearest place two instances touch.

    Zero exactly at a contact and rising smoothly into each object's interior,
    which is the signal that decides whether a touching pair becomes one object
    or two. Three properties make it a better regression target than the
    contact mask itself:

    * It is *dense*. Contacts are ~0.03% of a volume, so a loss averaged over
      voxels ignores them entirely; this field varies over every foreground
      voxel, so getting contacts wrong is visible in the loss everywhere.
    * It is *in-plane dominated*. The within-object distance field saturates at
      the z half-thickness (nuclei here are ~4 slices thick, so it is quantised
      to whole z steps and barely encodes in-plane geometry) - but contacts are
      an in-plane phenomenon, and this field resolves them continuously.
    * Its minimum *is* the split surface, so postprocessing can flood on it
      directly instead of hoping the within-object distance dips far enough.

    Capped because only the neighbourhood of a contact carries information;
    beyond that the exact distance is irrelevant and would dominate the loss.
    """
    contacts = interface_mask(instances, footprint)
    if not contacts.any():
        return np.full(instances.shape, cap, dtype=np.float32)
    distance = edt.edt((~contacts).astype(np.uint32),
                       anisotropy=_anisotropy(z_anisotropy),
                       black_border=False, order="C", parallel=8)
    return np.minimum(distance, cap).astype(np.float32)


def contact_suffix(footprint):
    """Cache-file suffix for a contact target built with this footprint.

    In-plane and 3D contact targets are different supervision signals, so they
    get different files rather than silently overwriting one another.
    """
    return "contact_ip" if tuple(footprint)[0] == 1 else "contact"


def contact_field(instances, z_anisotropy=2.0, width_xy=3.5, footprint=(3, 3, 3)):
    """Binary shell over the surfaces where two instances touch.

    The complement of the usual boundary target: a boundary shell marks every
    object surface, of which the outer ones dominate (98% here) and correlate
    with an intensity drop, so a network learns those and ignores the internal
    ones that actually decide whether a touching pair becomes one object or
    two. This marks ONLY the internal contacts.

    Unlike a distance-to-contact field it puts its signal exactly where the
    decision is, and at a few voxels of physical thickness it covers ~10% of
    foreground - a class a weighted BCE can learn, rather than the 0.015% of
    raw contact voxels.

    It is also directly invertible: carve the predicted shell out of the
    foreground and a touching pair falls into two connected components, with
    no seeding threshold or watershed involved.

    ``width_xy`` is a shell half-thickness in xy-voxel units (the distance
    transform runs with z weighted by ``z_anisotropy``, so the shell has a
    constant PHYSICAL thickness rather than a constant voxel count).
    """
    contacts = interface_mask(instances, footprint)
    if not contacts.any():
        return np.zeros(instances.shape, dtype=np.uint8)
    # edt, not scipy's distance_transform_edt: identical result, but scipy's is
    # single-threaded and took 808s against 27s here on a 466M-voxel stack -
    # the difference between a six-hour cache rebuild and a 25-minute one.
    distance = edt.edt((~contacts).astype(np.uint32),
                       anisotropy=_anisotropy(z_anisotropy),
                       black_border=False, order="C", parallel=8)
    return ((distance <= width_xy) & (instances > 0)).astype(np.uint8)


def gradient_flows(instances, z_anisotropy=2.0, smooth=1.0):
    """Normalised gradient of the multi-label distance field.

    ``edt`` measures each voxel against the edge of *its own* instance, so the
    field does not leak between touching nuclei and the flows of neighbours
    stay independent.

    This was called ``eikonal_flows``, which overstated it: it is a finite
    difference gradient of a smoothed EDT, not a solution of |grad phi| = 1.
    The difference is not cosmetic. grad(EDT) points away from the *nearest*
    surface, so inside an elongated nucleus it converges on the medial axis -
    a ridge of sinks rather than one - and advection then has to cluster a
    smear instead of finding a point. ``diffusion_flows`` is the single-sink
    alternative. Both names still resolve, so configs written against the old
    one keep working.
    """
    distance = distance_field(instances, z_anisotropy)

    if smooth > 0:
        # The distance field is not differentiable on the medial axis; a light
        # blur inside the object turns that ridge into something a gradient can
        # be taken of. Omnipose gets the same effect from its FIM solver.
        foreground = (instances > 0).astype(np.float32)
        blurred = ndimage.gaussian_filter(distance * foreground, smooth)
        weight = ndimage.gaussian_filter(foreground, smooth)
        distance = np.where(weight > 1e-3, blurred / np.maximum(weight, 1e-3),
                            distance)

    gradient = np.stack(np.gradient(distance.astype(np.float32)))
    gradient *= (instances > 0)
    return _normalise(gradient).astype(np.float32)


def _instance_centre(mask, distance):
    """Most interior voxel of an object - stable even for concave shapes."""
    flat = np.argmax(np.where(mask, distance, -1.0))
    return np.unravel_index(flat, mask.shape)


def diffusion_flows(instances, z_anisotropy=2.0, iterations_scale=2.0):
    """Cellpose-style flows: gradient of heat diffused from each centre.

    Solved per object on its bounding box; a global solve would have to stop
    heat crossing between touching instances at every step.
    """
    flows = np.zeros((3, *instances.shape), dtype=np.float32)
    n_labels = int(instances.max())
    if n_labels == 0:
        return flows

    distance = edt.edt(instances.astype(np.uint32),
                       anisotropy=_anisotropy(z_anisotropy),
                       black_border=False, order="C", parallel=8)
    boxes = ndimage.find_objects(instances)

    for label in range(1, n_labels + 1):
        box = boxes[label - 1]
        if box is None:
            continue
        padded = tuple(slice(max(s.start - 1, 0), min(s.stop + 1, size))
                       for s, size in zip(box, instances.shape))
        mask = instances[padded] == label
        if not mask.any():
            continue

        centre = _instance_centre(mask, distance[padded])
        heat = np.zeros(mask.shape, dtype=np.float64)
        n_iterations = int(iterations_scale * sum(mask.shape))
        for _ in range(n_iterations):
            heat[centre] += 1.0
            neighbours = np.zeros_like(heat)
            neighbours[1:] += heat[:-1]
            neighbours[:-1] += heat[1:]
            neighbours[:, 1:] += heat[:, :-1]
            neighbours[:, :-1] += heat[:, 1:]
            neighbours[:, :, 1:] += heat[:, :, :-1]
            neighbours[:, :, :-1] += heat[:, :, 1:]
            heat = (neighbours / 6.0) * mask

        gradient = np.stack(np.gradient(np.log1p(heat).astype(np.float32)))
        gradient *= mask
        flows[(slice(None), *padded)] += _normalise(gradient)

    return flows


#: ``eikonal`` is kept as an alias because 37 trained checkpoints name it.
FLOW_METHODS = {"gradient": "gradient", "eikonal": "gradient",
                "diffusion": "diffusion"}

#: Cache filenames are keyed by method, and every existing cache was written
#: under the old spelling. Both spellings must therefore resolve to the same
#: file, or renaming the function would silently orphan 15 precomputed flow
#: fields and recompute them under a new name.
_FLOW_CACHE_KEY = {"gradient": "eikonal", "eikonal": "eikonal",
                   "diffusion": "diffusion"}


def flow_cache_key(method):
    """The cache suffix for a flow method, stable across the rename."""
    try:
        return _FLOW_CACHE_KEY[method]
    except KeyError:
        raise ValueError(f"unknown flow method {method!r}; "
                         f"expected one of {sorted(FLOW_METHODS)}") from None


def masks_to_flows(instances, method="gradient", z_anisotropy=2.0, **kwargs):
    resolved = FLOW_METHODS.get(method)
    if resolved == "gradient":
        return gradient_flows(instances, z_anisotropy=z_anisotropy, **kwargs)
    if resolved == "diffusion":
        return diffusion_flows(instances, z_anisotropy=z_anisotropy, **kwargs)
    raise ValueError(f"unknown flow method {method!r}; "
                     f"expected one of {sorted(FLOW_METHODS)}")


def follow_flows(flows, foreground, n_iterations=64, step=1.0, suppress=True):
    """Advect every foreground voxel along the field and return where it lands.

    Nearest-voxel lookup rather than trilinear interpolation: the field is
    already unit-magnitude and piecewise smooth, and interpolation triples the
    cost for no measurable gain on blob-shaped objects.

    Constant step size is Omnipose's "normal Euler integration": voxels
    collapse onto isolated points on the medial axis, and on elongated or bent
    objects those points end up disconnected, fragmenting one object into
    several. Omnipose's fix - a suppression factor of 1/(t+1) at step t - is
    applied by default: full step at t=0 so touching objects still separate,
    then increasingly damped so voxels spread along the whole skeleton instead
    of piling onto a few isolated sinks.
    """
    shape = np.array(foreground.shape)
    origin = np.stack(np.nonzero(foreground)).astype(np.float32)
    position = origin.copy()

    upper = (shape - 1).reshape(3, 1).astype(np.float32)
    for t in range(n_iterations):
        index = np.rint(position).astype(np.int32)
        suppression = 1.0 / (t + 1) if suppress else 1.0
        position = position + step * suppression * flows[:, index[0], index[1], index[2]]
        np.clip(position, 0, upper, out=position)
    return origin.astype(np.int32), np.rint(position).astype(np.int32)


def flows_to_instances(flows, foreground, n_iterations=64,
                       min_instance_voxels=50, suppress=True):
    """Cluster advected voxels into instances.

    Voxels converging on the same sink are one object. Sinks are found as
    connected components of the density of landing points, which handles a
    medial axis (a line of sinks) as naturally as a single point.
    """
    labels = np.zeros(foreground.shape, dtype=np.int32)
    if not foreground.any():
        return labels.astype(np.uint16)

    origin, landing = follow_flows(flows, foreground, n_iterations=n_iterations,
                                   suppress=suppress)

    density = np.zeros(foreground.shape, dtype=np.int32)
    np.add.at(density, (landing[0], landing[1], landing[2]), 1)

    sinks, n_sinks = ndimage.label(density > 0)
    if n_sinks:
        # Score a sink by how many voxels landed in it, NOT by how many voxels
        # it occupies. Convergence is tight - thousands of voxels routinely
        # pile onto a single site - so an extent-based filter deletes exactly
        # the sinks that worked best.
        mass = ndimage.sum(density, sinks, index=np.arange(1, n_sinks + 1))
        keep = np.asarray(mass) >= min_instance_voxels
        lut = np.zeros(n_sinks + 1, dtype=np.int32)
        lut[1:][keep] = np.arange(1, int(keep.sum()) + 1, dtype=np.int32)
        sinks = lut[sinks]
    del density

    assigned = sinks[landing[0], landing[1], landing[2]]
    del sinks
    labels[origin[0], origin[1], origin[2]] = assigned
    del assigned, origin, landing

    # Voxels whose sink was discarded are orphaned; give them the nearest
    # surviving label so the object does not come back with holes in it.
    # A whole-volume distance_transform_edt(..., return_indices=True) used to
    # sit here: (3, *shape) int32, ~7.5GB for a 150x2048x2048 volume, computed
    # unconditionally even though only a small fraction of voxels are ever
    # orphaned. A KDTree scoped to the actual surviving/orphaned voxel
    # *coordinates* costs proportional to how much foreground exists, not the
    # full image shape - this was one of the biggest single allocations in
    # the whole postprocessing pipeline and a likely contributor to OOMs
    # during training validation on large volumes.
    orphan = foreground & (labels == 0)
    if orphan.any() and labels.max():
        surviving = np.argwhere(labels > 0)
        nearest_index = cKDTree(surviving).query(np.argwhere(orphan))[1]
        labels[orphan] = labels[tuple(surviving[nearest_index].T)]

    from .postprocess import remove_small_instances
    return remove_small_instances(labels, min_instance_voxels)


def instances_from_output(output, flow_scale=5.0, foreground_threshold=0.5,
                          n_iterations=64, min_instance_voxels=50, suppress=True,
                          normalise_flow=False):
    """Network output (4, Z, Y, X) -> instance labels.

    Channels 0-2 are the flow vector, channel 3 is the foreground logit.

    ``normalise_flow`` renormalises every foreground voxel's vector to unit
    length before integration. The real Omnipose reference implementation
    does NOT do this - it only divides by flow_scale and advects with the raw
    magnitude. That matters because the flow head is trained with plain MSE
    against a unit-length target: in a genuinely ambiguous region (a tile
    seam, a thin neck between two nuclei) the MSE-optimal prediction is close
    to the average of the plausible directions, which has magnitude < 1 - the
    network's raw output magnitude is a real, usable confidence signal.
    Forcing it back to exactly 1 amplifies noise precisely where the network
    was signalling it did not know.

    Validated against real annotated data (tools/probe_flow_iterations.py
    --normalise-flow 0 1, all 4 fold-0 validation volumes, every
    min_instance_voxels tested): False beats True everywhere, no exceptions
    (spheroid +19%, HeLa_012 +39%, HeLa_039 +37%, T-47D_C9_CUBIC +8% mAP).
    Defaults to False accordingly.
    """
    output = np.asarray(output, dtype=np.float32)
    flows = output[:3] / flow_scale
    foreground = expit(output[3]) >= foreground_threshold

    flows = (_normalise(flows) if normalise_flow else flows) * foreground
    return flows_to_instances(flows, foreground, n_iterations=n_iterations,
                              min_instance_voxels=min_instance_voxels,
                              suppress=suppress)


def instances_from_distance(output, aux_targets, foreground_threshold=0.5,
                            distance_scale=5.0, seed_mode="prominence",
                            seed_prominence=1.0, seed_distance=2.0,
                            boundary_threshold=0.5, min_seed_voxels=10,
                            min_seed_radius=0.0, min_instance_voxels=50,
                            smooth_sigma=(0.0, 0.0, 0.0), z_anisotropy=2.0,
                            field="distance", separation_scale=40.0,
                            seed_separation=None, flood_field=None,
                            flow_channels=FLOW_CHANNELS):
    """Recover instances from the predicted distance field instead of advection.

    Advection separates two nuclei only if their voxels reach distinct sinks,
    which ``follow_flows`` cannot guarantee - its 1/(t+1) damping caps total
    travel at H_n voxels (~4.7 at 64 steps) while a nucleus here has a ~15
    voxel radius, so the "sinks" degenerate into a lightly eroded foreground
    mask whose connected components fuse every touching pair.

    The distance field has the separation built in: it dips to zero in the neck
    between two nuclei, because ``edt`` measures every voxel against the
    surface of *its own* instance. Seeding on that and flooding downhill puts
    the split exactly on the neck, with no advection involved.

    ``seed_mode`` picks how cores become seeds:

    ``prominence``  regional maxima standing at least ``seed_prominence``
                    above their surroundings (h-maxima). Scale-free: a small
                    nucleus and a large one each yield one seed, and two
                    touching nuclei separate as long as the valley between
                    them is deeper than h. Preferred default.
    ``absolute``    plain ``distance >= seed_distance``. Cheaper, but a single
                    threshold cannot fit objects of different sizes - it either
                    splits large ones or misses small ones.
    """
    from skimage.morphology import h_maxima
    from skimage.segmentation import watershed

    from .postprocess import drop_thin_seeds, remove_small_instances

    output = np.asarray(output, dtype=np.float32)
    layout = dict(aux_layout(aux_targets, flow_channels))

    foreground = expit(output[flow_channels]) >= foreground_threshold

    # Which field to seed and flood on. "distance" is the within-object
    # distance, whose interior values saturate at the object's z half-thickness
    # - for stacks only a few slices deep it is quantised to whole z steps and
    # says little about in-plane geometry. "separation" is the distance to the
    # nearest inter-instance contact, which is zero exactly on the surface that
    # should split a touching pair and varies continuously in the plane where
    # the contact lives.
    if field == "separation":
        if "separation" not in layout:
            raise ValueError("field='separation' needs a 'separation' aux channel; "
                             f"this checkpoint has {sorted(layout)}")
        distance = output[layout["separation"]] * separation_scale
        if seed_separation is not None:
            seed_distance = seed_separation
    elif field == "distance":
        distance = output[layout["distance"]] * distance_scale
    else:
        raise ValueError(f"unknown field {field!r}; expected 'distance' or 'separation'")
    if any(s > 0 for s in smooth_sigma):
        # Same reason as the 3-class path: one noisy plane must not pinch a
        # seed in two, which here would split a nucleus down the middle.
        distance = ndimage.gaussian_filter(distance, smooth_sigma)
    distance = distance * foreground

    if seed_mode == "prominence":
        cores = h_maxima(distance, seed_prominence) > 0
    elif seed_mode == "absolute":
        cores = distance >= seed_distance
    else:
        raise ValueError(f"unknown seed_mode {seed_mode!r}")

    # Keep seeds off the shell between two nuclei, so a neck that survived
    # thresholding cannot host a seed bridging both of them. An undertrained
    # boundary head fires over the whole foreground, which would empty the
    # seedable region and silently return an empty volume; fall back to
    # foreground-only seeding rather than nothing, and say so.
    seedable = foreground
    if "boundary" in layout:
        excluded = seedable & (expit(output[layout["boundary"]]) < boundary_threshold)
        if (cores & excluded).any():
            seedable = excluded
        elif (cores & seedable).any():
            print(f"    boundary head leaves no seedable voxel at threshold "
                  f"{boundary_threshold}; seeding on foreground alone")

    seeds, _ = ndimage.label(cores & seedable)
    seeds = drop_thin_seeds(seeds, min_seed_radius, min_seed_voxels, z_anisotropy)
    if seeds.max() == 0:
        return np.zeros(foreground.shape, dtype=np.uint16)

    # Flood downhill from each core: the lowest ground between two nuclei is
    # the neck, so that is where the basins meet. ``flood_field`` lets the
    # landscape differ from the field the seeds came from - the within-object
    # distance peaks at object centres and so localises cores well, while the
    # separation field is zero exactly on the contact and so makes a cleaner
    # barrier; using each for what it is good at is better than either alone.
    landscape = distance
    if flood_field == "separation" and "separation" in layout:
        landscape = output[layout["separation"]] * separation_scale
        if any(sg > 0 for sg in smooth_sigma):
            landscape = ndimage.gaussian_filter(landscape, smooth_sigma)
        landscape = landscape * foreground
    elif flood_field == "distance" and "distance" in layout:
        landscape = output[layout["distance"]] * distance_scale
        if any(sg > 0 for sg in smooth_sigma):
            landscape = ndimage.gaussian_filter(landscape, smooth_sigma)
        landscape = landscape * foreground
    labels = watershed(-landscape, markers=seeds, mask=foreground)

    # remove_small_instances deletes fragments outright, which leaves unlabelled
    # holes inside an object wherever a spurious seed carved off a sliver too
    # small to survive. Give those voxels back to the nearest surviving
    # instance instead, so an object stays whole rather than gaining a bite.
    labels = np.asarray(remove_small_instances(labels, min_instance_voxels),
                        dtype=np.int32)
    orphan = foreground & (labels == 0)
    if orphan.any() and labels.max():
        indices = ndimage.distance_transform_edt(labels == 0, return_distances=False,
                                                 return_indices=True)
        labels = np.where(orphan, labels[tuple(indices)], labels)
    return remove_small_instances(labels, min_instance_voxels)


def instances_from_contact(output, aux_targets, foreground_threshold=0.5,
                           contact_threshold=0.5, min_instance_voxels=50,
                           smooth_sigma=(0.0, 0.0, 0.0), z_anisotropy=2.0,
                           flow_channels=FLOW_CHANNELS, surface="contact"):
    """Carve a predicted surface out of the foreground and label what is left.

    No seeds, no thresholds on a field's magnitude, no watershed: the network
    is asked directly where two objects touch, and removing that surface drops
    a touching pair into two connected components. The carved shell is then
    grown back to its nearest surviving component so objects keep their full
    extent.

    Against a perfect contact channel this reaches 0.93 mAP on the held-out
    volume, well above the 0.78 ceiling of seeding on the within-object
    distance field - the split surface is given rather than inferred.

    ``z_anisotropy`` is used only by the regrowth step, and only as a metric -
    nothing here is resampled.

    ``surface`` names which channel to carve. It exists so that a boundary
    channel and a contact channel can be decoded by *identical* code: the two
    differ only in which surfaces their target marked - every surface, or only
    the internal ones - which is the comparison the whole approach rests on.
    """
    from .postprocess import remove_small_instances

    output = np.asarray(output, dtype=np.float32)
    layout = dict(aux_layout(aux_targets, flow_channels))
    if surface not in layout:
        raise ValueError(f"carving needs a {surface!r} channel; "
                         f"this checkpoint has {sorted(layout)}")

    foreground = expit(output[flow_channels]) >= foreground_threshold
    contact = expit(output[layout[surface]])
    if any(sg > 0 for sg in smooth_sigma):
        contact = ndimage.gaussian_filter(contact, smooth_sigma)

    labels, _ = ndimage.label(foreground & (contact < contact_threshold))
    if labels.max() == 0:
        return np.zeros(foreground.shape, dtype=np.uint16)
    labels = remove_small_instances(labels, min_instance_voxels).astype(np.int32)
    if labels.max() == 0:
        return labels.astype(np.uint16)

    # Give the carved shell back: every foreground voxel that lost its label
    # joins the nearest surviving component.
    #
    # "Nearest" has to mean nearest in PHYSICAL units, hence sampling=. At 25:1
    # an unweighted transform counts one z step the same as one xy step, so a
    # carved voxel is handed to a component one slice away in preference to one
    # twenty voxels away in plane - i.e. straight back across the surface that
    # was just carved, which is exactly the merge this decoder exists to
    # prevent. The shell was built in that metric (contact_field weights z by
    # the same ratio); the regrowth has to be measured in it too.
    indices = ndimage.distance_transform_edt(labels == 0,
                                             sampling=_anisotropy(z_anisotropy),
                                             return_distances=False,
                                             return_indices=True)
    grown = labels[tuple(indices)] * foreground
    return remove_small_instances(grown, min_instance_voxels)


def instances_from_three_class_contact(
        output, aux_targets, surface="contact", contact_threshold=0.5,
        min_instance_voxels=50, smooth_sigma=(0.0, 0.0, 0.0), z_anisotropy=2.0):
    """Carve a predicted surface out of a THREE-CLASS foreground.

    Identical to instances_from_contact except where the foreground comes from:
    channels 0-2 are a softmax over background / interior / boundary, so the
    mask is argmax > 0 rather than a thresholded sigmoid. Everything after -
    carving, labelling, anisotropy-weighted regrowth - is the same code path, so
    `3cls + contact` is comparable to the other +contact rows.
    """
    from .postprocess import remove_small_instances

    output = np.asarray(output, dtype=np.float32)
    layout = dict(aux_layout(aux_targets, first=3))
    if surface not in layout:
        raise ValueError(f"carving needs a {surface!r} channel; "
                         f"this checkpoint has {sorted(layout)}")

    foreground = output[:3].argmax(axis=0) > 0
    contact = expit(output[layout[surface]])
    if any(sg > 0 for sg in smooth_sigma):
        contact = ndimage.gaussian_filter(contact, smooth_sigma)

    labels, _ = ndimage.label(foreground & (contact < contact_threshold))
    if labels.max() == 0:
        return np.zeros(foreground.shape, dtype=np.uint16)
    labels = remove_small_instances(labels, min_instance_voxels).astype(np.int32)
    if labels.max() == 0:
        return labels.astype(np.uint16)
    indices = ndimage.distance_transform_edt(labels == 0,
                                             sampling=_anisotropy(z_anisotropy),
                                             return_distances=False,
                                             return_indices=True)
    return remove_small_instances(labels[tuple(indices)] * foreground,
                                  min_instance_voxels)


def instances_from_config(output, cfg, stem=None):
    post = cfg.postprocess
    aux_targets = cfg.preprocess.get("aux_targets") or ()
    method = post.get("method", "advection")
    # A foreground-only head has no vector channels, so foreground is channel 0
    # and the aux channels start at 1; a flow head keeps the 0-2 / 3 layout.
    flow_channels = (0 if cfg.preprocess.get("target") == "foreground_aux"
                     else FLOW_CHANNELS)

    if cfg.preprocess.get("target") == "three_class_aux":
        if method not in ("contact", "carve"):
            raise ValueError("three_class_aux decodes by carving; "
                             f"got postprocess.method {method!r}")
        return instances_from_three_class_contact(
            output, aux_targets, surface=post.get("surface", "contact"),
            contact_threshold=post.get("contact_threshold", 0.5),
            min_instance_voxels=post.get("min_instance_voxels", 50),
            smooth_sigma=post.get("smooth_sigma", (0.0, 0.0, 0.0)),
            z_anisotropy=resolve_anisotropy(stem, cfg, "postprocess"))

    if method in ("contact", "carve"):
        return instances_from_contact(
            output, aux_targets, flow_channels=flow_channels,
            surface=post.get("surface", "contact"),
            foreground_threshold=post.get("foreground_threshold", 0.5),
            contact_threshold=post.get("contact_threshold", 0.5),
            min_instance_voxels=post.get("min_instance_voxels", 50),
            smooth_sigma=post.get("smooth_sigma", (0.0, 0.0, 0.0)),
            z_anisotropy=resolve_anisotropy(stem, cfg, "postprocess"),
        )
    if method == "distance":
        return instances_from_distance(
            output, aux_targets, flow_channels=flow_channels,
            foreground_threshold=post.get("foreground_threshold", 0.5),
            distance_scale=cfg.train.get("distance_scale", 5.0),
            seed_mode=post.get("seed_mode", "prominence"),
            seed_prominence=post.get("seed_prominence", 1.0),
            seed_distance=post.get("seed_distance", 2.0),
            field=post.get("field", "distance"),
            separation_scale=cfg.train.get("separation_scale", 40.0),
            seed_separation=post.get("seed_separation"),
            flood_field=post.get("flood_field"),
            boundary_threshold=post.get("boundary_threshold", 0.5),
            min_seed_voxels=post.get("min_seed_voxels", 10),
            min_seed_radius=post.get("min_seed_radius", 0.0),
            min_instance_voxels=post.get("min_instance_voxels", 50),
            smooth_sigma=post.get("smooth_sigma", (0.0, 0.0, 0.0)),
            z_anisotropy=resolve_anisotropy(stem, cfg, "postprocess"),
        )
    if method != "advection":
        raise ValueError(f"unknown postprocess.method {method!r}; "
                         f"expected 'advection', 'distance' or 'contact'")
    if flow_channels == 0:
        raise ValueError("postprocess.method 'advection' needs a flow head; "
                         "this config's target is foreground_aux")

    return instances_from_output(
        output,
        flow_scale=cfg.train.get("flow_scale", 5.0),
        foreground_threshold=post.get("foreground_threshold", 0.5),
        n_iterations=post.get("flow_iterations", 64),
        normalise_flow=post.get("normalise_flow", False),
        min_instance_voxels=post.get("min_instance_voxels", 50),
        suppress=post.get("suppress", True),
    )
