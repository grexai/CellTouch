"""Optional smoothing of the output masks, for display and meshing (off by default: the paper's masks are
unsmoothed). Each nucleus is blurred inside its own padded bounding box with a Gaussian of `sigma_um`
(physical units, so the same on any grid) and kept where the blur exceeds 0.5; where two blurred nuclei
overlap the voxel goes to the stronger one. Cost scales with the summed box volumes, not the stack.
"""

import numpy as np
from scipy import ndimage


def smooth_labels(labels, voxel_size, sigma_um=0.5):
    sigma = np.array([sigma_um / float(v) for v in voxel_size])
    pad = np.ceil(3 * sigma).astype(int) + 1
    out = np.zeros_like(labels)
    best = np.zeros(labels.shape, np.uint8)                 # strength of the current owner, 0-255
    for i, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is None:
            continue
        sl = tuple(slice(max(0, b.start - p), min(n, b.stop + p)) for b, p, n in zip(box, pad, labels.shape))
        own = labels[sl] == i
        g = ndimage.gaussian_filter(own.astype(np.float32), sigma)
        v = np.round(g * 255).astype(np.uint8)
        keep = (g > 0.5) & (v > best[sl])
        if not keep.any():                                   # too small to survive the blur: keep it as it was
            keep = own & (best[sl] == 0)
            v = np.where(keep, 128, v).astype(np.uint8)
        out[sl][keep] = i
        best[sl][keep] = v[keep]
    return out
