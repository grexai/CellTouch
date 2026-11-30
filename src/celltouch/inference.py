"""Sliding-window inference over whole volumes.

Patches are blended with a Gaussian window so tile seams do not show up as
false boundaries - which matters here, because a seam artefact in the boundary
channel splits a nucleus in two during watershed.
"""

import os

import numpy as np
import torch
import torch.nn.functional as F


def gaussian_weight(patch_size, sigma_scale=0.125, dtype=np.float32):
    """Separable Gaussian centred on the patch, normalised to max 1."""
    axes = []
    for size in patch_size:
        centre = (size - 1) / 2.0
        sigma = max(size * sigma_scale, 1e-6)
        coords = np.arange(size, dtype=np.float64)
        axes.append(np.exp(-0.5 * ((coords - centre) / sigma) ** 2))
    window = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    window /= window.max()
    # Keep it strictly positive so voxels covered by exactly one tile are safe.
    return np.maximum(window, 1e-3).astype(dtype)


def tile_origins(extent, patch, step):
    """Start offsets covering ``extent`` with the last tile flush to the end."""
    if extent <= patch:
        return [0]
    stride = max(int(round(patch * step)), 1)
    origins = list(range(0, extent - patch + 1, stride))
    if origins[-1] != extent - patch:
        origins.append(extent - patch)
    return origins


def _activate(logits, activation):
    if activation == "softmax":
        return torch.softmax(logits, dim=1)
    if activation == "softmax3":
        # A three-class head with auxiliary channels bolted on: 0-2 are a
        # distribution and must be softmaxed before tiles are blended, or the
        # average is not a distribution; 3+ are independent logits and are left
        # raw, exactly as the flow head leaves its foreground logit raw. Their
        # sigmoid is applied by the decoder.
        out = logits.clone()
        out[:, :3] = torch.softmax(logits[:, :3], dim=1)
        return out
    if activation == "sigmoid":
        return torch.sigmoid(logits)
    if activation == "none":
        return logits
    raise ValueError(f"unknown activation {activation!r}; expected "
                     f"'softmax', 'sigmoid' or 'none'")


def _mirror_average(model, batch, activation="softmax", flow_channels=0):
    """8-fold flip TTA over the three spatial axes.

    With a flow head the mirrored prediction cannot just be flipped back: the
    vector components along a mirrored axis have to be negated too, exactly as
    in training augmentation.
    """
    accumulated = _activate(model(batch), activation)
    for axes in [(2,), (3,), (4,), (2, 3), (2, 4), (3, 4), (2, 3, 4)]:
        prediction = _activate(model(torch.flip(batch, dims=axes)), activation)
        prediction = torch.flip(prediction, dims=axes)
        for axis in axes:
            component = axis - 2          # dim 2/3/4 -> flow component 0/1/2
            if component < flow_channels:
                prediction[:, component] = -prediction[:, component]
        accumulated += prediction
    return accumulated / 8.0


def _accumulator_device(device, padded_shape, num_classes, headroom=0.75):
    """Hold the running sums on the GPU when they comfortably fit.

    A 150x2048x2048 stack needs ~5300 tiles; blending those on the CPU costs
    more wall-clock than the forward passes themselves. On the GPU the same
    accumulation is nearly free, and (3+1) x 6e8 x 4 B is ~10 GB, which fits an
    A6000 next to the activations.
    """
    if not device.startswith("cuda"):
        return "cpu"
    # On a shared card `free` is a snapshot, not a reservation: another process
    # can take what this one was about to. SEG3D_ACCUMULATOR=cpu forces the
    # sums off the GPU so a long inference can run beside a training job.
    if os.environ.get("SEG3D_ACCUMULATOR", "").lower() == "cpu":
        return "cpu"
    needed = (num_classes + 1) * int(np.prod(padded_shape)) * 4
    free, _ = torch.cuda.mem_get_info(torch.device(device))
    return device if needed < headroom * free else "cpu"


@torch.no_grad()
def predict_volume(model, image, patch_size, device, num_classes=3,
                   tile_step=0.5, mirror_tta=False, batch_size=2,
                   progress=None, activation="softmax", flow_channels=0):
    """Run the model over a (Z, Y, X) array and return (C, Z, Y, X) float32.

    ``activation`` is "softmax" for the 3-class head, "sigmoid" for the single
    foreground logit and "none" for the flow head, whose first
    ``flow_channels`` outputs are vector components that must be blended as
    raw values rather than probabilities. celltouch.decode.inference_spec pairs
    each target mode with the right one.

    ``image`` may be a memmap; only the current tiles are materialised.
    """
    model.eval()
    was_deep_supervised = getattr(model, "deep_supervision", False)
    model.deep_supervision = False   # eval() already selects head 0, be explicit

    patch_size = tuple(patch_size)
    shape = tuple(image.shape)
    padded_shape = tuple(max(s, p) for s, p in zip(shape, patch_size))

    accumulator = _accumulator_device(device, padded_shape, num_classes)
    probabilities = torch.zeros((num_classes, *padded_shape), dtype=torch.float32,
                                device=accumulator)
    normaliser = torch.zeros(padded_shape, dtype=torch.float32, device=accumulator)
    window = torch.from_numpy(gaussian_weight(patch_size))
    window_gpu = window.to(device)
    window_acc = window.to(accumulator)

    grids = [tile_origins(padded_shape[a], patch_size[a], tile_step) for a in range(3)]
    origins = [(z, y, x) for z in grids[0] for y in grids[1] for x in grids[2]]

    for start in range(0, len(origins), batch_size):
        chunk = origins[start:start + batch_size]
        patches = []
        for origin in chunk:
            stop = [min(o + p, s) for o, p, s in zip(origin, patch_size, shape)]
            patch = np.asarray(image[origin[0]:stop[0],
                                     origin[1]:stop[1],
                                     origin[2]:stop[2]], dtype=np.float32)
            pad = [(0, p - patch.shape[a]) for a, p in enumerate(patch_size)]
            if any(after for _, after in pad):
                patch = np.pad(patch, pad, mode="constant")
            patches.append(patch)

        batch = torch.from_numpy(np.stack(patches)[:, None]).to(device)
        with torch.autocast(device_type=device.split(":")[0], dtype=torch.bfloat16,
                            enabled=device.startswith("cuda")):
            if mirror_tta:
                prediction = _mirror_average(model, batch, activation,
                                             flow_channels)
            else:
                prediction = _activate(model(batch), activation)
        prediction = (prediction.float() * window_gpu).to(accumulator)

        for patch_index, origin in enumerate(chunk):
            slices = tuple(slice(o, o + p) for o, p in zip(origin, patch_size))
            probabilities[(slice(None), *slices)] += prediction[patch_index]
            normaliser[slices] += window_acc

        if progress is not None:
            progress(min(start + batch_size, len(origins)), len(origins))

    model.deep_supervision = was_deep_supervised

    probabilities /= normaliser.clamp_min(1e-8)
    probabilities = probabilities[:, :shape[0], :shape[1], :shape[2]]
    return probabilities.cpu().numpy()
