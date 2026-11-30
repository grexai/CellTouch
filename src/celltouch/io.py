"""Reading microscope TIFFs into the (z, y, x) stack and voxel size that segmentation needs.

    image, voxel_size, note = read_stack("stack.tif")            # voxel_size is None when the file has none

Channels: an RGB or multichannel file with a single non-empty channel uses that channel (microscope
exports often put one fluorescence channel into an RGB TIFF); with several, `channel` must say which.
Voxel size: from ImageJ (Fiji) metadata - the `spacing` z step and the x/y resolution in microns - or from
OME-XML PhysicalSize, otherwise None. Resolution tags alone are not trusted: many writers store 72 dpi.
"""

import re
import xml.etree.ElementTree as ET

import numpy as np
import tifffile

MICRON = {"micron", "microns", "um", "µm", "μm", "\\u00B5m"}
OME_TO_UM = {"µm": 1.0, "um": 1.0, "nm": 1e-3, "mm": 1e3, "m": 1e6}


def _imagej_voxel(tif):
    md = tif.imagej_metadata or {}
    if str(md.get("unit", "")).lower() not in MICRON:
        return None
    tags = tif.pages[0].tags
    try:
        xr, yr = (tags[k].value for k in ("XResolution", "YResolution"))
        x, y = xr[1] / xr[0], yr[1] / yr[0]
    except (KeyError, ZeroDivisionError):
        return None
    z = float(md.get("spacing", 0) or 0)
    return (z, y, x) if z > 0 and x > 0 and y > 0 else None


def _ome_voxel(tif):
    if not tif.is_ome:
        return None
    try:
        root = ET.fromstring(tif.ome_metadata)
    except ET.ParseError:
        return None
    px = next((e for e in root.iter() if e.tag.endswith("Pixels")), None)
    if px is None:
        return None
    out = []
    for ax in "ZYX":
        v = px.get(f"PhysicalSize{ax}")
        scale = OME_TO_UM.get(px.get(f"PhysicalSize{ax}Unit", "µm"))
        if v is None or scale is None:
            return None
        out.append(float(v) * scale)
    return tuple(out) if all(v > 0 for v in out) else None


def metadata_voxel(path):
    """voxel size (z, y, x) in um from the file's metadata, or None; reads no pixels"""
    with tifffile.TiffFile(path) as tif:
        return _imagej_voxel(tif) or _ome_voxel(tif)


def read_stack(path, channel=None):
    """(image (z, y, x), voxel size (z, y, x) in um or None, a note on what was read)"""
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        data, axes = series.asarray(), series.axes
        voxel = _imagej_voxel(tif) or _ome_voxel(tif)
    axes = axes.replace("I", "Z").replace("Q", "Z")
    # drop singleton axes, then check what is left
    keep = [i for i, n in enumerate(data.shape) if n > 1 or axes[i] in "YX"]
    data = data.reshape([data.shape[i] for i in keep])
    axes = "".join(axes[i] for i in keep)
    if "T" in axes:
        raise ValueError(f"{path}: a time series ({data.shape[axes.index('T')]} time points); "
                         "segment one time point at a time")
    note = ""
    chan_axes = [a for a in axes if a in "CS"]
    if len(chan_axes) > 1:
        raise ValueError(f"{path}: both channel and sample axes ({axes}); save one channel first")
    if chan_axes:
        ci = axes.index(chan_axes[0])
        n = data.shape[ci]
        if channel is None:
            nonempty = [c for c in range(n) if np.take(data, c, axis=ci).any()]
            if len(nonempty) != 1:
                raise ValueError(f"{path}: {n} channels, {len(nonempty)} of them non-empty; "
                                 f"choose the nucleus channel with --channel (0-{n - 1})")
            channel = nonempty[0]
            note = f"channel {channel} of {n} (the only non-empty one)"
        elif not 0 <= channel < n:
            raise ValueError(f"{path}: --channel {channel}, but the file has channels 0-{n - 1}")
        else:
            note = f"channel {channel} of {n}"
        data = np.take(data, channel, axis=ci)
        axes = axes.replace(chan_axes[0], "")
    if data.ndim != 3 or not re.fullmatch(r"[A-Z]YX", axes):
        raise ValueError(f"{path}: expected a 3D stack, got shape {data.shape} (axes {axes})")
    return data, voxel, note
