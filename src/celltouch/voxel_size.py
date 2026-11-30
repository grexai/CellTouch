"""Per-volume physical voxel size, and the z:xy ratio the geometry runs on.

Every geometric target and every watershed in this pipeline weights the z axis
by a single scalar - z spacing expressed in xy pixels - while xy stays at 1.0.
Getting that scalar wrong distorts the distance field, the flows, the contact
shell and the seed spacing all at once, so it is worth resolving per volume
rather than per config.

Three sources, in falling order of trust:

1. ``data/voxel_size.json`` - xy_um and z_um read off the dataset's own
   publication. Real measurements; ``z_over_xy`` is their quotient.
2. ``z_over_xy_estimated`` in the same file - the older values inferred from
   annotated nucleus shape. Known to be biased low (see that file's _README).
3. ``preprocess.z_anisotropy`` / ``postprocess.z_anisotropy`` in the config -
   one global number for the whole heterogeneous collection.

Resolution never raises on a missing stem: an unknown volume falls through to
the config default, which is what every run did before this file existed.
"""

import json
from pathlib import Path

_CACHE = {}


def load(path):
    """Parse a voxel-size table, memoised by path. Missing file -> empty table."""
    path = Path(path)
    key = str(path)
    if key not in _CACHE:
        if path.is_file():
            _CACHE[key] = json.loads(path.read_text()).get("volumes", {})
        else:
            _CACHE[key] = {}
    return _CACHE[key]


def lookup(stem, path, allow_estimated=True):
    """Return (z_over_xy, provenance) for ``stem``, or (None, "") if unknown."""
    entry = load(path).get(stem) if path else None
    if not entry:
        return None, ""
    measured = entry.get("z_over_xy")
    if measured is not None:
        return float(measured), "measured"
    estimated = entry.get("z_over_xy_estimated")
    if allow_estimated and estimated is not None:
        return float(estimated), "estimated"
    return None, ""


def resolve(stem, cfg, section="preprocess", default=2.0):
    """The z:xy ratio to use for ``stem``, falling back to the config global.

    ``section`` selects which config block supplies the fallback, because
    preprocess and postprocess carry separate ``z_anisotropy`` keys and are not
    obliged to agree - a cache built at one ratio can be scored at another.
    """
    fallback = float(cfg.get(section, {}).get("z_anisotropy", default))
    if stem is None:
        return fallback
    table = cfg.get("data", {}).get("voxel_size_file")
    value, provenance = lookup(stem, table)
    if value is None:
        return fallback
    if provenance == "estimated":
        # Deliberately still preferred over the global: a biased per-volume
        # number beats one number shared across a 0.7-to-25.7 spread.
        pass
    return value
