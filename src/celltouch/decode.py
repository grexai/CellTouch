"""One place that pairs a target mode with its activation and its decoder.

Three representations share this codebase and each needs a different pair:

    target mode      activation  instances recovered by
    three_class      softmax     seeded watershed on interior/boundary
    binary           sigmoid     connected components of the foreground mask
    flows            none        postprocess.method: advection | distance | contact
    foreground_aux   none        postprocess.method: distance | contact
    three_class_aux  softmax3    carve, with foreground from argmax(0:3) > 0

``foreground_aux`` is ``flows`` with the vector channels removed: foreground at
channel 0, auxiliary channels from 1. It exists so a geometric channel can be
trained and decoded without a flow head underneath it, which the layout
previously made impossible - every auxiliary channel had to ride on flows, so
the flow head appeared in every multi-channel result by construction rather
than by measurement.

Centralised because the same three-way branch was previously written out in
celltouch.train.validate and tools/run_volume.py, and was missing entirely from
celltouch.predict - which softmaxed a flow head's raw vector components and then
ran the 3-class watershed over channels 1 and 2, silently producing garbage
for every arm except the semantic one. One definition, three call sites.
"""

from .flows import instances_from_config as _flow_instances
from .postprocess import instances_from_config as _semantic_instances
from .postprocess import instances_from_foreground_config as _binary_instances

TARGET_MODES = ("three_class", "binary", "flows", "foreground_aux",
                "three_class_aux")

# (activation, flow_channels) for celltouch.inference.predict_volume.
_INFERENCE_SPEC = {
    "three_class": ("softmax", 0),
    "binary": ("sigmoid", 0),
    "flows": ("none", 3),
    "foreground_aux": ("none", 0),
    # 0-2 softmaxed so blending averages a distribution; aux left raw.
    "three_class_aux": ("softmax3", 0),
}

_DECODERS = {
    "three_class": _semantic_instances,
    "binary": _binary_instances,
    "flows": _flow_instances,
    "foreground_aux": _flow_instances,
    "three_class_aux": _flow_instances,
}


def target_mode(cfg):
    """The configured representation, validated. Absent means three_class."""
    mode = cfg.preprocess.get("target", "three_class")
    if mode not in TARGET_MODES:
        raise ValueError(f"unknown preprocess.target {mode!r}; "
                         f"expected one of {list(TARGET_MODES)}")
    return mode


def inference_spec(cfg):
    """(activation, flow_channels) this config's head must be blended with."""
    return _INFERENCE_SPEC[target_mode(cfg)]


def decode(output, cfg, stem=None):
    """(C, Z, Y, X) network output -> (Z, Y, X) uint16 instance labels.

    ``stem`` is only used to resolve a per-volume z:xy ratio from the
    voxel-size table; anything not in the collection falls back to the config.
    """
    return _DECODERS[target_mode(cfg)](output, cfg, stem)


def expected_num_classes(cfg):
    """Output channels this config's target mode and aux set require."""
    mode = target_mode(cfg)
    if mode == "binary":
        return 1
    if mode == "three_class_aux":
        from .flows import expected_num_classes as channels_needed
        return channels_needed(cfg.preprocess.get("aux_targets") or (), first=3)
    if mode in ("flows", "foreground_aux"):
        from .flows import expected_num_classes as channels_needed
        return channels_needed(cfg.preprocess.get("aux_targets") or (),
                               flow_channels=0 if mode == "foreground_aux" else 3)
    return 3
