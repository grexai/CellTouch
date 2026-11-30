"""End to end on a tiny untrained network: shapes, dtypes and both grids, CPU only."""
import numpy as np
import torch

from celltouch import CellTouch, Settings
from celltouch.config import Config
from celltouch.model import build_model


def tiny(grid):
    cfg = Config(dict(
        preprocess=dict(target="flows", flow_method="gradient", aux_targets=["contact"]),
        model=dict(in_channels=1, num_classes=5, base_features=4, max_features=8,
                   pool_kernels=[[1, 2, 2], [2, 2, 2]], conv_kernels=None, norm="instance",
                   deep_supervision=False),
        train=dict(patch_size=[8, 16, 16]), postprocess=dict(min_instance_voxels=1)))
    torch.manual_seed(0)
    return CellTouch(build_model(cfg).eval(), cfg, Settings(grid=grid, min_conf=0.0), "cpu")


def test_general_grid_maps_back():
    img = np.random.default_rng(0).random((6, 20, 24)).astype(np.float32)
    lab = tiny("general").segment(img, voxel_size=(2.0, 0.5, 0.5), diameter=12)
    assert lab.shape == img.shape and lab.dtype == np.uint16


def test_native_grid():
    img = (np.random.default_rng(1).random((10, 32, 32)) * 1000).astype(np.uint16)
    lab = tiny("native").segment(img, voxel_size=(2.0, 0.144, 0.144))
    assert lab.shape == img.shape


def test_invert_and_clip_settings():
    img = np.random.default_rng(2).random((6, 20, 24)).astype(np.float32)
    m = tiny("general")
    m.settings = Settings(grid="general", min_conf=0.0, invert=True, clip_percentiles=(0.5, 99.99))
    assert m.segment(img, voxel_size=(2.0, 0.5, 0.5), diameter=12).shape == img.shape
    assert Settings.from_dict(dict(invert=True)).invert and not Settings.from_dict({}).invert


def test_banner_only_on_a_terminal(capsys):
    import io
    from celltouch.banner import banner
    banner(io.StringIO())                                   # not a tty: silent
    assert capsys.readouterr().err == ""
    from importlib.resources import files
    for name in ("logo.txt", "logo.ansi"):                 # shipped as package data
        assert (files("celltouch") / "assets" / name).is_file()
