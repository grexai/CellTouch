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


def test_read_stack_channels_and_metadata(tmp_path):
    import pytest
    import tifffile
    from celltouch.io import metadata_voxel, read_stack

    rgb = np.zeros((5, 16, 16, 3), np.uint8)
    rgb[..., 0] = 7                                           # nuclei only in red, as in microscope RGB exports
    tifffile.imwrite(tmp_path / "rgb.tif", rgb, photometric="rgb")
    img, vox, note = read_stack(tmp_path / "rgb.tif")
    assert img.shape == (5, 16, 16) and img.max() == 7 and vox is None and "channel 0" in note
    assert metadata_voxel(tmp_path / "rgb.tif") is None       # 72 dpi defaults are not a voxel size

    two = np.ones((5, 2, 16, 16), np.uint16)                  # ImageJ ZCYX, both channels non-empty
    tifffile.imwrite(tmp_path / "zc.tif", two, imagej=True, resolution=(1 / 0.25, 1 / 0.25),
                     metadata=dict(axes="ZCYX", spacing=2.0, unit="micron"))
    with pytest.raises(ValueError, match="--channel"):
        read_stack(tmp_path / "zc.tif")
    img, vox, _ = read_stack(tmp_path / "zc.tif", channel=1)
    assert img.shape == (5, 16, 16)
    assert np.allclose(vox, (2.0, 0.25, 0.25)) and np.allclose(metadata_voxel(tmp_path / "zc.tif"), vox)

    tifffile.imwrite(tmp_path / "ome.ome.tif", np.ones((4, 8, 8), np.uint16), ome=True,
                     metadata=dict(axes="ZYX", PhysicalSizeZ=1.5, PhysicalSizeY=0.5, PhysicalSizeX=0.5))
    assert np.allclose(metadata_voxel(tmp_path / "ome.ome.tif"), (1.5, 0.5, 0.5))


def test_smooth_labels_keeps_objects_and_rounds_corners():
    import time
    from celltouch.smooth import smooth_labels
    lab = np.zeros((20, 60, 60), np.uint16)
    lab[5:15, 10:30, 10:30] = 1                               # two touching boxes, as nearest-neighbour blocks look
    lab[5:15, 10:30, 30:50] = 2
    lab[2, 2, 2] = 3                                           # one voxel: must survive
    t = time.perf_counter()
    out = smooth_labels(lab, voxel_size=(1.0, 0.25, 0.25), sigma_um=0.5)
    assert time.perf_counter() - t < 5
    assert set(np.unique(out)) == {0, 1, 2, 3}
    assert out[10, 10, 10] == 0 and out[10, 20, 20] == 1      # corner rounded off, interior kept
    assert abs(int((out == 1).sum()) - int((lab == 1).sum())) < 0.2 * (lab == 1).sum()
    assert (out[10, 20, 29:32] != 0).all()                    # no gap opened between touching nuclei
