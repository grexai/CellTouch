"""celltouch command line.

    celltouch predict IMAGE.tif [...] [--voxel-size 2 0.144 0.144] [--model general|spheroid|CKPT.pt] [--out DIR]
    celltouch train --config CONFIG.yaml --fold 0 [--set train.epochs=50 ...]
    celltouch preprocess --config CONFIG.yaml
    celltouch export RUN/last.pt OUT.pt --preset general|native
"""

import argparse
import sys
import time
from pathlib import Path

from .banner import banner


def _predict(argv):
    ap = argparse.ArgumentParser(prog="celltouch predict", description="Segment nuclei in 3D TIFF stacks.")
    ap.add_argument("images", nargs="+", type=Path)
    ap.add_argument("--voxel-size", nargs=3, type=float, default=None, metavar=("Z", "Y", "X"),
                    help="voxel size in um, z first (default: from ImageJ or OME metadata in the file)")
    ap.add_argument("--channel", type=int, default=None,
                    help="nucleus channel of a multichannel/RGB file (default: the only non-empty one)")
    ap.add_argument("--model", default="general", help="general (default), spheroid, or a checkpoint .pt")
    ap.add_argument("--fold", type=int, default=0, help="which fold of a released model")
    ap.add_argument("--diameter", type=float, default=None,
                    help="typical nucleus diameter in um (general models; default 12)")
    ap.add_argument("--out", type=Path, default=Path("celltouch_masks"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--tta", action="store_true", help="mirror test-time augmentation (off in the paper)")
    ap.add_argument("--min-conf", type=float, default=None, help="override the minimum object confidence")
    ap.add_argument("--clip-percentiles", nargs=2, type=float, default=None, metavar=("LO", "HI"),
                    help="intensity clipping before z-scoring (default 0.5 99.5; 0.5 99.99 for sparse volumes)")
    ap.add_argument("--invert", action="store_true", help="dark nuclei on a bright background (e.g. micro-CT)")
    ap.add_argument("--smooth", nargs="?", type=float, const=0.5, default=None, metavar="UM",
                    help="smooth the output masks with a Gaussian of UM microns (default 0.5); off unless given")
    a = ap.parse_args(argv)

    import glob
    import tifffile
    from .api import CellTouch
    from .io import metadata_voxel, read_stack

    # Windows shells do not expand wildcards
    paths = [Path(f) for p in a.images for f in (sorted(glob.glob(str(p))) if glob.has_magic(str(p)) else [p])]
    missing = [p for p in paths if not p.is_file()]
    if missing or not paths:
        sys.exit(f"no such file: {', '.join(map(str, missing or a.images))}")
    voxel = {}
    for p in paths:
        voxel[p] = tuple(a.voxel_size) if a.voxel_size else metadata_voxel(p)
        if voxel[p] is None:
            sys.exit(f"{p}: the file stores no voxel size; give it with --voxel-size Z Y X (in um, z first)")
    over = {} if a.min_conf is None else dict(min_conf=a.min_conf)
    if a.clip_percentiles:
        over["clip_percentiles"] = tuple(a.clip_percentiles)
    if a.invert:
        over["invert"] = True
    if a.smooth:
        over["smooth_um"] = a.smooth
    m = (CellTouch.from_checkpoint(a.model, device=a.device, **over) if a.model.endswith(".pt")
         else CellTouch.from_pretrained(a.model, fold=a.fold, device=a.device, **over))
    print(m)
    a.out.mkdir(parents=True, exist_ok=True)
    for p in paths:
        t = time.perf_counter()
        try:
            img, _, note = read_stack(p, a.channel)
        except ValueError as e:
            sys.exit(str(e))
        src = "" if a.voxel_size else " (from the file's metadata)"
        print(f"{p.name}: {img.shape} {img.dtype}{', ' + note if note else ''}, "
              f"voxel {' x '.join(f'{v:g}' for v in voxel[p])} um{src}")
        lab = m.segment(img, voxel[p], diameter=a.diameter, batch_size=a.batch, tta=a.tta)
        out = a.out / f"{p.stem}_masks.tif"
        tifffile.imwrite(out, lab, compression="zlib")
        print(f"{p.name}: {int(lab.max())} nuclei -> {out} ({time.perf_counter() - t:.0f} s)")


def _export(argv):
    ap = argparse.ArgumentParser(prog="celltouch export")
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--preset", required=True, choices=["general", "native"])
    a = ap.parse_args(argv)
    from .weights import export, sha256
    export(a.checkpoint, a.out, a.preset)
    print(f"wrote {a.out}  sha256 {sha256(a.out)}")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        banner()
        print(__doc__)
        return
    cmd, rest = argv[0], argv[1:]
    if cmd in ("predict", "train") and not {"-h", "--help"} & set(rest):
        banner()
    if cmd == "predict":
        _predict(rest)
    elif cmd == "train":
        from .train import main as run
        run(rest)
    elif cmd == "preprocess":
        from .preprocess import main as run
        run(rest)
    elif cmd == "export":
        _export(rest)
    else:
        sys.exit(f"unknown command {cmd!r}\n{__doc__}")


if __name__ == "__main__":
    main()
