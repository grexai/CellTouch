<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/logo_dark.svg">
    <img src="docs/logo.svg" alt="CellTouch" width="520">
  </picture>
</p>

# CellTouch

3D nucleus instance segmentation for dense, anisotropically sampled 3D cell cultures (spheroids, organoids).
Besides the foreground and a flow field, the network predicts a **contact channel** that marks only the
surfaces where two nuclei touch. Carving that surface out of the foreground separates touching nuclei
directly from the network output, without seeds or watershed.

<p align="center">
  <img src="docs/spheroid.gif" alt="A light-sheet spheroid segmented by CellTouch, rotating with a moving half cut" width="640">
</p>

## Results

On the paper's test sets the released `general` model gives the best mean AP on six of seven, against
StarDist-3D, Cellpose-SAM (2.5D and 3D), Omnipose and NucVerse3D.
The gain is largest at strict overlap (F1 at IoU 0.75), so the outlines of touching nuclei are more accurate,
not just the counts.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/results_dark.gif">
    <img src="docs/results.gif" alt="Mean AP and F1 at IoU 0.75 of the released CellTouch general model and of the best other method on each test set. CellTouch is higher on MaCS, LSS, BlastoSPIM 1.0 and 2.0, NucMM-Z and C. elegans, and lower on NucMM-M." width="880">
  </picture>
</p>

<p align="center">
  <img src="docs/blastospim2.gif" alt="BlastoSPIM 2.0 mouse blastocyst segmented by CellTouch" width="290">
  <img src="docs/zebrafish.gif" alt="NucMM-Z zebrafish electron microscopy crop segmented by CellTouch" width="290">
  <img src="docs/celegans.gif" alt="C. elegans embryo segmented by CellTouch" width="290">
</p>

## Install

```bash
pip install git+https://github.com/grexai/CellTouch
```

Python ≥ 3.10 and PyTorch ≥ 2.4. A CUDA GPU is recommended; the CPU works for small volumes.

## Segment

Command line, one or more TIFF stacks in (z, y, x) order, voxel size in µm with z first:

```bash
celltouch predict spheroid.tif --voxel-size 2 0.144 0.144
celltouch predict *.tif --voxel-size 2 0.144 0.144 --model spheroid --out masks/
```

Python:

```python
import tifffile
from celltouch import CellTouch

model = CellTouch.from_pretrained("general")              # downloaded once, then cached
labels = model.segment(tifffile.imread("spheroid.tif"), voxel_size=(2.0, 0.144, 0.144))
```

`labels` is an instance mask on the input grid (0 = background, 1..N = nuclei).

### Models

| name | trained on | grid it runs on | use for |
|---|---|---|---|
| `general` | in-house light-sheet spheroids + BlastoSPIM 1.0/2.0, NucMM-Z/M, *C. elegans* | isotropic, resampled so a nucleus spans ~24 voxels | most data; set `--diameter` (µm) if nuclei are not ~12 µm |
| `spheroid` | in-house light-sheet spheroids only | native anisotropic grid | light-sheet spheroids similar to the training data (the paper's in-house model; `inhouse` also works) |

Each model was trained in three cross-validation folds; `--fold` (`fold=`) selects one, fold 0 by default.

### Settings

The decoder settings were chosen on validation volumes and are stored in each checkpoint. Any of them can be
overridden, e.g. `CellTouch.from_pretrained("general", min_conf=0.5)`:

| setting | meaning |
|---|---|
| `foreground_threshold`, `contact_threshold` | probability thresholds of the two channels |
| `min_voxels`, `min_frac` | minimum object size (voxels on the model grid / fraction of the median object) |
| `min_conf` | minimum mean foreground probability of an object |
| `clip_percentiles` | intensity clipping before z-scoring, per volume (default 0.5 and 99.5, `--clip-percentiles`) |
| `invert` | invert intensities first, for dark nuclei on a bright background (`--invert`) |
| `smooth_um` | smooth the output masks per nucleus, in µm (`--smooth`, 0.5 µm; off by default, as in the paper) |
| `tile_step` | sliding-window step as a fraction of the patch |

Test-time augmentation is off by default (`--tta` turns it on); all results in the paper are without it.

**Sparse volumes.** When nuclei fill only a few percent of the volume (whole embryos, small aggregates in a
large field), clipping at p99.5 saturates many nucleus voxels. Use `--clip-percentiles 0.5 99.99` there.

### Reproducing the paper

The paper normalised each dataset as below; with these settings and fold 0, `celltouch predict` gives the
paper's masks.

| data | settings |
|---|---|
| in-house spheroids, *C. elegans*, NucMM-Z | default |
| NucMM-M (micro-CT) | `--invert` |
| Axial Sampling Dataset (Z-step stacks) | `--clip-percentiles 0.5 99.99` |
| BlastoSPIM 1.0/2.0 | `--clip-percentiles 0.5 99.99`, on the embryo's bounding box + 10 µm (the frames are ~99.8% empty) |

## Train on your own data

```bash
celltouch preprocess --config my_config.yaml      # images/ + masks/ -> training cache with flow and contact targets
celltouch train --config my_config.yaml --fold 0
celltouch export runs/fold0/last.pt my_model.pt --preset general
celltouch predict new.tif --voxel-size 1 0.5 0.5 --model my_model.pt
```

Start from `src/celltouch/configs/general.yaml` (isotropic grid) or `native.yaml` (anisotropic light-sheet
grid); these are the configurations used in the paper.

## Paper

Code, data links and scripts that reproduce every figure and table of the paper:
<https://github.com/grexai/CellTouch-paper>

Annotated in-house volumes (MaCS, LSS and the Axial Sampling Dataset): <https://doi.org/10.5281/zenodo.24563346>

If you use CellTouch, please cite:

> I. Grexa, B. Marton, C. Molnar, E. Recsanyi, A. Diosdi, P. Horvath. CellTouch: Learning to separate touching
> nuclei in anisotropic 3D cell cultures. bioRxiv (2026). <https://doi.org/10.64898/2026.11.27.769674>

```bibtex
@article{grexa2026celltouch,
  author  = {Grexa, I. and Marton, B. and Molnar, C. and Recsanyi, E. and Diosdi, A. and Horvath, P.},
  title   = {{CellTouch}: Learning to separate touching nuclei in anisotropic {3D} cell cultures},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.11.27.769674},
  url     = {https://www.biorxiv.org/content/10.64898/2026.11.27.769674v1}
}
```

## License

Free for non-commercial use: research, teaching and personal projects. The code is under the
[PolyForm Noncommercial License 1.0.0](LICENSE), and the [model weights](https://huggingface.co/grexai/Celltouch)
are under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). For commercial use, contact the authors.
