"""k-fold splits, duplicate-safe.

Several volumes in the collection are the *same* image annotated by different
people (verified identical voxel-for-voxel). Keeping every copy around would
count that one image two or three times in whichever fold it lands in, so
``data.duplicate_groups`` declares one canonical annotation per duplicated
image and drops every other member from the pipeline entirely - not just kept
out of the opposite fold, excluded outright.

``data.holdout_stems`` does the same for volumes reserved as an unseen test
set. They are dropped from every fold's train AND val, so no checkpoint is
ever fitted to them and none is ever *selected* on them either - k-fold alone
cannot give that, because every volume is in some fold's validation set and
therefore influences early stopping and checkpoint choice for that fold.

``data.require_voxel_confidence`` drops volumes whose physical voxel size is
not actually known. Every geometric target is measured in a metric taken from
that number, so a volume with only a shape-derived estimate carries targets
built on a guess - fine for a robustness argument, not fine for a claim about
geometry. Give it the list of acceptable ``confidence`` values from
``data/voxel_size_file``; a volume with no derivable ``z_over_xy`` is dropped
whatever its label says.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from .config import load_config
from .voxel_size import load as load_voxel_table


def excluded_stems(duplicate_groups):
    """Every declared duplicate other than the one kept as canonical."""
    excluded = set()
    for group in duplicate_groups:
        excluded.update(group["exclude"])
    return excluded


def make_folds(stems, n_folds, seed):
    """Balance volumes across folds, one at a time.

    Ties (all volumes count equally here) are broken by a seeded shuffle of
    the fold order so the result is deterministic but not always fold 0.
    """
    rng = np.random.default_rng(seed)
    tie_break = {fold: rank for rank, fold in enumerate(rng.permutation(n_folds))}
    folds = [[] for _ in range(n_folds)]
    for stem in sorted(stems):
        target = min(range(n_folds), key=lambda f: (len(folds[f]), tie_break[f]))
        folds[target].append(stem)
    return folds


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--set", nargs="*", default=[], dest="overrides")
    args = parser.parse_args(argv)

    cfg = load_config(args.config, args.overrides)
    cache_dir = Path(cfg.data.cache_dir)
    all_stems = sorted(p.stem for p in cache_dir.glob("*.json"))
    if not all_stems:
        raise SystemExit(f"no preprocessed volumes in {cache_dir}; run preprocess first")

    excluded = excluded_stems(cfg.data.duplicate_groups) & set(all_stems)
    stems = [s for s in all_stems if s not in excluded]
    if excluded:
        print(f"excluding {len(excluded)} duplicate volume(s): {sorted(excluded)}")

    accepted = cfg.data.get("require_voxel_confidence")
    if accepted:
        accepted = set(accepted)
        table = load_voxel_table(cfg.data.get("voxel_size_file"))
        dropped = []
        for stem in list(stems):
            entry = table.get(stem) or {}
            ratio, confidence = entry.get("z_over_xy"), entry.get("confidence")
            if ratio is None:
                dropped.append((stem, "no measured z_over_xy"))
            elif confidence not in accepted:
                dropped.append((stem, f"confidence {confidence!r}"))
        drop = {s for s, _ in dropped}
        stems = [s for s in stems if s not in drop]
        print(f"requiring voxel confidence in {sorted(accepted)}: "
              f"dropped {len(dropped)} of {len(dropped) + len(stems)} volume(s)")
        for stem, why in dropped:
            print(f"  - {stem[:56]:56s} {why}")

    holdout = set(cfg.data.get("holdout_stems") or ())
    missing = holdout - set(all_stems)
    if missing:
        raise SystemExit(f"holdout_stems not present in the cache: {sorted(missing)}")
    if holdout:
        stems = [s for s in stems if s not in holdout]
        print(f"HELD OUT of every fold (unseen test): {sorted(holdout)}")

    folds = make_folds(stems, cfg.data.n_folds, cfg.data.seed)

    splits = []
    for fold_index in range(cfg.data.n_folds):
        val = folds[fold_index]
        train = [s for f, members in enumerate(folds) if f != fold_index
                 for s in members]
        splits.append({"fold": fold_index, "train": train, "val": val})
        print(f"fold {fold_index}: {len(train)} train / {len(val)} val -> {val}")

    out = Path(cfg.data.splits_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(splits, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
