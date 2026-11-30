"""Config loading: YAML, with `include:` composition and `${a.b}` references.

A config is a plain nested dict wrapped so `cfg.train.patch_size` works. Two
things happen before it is handed over:

* **`include:`** names other config files, resolved relative to the including
  file. They are merged in order, and the including file wins every collision,
  so a config reads as "the dataset, except for these differences". Nesting is
  allowed; a cycle is an error rather than a hang.
* **`${a.b.c}`** in any string is replaced by that key's value from the merged
  config. A value that is *exactly* one reference keeps the referenced type
  (so `${paths.work}` can name a list); a reference inside a longer string
  substitutes textually.

Order matters: references are resolved *after* command-line overrides, so
`--set paths.work=/elsewhere` moves every path derived from it. Anything that
applies overrides itself, later, should call `resolve_references` afterwards.

The resolved dict is what gets written into a run directory and stored in a
checkpoint, so nothing downstream ever sees an include or a reference.
"""

import re
from pathlib import Path

import yaml

REFERENCE = re.compile(r"\$\{([A-Za-z0-9_.]+)\}")


class Config(dict):
    """dict with attribute access, applied recursively."""

    def __getattr__(self, key):
        try:
            value = self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc
        if isinstance(value, dict) and not isinstance(value, Config):
            # store the wrapped section back, so `cfg.data["key"] = v` writes into
            # this config instead of into a throwaway copy
            value = self[key] = Config(value)
        return value

    def __setattr__(self, key, value):
        self[key] = value


def plain(value):
    """The config as plain dicts, for anything that serialises it (checkpoints, YAML)."""
    if isinstance(value, dict):
        return {k: plain(v) for k, v in value.items()}
    if isinstance(value, list):
        return [plain(v) for v in value]
    return value


# sections accessed by attribute are stored back as Config, so a dump of the whole
# config meets them; write them as the plain mappings they are
yaml.SafeDumper.add_representer(Config, lambda dumper, data: dumper.represent_dict(data))


def merge(base, overlay):
    """Recursive dict merge; `overlay` wins. Lists and scalars replace."""
    out = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge(out[key], value)
        else:
            out[key] = value
    return out


def _read(path, seen):
    """One YAML file plus everything it includes, merged, includes first."""
    path = Path(path).resolve()
    if path in seen:
        chain = " -> ".join(p.name for p in (*seen, path))
        raise ValueError(f"include cycle: {chain}")
    raw = yaml.safe_load(path.read_text()) or {}
    includes = raw.pop("include", [])
    if isinstance(includes, str):
        includes = [includes]
    merged = {}
    for name in includes:
        merged = merge(merged, _read(path.parent / name, (*seen, path)))
    return merge(merged, raw)


def lookup(cfg, dotted):
    node = cfg
    for part in dotted.split("."):
        try:
            node = node[part]
        except (KeyError, TypeError) as exc:
            raise KeyError(f"${{{dotted}}} does not resolve") from exc
    return node


def resolve_references(cfg, depth=8):
    """Substitute every `${a.b}` in place, following chains of references."""
    def sub(value):
        if isinstance(value, dict):
            return {k: sub(v) for k, v in value.items()}
        if isinstance(value, list):
            return [sub(v) for v in value]
        if not isinstance(value, str):
            return value
        whole = REFERENCE.fullmatch(value)
        if whole:                       # a lone reference keeps its own type
            return lookup(cfg, whole.group(1))
        return REFERENCE.sub(lambda m: str(lookup(cfg, m.group(1))), value)

    for _ in range(depth):
        resolved = sub(cfg)
        if resolved == cfg:
            return cfg
        cfg.clear()
        cfg.update(resolved)
    raise ValueError("references still unresolved after 8 passes - a cycle?")


def apply_overrides(cfg, overrides):
    """Apply `a.b.c=value` strings in place; values are parsed as YAML."""
    for override in overrides or []:
        key, _, raw = override.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for part in parents:
            node = node[part]
        node[leaf] = yaml.safe_load(raw)
    return cfg


def load_config(path, overrides=None):
    """Load a YAML config: includes merged, overrides applied, refs resolved."""
    cfg = Config(_read(path, ()))
    apply_overrides(cfg, overrides)
    return resolve_references(cfg)
