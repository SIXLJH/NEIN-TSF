"""Dataset paths and chronological splits."""
from pathlib import Path


def split_bounds(settings, rows):
    if settings["kind"] == "fixed":
        train, val, test = settings["bounds"]
    elif settings["kind"] == "fraction":
        train = int(rows * settings["train"])
        val = rows - int(rows * settings["test"])
        test = rows
    else:
        raise ValueError("Unknown split policy.")
    if not (0 < train < val < test <= rows):
        raise ValueError(f"Split {(train, val, test)} is incompatible with {rows} CSV rows.")
    return train, val, test


def window_borders(settings, rows, lookback, horizon):
    train, val, test = split_bounds(settings, rows)
    borders = dict(train=(lookback, train - horizon + 1),
                   validation=(train, val - horizon + 1), test=(val, test - horizon + 1))
    if any(stop <= start for start, stop in borders.values()):
        raise ValueError("Split is too short for the requested lookback and horizon.")
    return borders


def window_counts(settings, rows, lookback, horizon):
    return {k: stop - start for k, (start, stop) in window_borders(settings, rows, lookback, horizon).items()}


def dataset_path(spec, data_root, override, *, planning=False):
    root = Path(data_root).expanduser().resolve()
    if override is not None:
        path = Path(override).expanduser().resolve()
        if not planning and not path.is_file():
            raise FileNotFoundError(f"No CSV at {path}")
        return path
    names = {n.casefold() for n in spec["filenames"]}
    folders = [root, *(root / d for d in spec.get("subdirectories", []))]
    found = sorted({p.resolve() for folder in folders if folder.is_dir()
                    for p in folder.iterdir() if p.is_file() and p.name.casefold() in names})
    if len(found) == 1:
        return found[0]
    if len(found) > 1:
        raise ValueError(f"Multiple CSV candidates: {found}. Set --data-file explicitly.")
    if planning:
        return root / spec["filenames"][0]
    raise FileNotFoundError(f"Put one of {spec['filenames']} under {root}, or pass --data-file.")
