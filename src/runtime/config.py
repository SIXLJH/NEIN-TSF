"""Resolve experiment presets and arguments."""
import argparse
from copy import deepcopy
from pathlib import Path

from ..data.protocol import dataset_path
from ..layers.bridge_config import normalize_bridge
from .storage import ROOT, read_json

PRESETS = ROOT / "scripts/presets.json"
TRAINING = ROOT / "scripts/training.json"
NATIVE_RECIPES = {"fdrp_chbe_spe": "fdrp_chbe"}


def overlay(base, override):
    result = deepcopy(base)
    for k, v in override.items():
        prev = result.get(k)
        result[k] = overlay(prev, v) if isinstance(prev, dict) and isinstance(v, dict) else deepcopy(v)
    return result


def canonical_name(name, presets):
    names = {k.casefold(): k for k in presets["datasets"]}
    names.update({k.casefold(): v for k, v in presets["aliases"].items()})
    if name.casefold() not in names:
        raise ValueError(f"Unknown dataset {name!r}. Choose from {', '.join(presets['datasets'])}.")
    return names[name.casefold()]


def parser():
    p = argparse.ArgumentParser(description="NEIN-TSF: shared model and fresh-start experiment entry point.")
    p.add_argument("action", choices=("plan", "check", "train", "status", "resume"))
    p.add_argument("dataset", nargs="?")
    p.add_argument("--data-root", type=Path, default=ROOT / "dataset")
    p.add_argument("--data-file", type=Path, help="Explicit CSV, for one dataset.")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--preset-file", type=Path, default=PRESETS, help="Alternative presets.json.")
    p.add_argument("--lookback", type=int)
    p.add_argument("--horizons", nargs="+", help="Forecast horizon: 96.")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--recipe", choices=tuple(NATIVE_RECIPES))
    p.add_argument("--bridge", choices=("on", "off"), help="Light bridge ablation for native recipes.")
    p.add_argument("--output-dir", type=Path, help="Fresh output directory; must not already exist.")
    p.add_argument("--run-dir", type=Path, help="Existing run for status/resume.")
    return p


def _horizons(values, allowed):
    if len(values) == 1 and str(values[0]).casefold() == "all":
        return list(allowed)
    horizons = list(dict.fromkeys(map(int, values)))
    if not horizons or not set(horizons).issubset(allowed):
        raise ValueError(f"Allowed horizons: {allowed}.")
    return horizons


def resolve(args, presets, dataset):
    name = canonical_name(dataset, presets)
    override = presets["datasets"][name]
    profile = overlay(presets["defaults"], override)
    ds = deepcopy(presets["defaults"]["data"])
    for layer in override.get("data_profiles", []):
        ds = overlay(ds, presets["data_profiles"][layer])
    ds = overlay(ds, override["data"])
    if ds["split"]["kind"] == "fixed":
        ds["split"] = {"kind": "fixed", "bounds": ds["split"]["bounds"]}
    lookback = profile["lookback"] if args.lookback is None else args.lookback
    horizons = _horizons(args.horizons or profile["horizons"], presets["allowed_horizons"])
    seeds = profile["seeds"] if args.seeds is None else args.seeds
    if lookback < 2 or not seeds or len(set(seeds)) != len(seeds) or any(
            type(s) is not int or not 0 <= s < 2**32 for s in seeds):
        raise ValueError("Lookback must be >=2 and seeds must be distinct uint32 integers.")
    ds.update(name=name, seq_len=lookback, allowed_pred_len=presets["allowed_horizons"])
    recipe = args.recipe or profile["recipe"]
    spec = dict(dataset=name, lookback=lookback, horizons=horizons, seeds=seeds,
                device=args.device, recipe=recipe, data=ds,
                data_file=str(dataset_path(ds, args.data_root, args.data_file, planning=args.action == "plan")),
                data_sha256=None)
    if recipe in NATIVE_RECIPES:
        light = dict(profile["light_bridge"], seq_len=lookback)
        if args.bridge is not None:
            light["enabled"] = args.bridge == "on"
        if light["enabled"]:
            light = normalize_bridge(light, lookback)
        training = overlay(read_json(TRAINING), profile["training_overrides"])
        training = overlay(training, profile.get("recipe_overrides", {}).get(recipe, {}))
        training.update(dataset=deepcopy(ds), bridge=light, base_recipe=NATIVE_RECIPES[recipe],
                        protocol_version=profile["protocol_version"])
        return dict(spec, training=training)
    raise ValueError(f"Unknown recipe: {recipe}")
