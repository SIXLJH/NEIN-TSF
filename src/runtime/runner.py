"""Execute configured recipes and export a common validation/test table."""
from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

from .config import parser, resolve
from .metrics import atomic, write_csv
from .process import configure_runtime_environment
from .records import file_lock
from .storage import ROOT, code_digest, digest_file, json_digest, protect_output, read_json, write_json


SCHEMA = "nein_tsf_etth1_v1"
FIELDS = ("dataset", "recipe", "model", "lookback", "horizon", "seed", "test_scope", "test_windows",
          "val_mse", "val_mae", "test_mse", "test_mae", "base_test_mse", "base_test_mae", "selected_epoch")


def utc():
    return datetime.now(timezone.utc).isoformat()


def assert_device(request):
    import torch
    device = torch.device(request)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"No CUDA device for {request}. Activate a CUDA-enabled environment.")
        name = torch.cuda.get_device_name(device)
        print(f"[DEVICE] {device}: {name} | Torch {torch.__version__}", flush=True)
    elif device.type != "cpu":
        raise ValueError("Use cpu or a CUDA device.")


def check_task(spec):
    import torch
    from ..data.windows import load_series

    horizon, seed = max(spec["horizons"]), spec["seeds"][0]
    path = Path(spec["data_file"])
    cfg = spec["training"]
    receipt = load_series(path, cfg["dataset"], horizon)[-1]
    print(f"[DATA] {spec['dataset']} {receipt['windows']}", flush=True)
    from ..training.probe import check
    check(cfg, spec["device"], seed, horizon)


def task_dir(root, spec):
    return root / spec["dataset"].lower()


def evidence_rows(spec, root):
    from .evidence_runner import job_name, run, verify_done
    manifest = run(spec, root)
    if manifest["status"] != "completed":
        raise ValueError("SPE run is not complete.")
    for h in spec["horizons"]:
        for seed in spec["seeds"]:
            name = job_name(manifest, h, seed)
            job = root / name
            verify_done(job / "01_base_done.json", manifest, h, seed)
            verify_done(job / "02_evidence_done.json", manifest, h, seed)
            evidence = manifest["jobs"][name]["evidence_directory"]
            path = job / evidence / "results"
            info = read_json(path / "final_summary.json")
            windows = read_json(path / "data_manifest.json")["windows"]
            model = "nein_tsf_bridge_spe" if spec["training"]["bridge"]["enabled"] else "nein_tsf_spe"
            yield dict(dataset=spec["dataset"], recipe=spec["recipe"], model=model,
                       lookback=spec["lookback"], horizon=h, seed=seed, test_scope="full",
                       test_windows=windows["test"], val_mse=info["validation_mse"],
                       val_mae=info["validation_mae"], test_mse=info["test_mse"], test_mae=info["test_mae"],
                       base_test_mse=info["base_test_mse"], base_test_mae=info["base_test_mae"],
                       selected_epoch=info["best_epoch_by_forward_validation"])


def execute(spec, root, *, resuming):
    if digest_file(spec["data_file"]) != spec["data_sha256"]:
        raise ValueError(f"The CSV changed since planning: {spec['dataset']}.")
    folder = task_dir(root, spec)
    folder.mkdir(exist_ok=True)
    task_path = folder / "task.json"
    if task_path.is_file():
        if not resuming or read_json(task_path) != spec:
            raise ValueError("Existing task has different settings; use a fresh output.")
    else:
        write_json(task_path, spec)
    return list(evidence_rows(spec, folder))


def publish(root, tasks, rows):
    if not rows:
        return
    table = root / "metrics.csv"
    write_csv(table, rows, FIELDS)
    lines = []
    for s in tasks:
        for horizon in s["horizons"]:
            for seed in s["seeds"]:
                all_scores = [r for r in rows if (r["dataset"], r["horizon"], r["seed"]) ==
                              (s["dataset"], horizon, seed)]
                if not all_scores:
                    continue
                primary = [r for r in all_scores if r["test_scope"] == "full"]
                if len(primary) != 1:
                    raise ValueError("Each completed job must have exactly one primary full-test result.")
                options = s["training"]
                line = dict(primary[0], parameters=options, device=s["device"],
                            data_sha256=s["data_sha256"], comparisons=[r for r in all_scores if r not in primary])
                lines.append(json.dumps(line, ensure_ascii=False, allow_nan=False, separators=(",", ":")))
    atomic(root / "experiments.txt", lambda p: p.write_text("\n".join(lines) + "\n", encoding="utf-8"))
    print(f"[RESULTS] {table}\n[TXT] {root / 'experiments.txt'}", flush=True)


def status(root, receipt):
    print(f"[RUN] {root}\n[STATUS] {receipt['status']}")
    if receipt.get("current_dataset"):
        print("[CURRENT]", receipt["current_dataset"])
    if receipt.get("error"):
        print("[LAST ERROR]", receipt["error"])
    for name in receipt.get("completed_datasets", []):
        print("[COMPLETE]", name)
    if receipt.get("current_dataset"):
        sub = root / receipt["current_dataset"].lower()
        snapshots = sorted(sub.glob("h*/0*/status.json"), key=lambda p: p.stat().st_mtime)
        if snapshots:
            print("[FORECAST STAGE]", snapshots[-1].relative_to(root), read_json(snapshots[-1]))
        state = sub / "run_manifest.json"
        if state.is_file():
            jobs = read_json(state)["jobs"]
            print("[SPE JOBS]", {k: (v["status"], v.get("current_stage")) for k, v in jobs.items()})
    if (root / "metrics.csv").is_file():
        print("[RESULTS]", root / "metrics.csv")


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    configure_runtime_environment()
    resuming = a.action == "resume"
    if resuming or a.action == "status":
        if a.run_dir is None:
            recent = sorted((ROOT / "runs").glob("*/release_run.json"), key=lambda item: item.stat().st_mtime)
            if not recent or resuming:
                p.error("Specify --run-dir for an existing run.")
            a.run_dir = recent[-1].parent
        root = a.run_dir.resolve()
        receipt = read_json(root / "release_run.json")
        if receipt.get("schema") != SCHEMA:
            p.error("Use a run created by this release.")
        if a.action == "status":
            status(root, receipt)
            return
        if receipt["source_sha256"] != code_digest() or receipt["task_sha256"] != json_digest(receipt["tasks"]):
            p.error("Resume requires the same code and effective configuration.")
        if receipt["status"] == "completed":
            p.error("This run is already complete.")
        tasks = receipt["tasks"]
    else:
        presets = read_json(a.preset_file)
        try:
            tasks = [resolve(a, presets, a.dataset or "ETTh1")]
        except (ValueError, FileNotFoundError) as e:
            p.error(str(e))
        if a.action == "plan":
            print(json.dumps(tasks[0], indent=2))
            return
        assert_device(a.device)
        if a.action == "check":
            check_task(tasks[0])
            return
        for spec in tasks:
            spec["data_sha256"] = digest_file(spec["data_file"])
        tag = tasks[0]["dataset"].lower()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        root = protect_output(a.output_dir or ROOT / "runs" / f"{tag}_{stamp}_{uuid4().hex[:6]}")
        root.mkdir(parents=True, exist_ok=False)
        receipt = dict(schema=SCHEMA, source_sha256=code_digest(), task_sha256=json_digest(tasks),
                       tasks=tasks, status="planned", started_utc=utc(),
                       external_checkpoints=False, selection_uses_test=False, completed_datasets=[])
        write_json(root / "release_run.json", receipt)

    print("[RUN]", root, flush=True)
    with file_lock(root / ".release.lock"):
        rows = []
        try:
            for spec in tasks:
                if resuming:
                    assert_device(spec["device"])
                receipt.update(status="running", current_dataset=spec["dataset"], error=None)
                write_json(root / "release_run.json", receipt)
                rows.extend(execute(spec, root, resuming=resuming))
                if spec["dataset"] not in receipt["completed_datasets"]:
                    receipt["completed_datasets"].append(spec["dataset"])
                publish(root, tasks, rows)
            receipt.update(status="completed", current_dataset=None, finished_utc=utc())
        except BaseException as exc:
            receipt.update(status="failed", error=repr(exc))
            raise
        finally:
            write_json(root / "release_run.json", receipt)
