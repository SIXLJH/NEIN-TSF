"""Run internal stages in fresh Python processes and stream their logs."""
import importlib.metadata
import os
import subprocess
import sys

from .storage import ROOT


def configure_runtime_environment():
    os.environ["PYTHONUTF8"] = "1"
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="replace")
            except (OSError, ValueError):
                pass


def installed_versions():
    result = {}
    for name in ("torch", "numpy", "pandas", "scikit-learn", "tqdm"):
        try:
            result[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result[name] = "not installed"
    return result


def module_command(module, *args):
    return [sys.executable, "-u", "-B", "-m", module, *map(str, args)]


def run_stage(label, command, log_path):
    print(f"\n[{label}] Log: {log_path}", flush=True)
    with log_path.open("x", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace", bufsize=1) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            code = process.wait()
    if code:
        raise RuntimeError(f"{label} failed with exit code {code}. See {log_path}.")
