import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
EVORGE = ROOT.parent
BACKBONES = ("kgicl", "motif", "trix", "ultra")
SOURCES = json.loads((ROOT / "sources.json").read_text(encoding="utf-8"))["sources"]


def unpack_cache(archive, destination, splits):
    with tarfile.open(archive, mode="r:gz") as cached:
        cached.extractall(destination, filter="data")
    for split in splits:
        require_file(destination / split / "protocol.json")


def require_file(path):
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(path)
    return path


def run_python(backend, entry, options, *, output, dry_run):
    command = [sys.executable, str(entry), *(str(part) for part in options)]
    print(shlex.join(command), flush=True)
    if not dry_run:
        env = os.environ.copy()
        env.setdefault("MAX_JOBS", "2")
        env.setdefault("OMP_NUM_THREADS", "2")
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("TORCH_EXTENSIONS_DIR", str(ROOT / ".torch_extensions" / backend))
        subprocess.run(command, cwd=output, env=env, check=True)
