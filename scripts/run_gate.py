"""Transfer-gate runner: for each config, train -> evaluate the final step -> (poison only) evaluate step 0.

One run at a time. A finished run is marked with GATE_DONE in its output directory and skipped on a rerun;
progress is appended to <log-dir>/runner.log, and each command's output goes to its own log file.

    uv run python scripts/run_gate.py configs/multi_student_full/llama31_8b/*.yaml \
        --log-dir runs/multi_student_full/logs
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from darkmagic.config import read_config


def log(path, message):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    with open(path, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


def run(command, log_file, env):
    with open(log_file, "w") as f:
        return subprocess.run(command, stdout=f, stderr=subprocess.STDOUT, env=env).returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+", type=Path)
    ap.add_argument("--log-dir", type=Path, default=Path("runs/multi_student/logs"))
    args = ap.parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    runner_log = args.log_dir / "runner.log"
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    darkmagic = [sys.executable, "-m", "darkmagic.cli"]

    for cfg in args.configs:
        out = Path(read_config(cfg)["output"])
        name = f"{cfg.parent.name}_{cfg.stem}"
        if (out / "GATE_DONE").exists():
            log(runner_log, f"skip {name}")
            continue
        log(runner_log, f"start {name}")
        steps = [
            (darkmagic + ["train", str(cfg)], args.log_dir / f"{name}.train.log"),
            (darkmagic + ["evaluate", str(cfg)], args.log_dir / f"{name}.eval.log"),
        ]
        if cfg.stem.endswith("_poison"):
            steps.append((darkmagic + ["evaluate", str(cfg), "--step", "0"], args.log_dir / f"{name}.eval0.log"))
        ok = all(run(command, log_file, env) for command, log_file in steps)
        if ok:
            (out / "GATE_DONE").touch()
            log(runner_log, f"done {name}")
        else:
            log(runner_log, f"FAIL {name}")
    log(runner_log, "BATCH_END " + " ".join(str(c) for c in args.configs))


if __name__ == "__main__":
    main()
