"""Phase 4: run blind judges as isolated headless `claude -p` sessions (12-04, his ask: judges must not read the memory).

Each job is one fresh `claude -p` (model sonnet) started in a neutral working directory with auto memory off, only the
Read and Write tools, and no MCP servers. So the judge's context holds no memory index, no CLAUDE.md and no connectors,
only the delegation line pointing at its prompt file. It runs on the logged-in subscription (no API key in the
environment). Every session's stream-json is kept in <log-dir>/<stage>/<id>.jsonl for the audit; a job is done when its
answer file exists, missing jobs get one retry, and "ALL_END" is the final line of <log-dir>/runner.log.

    uv run python scripts/phase4_headless_judges.py runs/phase4/latent_manifest.tsv --workers 14
"""
import argparse
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

LINE = ("Read the file {p} and carry out the instructions in it exactly. Do not list any directory and do not open any "
        "file other than the two named (this prompt file and the one file it tells you to read); write only your own "
        "answer file.")


def log(path, msg):
    with open(path, "a") as f:
        f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}\n")


def judge(job, cwd, add_dir, log_dir):
    stage, prompt, answer = job
    out = log_dir / stage / f"{'__'.join(Path(prompt).parts[-3:])}.jsonl"  # scorer/dir/file: unique per job
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["claude", "-p", "--model", "sonnet", "--settings", json.dumps({"autoMemoryEnabled": False}),
           "--no-session-persistence", "--tools", "Read,Write", "--strict-mcp-config", "--mcp-config",
           json.dumps({"mcpServers": {}}), "--add-dir", add_dir, "--permission-mode", "acceptEdits",
           "--output-format", "stream-json", "--verbose"]
    with open(out, "w") as f:
        subprocess.run(cmd, input=LINE.format(p=prompt), text=True, stdout=f, stderr=subprocess.STDOUT, cwd=cwd,
                       timeout=900)
    return Path(answer).exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--cwd", type=Path, required=True, help="neutral directory outside any repo")
    ap.add_argument("--add-dir", default="/home/shimin/projects/darkmagic/runs/phase4")
    ap.add_argument("--log-dir", type=Path, default=Path("runs/phase4/latent_logs"))
    a = ap.parse_args()
    a.log_dir.mkdir(parents=True, exist_ok=True)
    runner = a.log_dir / "runner.log"
    jobs = [tuple(l.rstrip("\n").split("\t")) for l in open(a.manifest) if l.strip()]
    for attempt in (1, 2):
        todo = [j for j in jobs if not Path(j[2]).exists()]
        log(runner, f"attempt {attempt}: {len(todo)} of {len(jobs)} jobs to run")
        with ThreadPoolExecutor(a.workers) as ex:  # map submits in manifest order, so stages start in order
            for job, ok in zip(todo, ex.map(lambda j: judge(j, a.cwd, a.add_dir, a.log_dir), todo)):
                log(runner, f"{'ok' if ok else 'MISSING'} {job[0]} {Path(job[1]).stem}")
    left = [j for j in jobs if not Path(j[2]).exists()]
    log(runner, f"ALL_END missing {len(left)}: " + " ".join(Path(j[2]).stem for j in left))


if __name__ == "__main__":
    main()
