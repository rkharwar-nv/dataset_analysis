"""Detached, resumable experiment queue.

Reads scripts/steps.txt on every iteration ("name | venv | command" per line, '#' comments,
a line "END" means "after the last step, build the report and exit"). Steps that finished
are recorded in results/.done/ and never re-run; a failed step is retried once.
Progress is written to results/STATUS.md.

launch: setsid nohup python scripts/run_all.py > results/run_all.log 2>&1 < /dev/null &
"""

from __future__ import annotations

import datetime as dt
import os
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = ROOT / "scripts" / "steps.txt"
DONE = ROOT / "results" / ".done"
LOGS = ROOT / "results" / "logs"
STATUS = ROOT / "results" / "STATUS.md"
VENVS = {"proj": os.environ.get("KUMO_PYTHON", str(ROOT / ".venv" / "bin" / "python")),
         "sdm": os.environ.get("KUMO_FORECAST_PYTHON", str(Path.home() / "learning_kumo" / ".venv" / "bin" / "python"))}
DONE.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

state: dict[str, dict] = {}
started = time.time()


def env_with_key() -> dict:
    env = dict(os.environ)
    env_file = Path.home() / ".env"
    if env.get("BUILD_NVIDIA_API_KEY") or not env_file.exists():
        env["PYTHONUNBUFFERED"] = "1"
        return env
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if line.startswith("export BUILD_NVIDIA_API_KEY="):
            env["BUILD_NVIDIA_API_KEY"] = line.split("=", 1)[1].strip().strip('"').strip("'")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def read_steps():
    steps, end = [], False
    for line in STEPS.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line == "END":
            end = True
            continue
        name, venv, cmd = (x.strip() for x in line.split("|", 2))
        steps.append((name, venv, cmd))
    return steps, end


def mem() -> str:
    info = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
    gb = lambda k: int(info[k].split()[0]) / 1e6  # noqa: E731
    return f"RAM available {gb('MemAvailable'):.1f} GB, swap free {gb('SwapFree'):.1f} GB"


def write_status(current: str | None):
    steps, end = read_steps()
    rows = []
    for name, _, _ in steps:
        s = state.get(name, {})
        status = "done" if (DONE / name).exists() else s.get("status", "queued")
        rows.append(f"| {name} | {status} | {s.get('minutes', '')} | {s.get('note', '')} |")
    STATUS.write_text("\n".join([
        "# Run status", "",
        f"Updated {dt.datetime.now():%Y-%m-%d %H:%M:%S}. Running for {(time.time() - started) / 60:.0f} min. {mem()}.",
        f"Current step: {current or 'none'}. Queue closed: {'yes' if end else 'no (more steps may be added)'}.", "",
        "| step | status | minutes | note |", "|---|---|---|---|", *rows, "",
        "Logs: results/logs/<step>.log", ""]))


def run(name, venv, cmd):
    log = LOGS / f"{name}.log"
    t0 = time.time()
    state[name] = {"status": "running"}
    write_status(name)
    with log.open("a") as fh:
        fh.write(f"\n===== {dt.datetime.now()} {cmd}\n")
        fh.flush()
        rc = subprocess.call(f"{VENVS[venv]} {cmd}", shell=True, cwd=ROOT / "scripts", env=env_with_key(),
                             stdout=fh, stderr=subprocess.STDOUT)
    minutes = round((time.time() - t0) / 60, 1)
    return rc, minutes, log


def tail_error(log: Path) -> str:
    lines = [l for l in log.read_text(errors="ignore").splitlines() if l.strip() and "Warning" not in l]
    return (lines[-1] if lines else "")[:160].replace("|", "/")


def main():
    attempts: dict[str, int] = {}
    while True:
        steps, end = read_steps()
        todo = [s for s in steps if not (DONE / s[0]).exists() and attempts.get(s[0], 0) < 2]
        if not todo:
            write_status(None)
            if end:
                if not (DONE / "_report").exists():
                    rc, minutes, log = run("_report", "proj", "make_report.py")
                    if rc == 0:
                        (DONE / "_report").touch()
                write_status(None)
                return
            time.sleep(60)
            continue
        name, venv, cmd = todo[0]
        attempts[name] = attempts.get(name, 0) + 1
        rc, minutes, log = run(name, venv, cmd)
        if rc == 0:
            (DONE / name).touch()
            state[name] = {"status": "done", "minutes": minutes}
        else:
            final = attempts[name] >= 2
            state[name] = {"status": "FAILED" if final else "failed, will retry", "minutes": minutes,
                           "note": tail_error(log)}
        write_status(None)


if __name__ == "__main__":
    if shutil.which("nproc"):
        pass
    main()
