"""Soak sampler: watches the Julius service for hours or days and reports CPU, memory, restarts, crashes and every logged problem.

    python -m julius.service.soak install     start sampling every 60 s in the background (its own launchd agent, com.julius.soak; read-only, never touches the service)
    python -m julius.service.soak status      is it running, how many samples
    python -m julius.service.soak report      summary of everything sampled so far (or --since 2026-11-06T18:00)
    python -m julius.service.soak uninstall   stop sampling and remove the agent (the samples in ~/Library/Logs/Julius/soak.jsonl stay until you delete them)
    python -m julius.service.soak run         the sampling loop itself (what the agent runs)

Samples: pid, launchd state and run counter (a changed pid or a higher run counter is a restart), CPU % over the last interval (service process and its children),
resident memory, threads, open files, free disk. Problems come from julius.service.logscan (log categories, tracebacks in launchd stderr)."""

import argparse
import contextlib
import json
import os
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from julius import platforms
from julius.paths import REPO_ROOT
from julius.platforms.base import Job

ROOT = REPO_ROOT
LOG_DIR = platforms.current().folders.logs()
SAMPLES = LOG_DIR / "soak.jsonl"
LABEL = "com.julius.soak"
PLIST = platforms.current().services.definition_path(LABEL)
SERVICE = "com.julius.assistant"
PY = sys.executable


def _domain() -> str:
    return f"gui/{os.getuid()}"


def service_state(runner: Callable = subprocess.run) -> Any:
    r = runner(platforms.current().services.describe(SERVICE), capture_output=True, text=True)
    out = {"loaded": r.returncode == 0}
    for line in (r.stdout or "").splitlines():
        line = line.strip()
        for key in ("state", "pid", "runs", "last exit code"):
            if line.startswith(key + " ="):
                out[key.replace(" ", "_")] = line.split("=", 1)[1].strip()
    return out


class Sampler:
    def __init__(self, psutil_module: Any | None = None) -> None:
        import psutil

        self.ps = psutil_module or psutil
        self.last = None  # (pid, cpu_seconds, wall)

    def sample(self, state: dict[str, str] | None = None) -> dict[str, str | float | int]:
        state = state if state is not None else service_state()
        now = time.time()
        row = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "t": round(now, 1),
            "state": state.get("state", "missing"),
            "runs": state.get("runs"),
            "pid": None,
        }
        try:
            pid = int(state.get("pid")) if state.get("pid") else None
        except ValueError:
            pid = None
        row["pid"] = pid
        if pid:
            try:
                p = self.ps.Process(pid)
                procs = [p] + p.children(recursive=True)
                cpu = sum(sum(x.cpu_times()[:2]) for x in procs if x.is_running())
                row["rss_mb"] = round(
                    sum(x.memory_info().rss for x in procs if x.is_running()) / 1e6, 1
                )
                row["threads"] = sum(x.num_threads() for x in procs if x.is_running())
                try:
                    row["open_files"] = len(p.open_files())
                except Exception:
                    row["open_files"] = None
                if self.last and self.last[0] == pid and now > self.last[2]:
                    row["cpu_pct"] = round(100 * (cpu - self.last[1]) / (now - self.last[2]), 1)
                self.last = (pid, cpu, now)
            except (self.ps.NoSuchProcess, self.ps.AccessDenied):
                row["gone"] = True
                self.last = None
        else:
            self.last = None
        with contextlib.suppress(Exception):
            row["disk_free_gb"] = round(self.ps.disk_usage("/").free / 1e9, 1)
        return row


def run(interval: int = 60, path: str | Path = SAMPLES, limit_hours: Any | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    s = Sampler()
    started = time.time()
    while True:
        row = s.sample()
        with path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        if limit_hours and time.time() - started > limit_hours * 3600:
            return
        time.sleep(interval)


def load(path: str | Path = SAMPLES, since: Any | None = None) -> Any:
    rows = []
    if Path(path).exists():
        for line in Path(path).read_text().splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if since and r["ts"] < since:
                continue
            rows.append(r)
    return rows


def _restarts_and_down(rows: list[dict[str, str | float | int | None]]) -> tuple[int, int]:
    """(pid changes seen, samples taken while the service was down)."""
    restarts, down, prev_pid = 0, 0, None
    for r in rows:
        if r["pid"] and prev_pid and r["pid"] != prev_pid:
            restarts += 1
        if r["pid"]:
            prev_pid = r["pid"]
        if not r["pid"] or r.get("gone"):
            down += 1
    return restarts, down


def _memory_slope(
    rows: list[dict[str, str | float | int | None]], rss: list[tuple[float, int]]
) -> float:
    """MB per hour within the longest run of one pid, so a restart does not look like a leak."""
    if len(rss) <= 5:
        return None
    by_pid = {}
    for r in rows:
        if r.get("rss_mb") and r["pid"]:
            by_pid.setdefault(r["pid"], []).append((r["t"], r["rss_mb"]))
    longest = max(by_pid.values(), key=len)
    if len(longest) <= 5:
        return None
    xs = [(t - longest[0][0]) / 3600 for t, _ in longest]
    ys = [m for _, m in longest]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return (
        round(sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=False)) / den, 2)
        if den
        else 0.0
    )


def _cpu_stats(cpu: list[float]) -> dict[str, float]:
    if not cpu:
        return None
    return {
        "mean": round(statistics.mean(cpu), 1),
        "p95": round(sorted(cpu)[int(0.95 * (len(cpu) - 1))], 1),
        "max": max(cpu),
    }


def _rss_stats(
    rows: list[dict[str, str | float | int | None]], rss: list[tuple[float, int]]
) -> dict[str, float | int | None]:
    if not rss:
        return None
    return {
        "min": min(m for _, m in rss),
        "max": max(m for _, m in rss),
        "last": rss[-1][1],
        "trend_mb_per_hour": _memory_slope(rows, rss),
    }


def summarize(
    rows: list[dict[str, str | float | int | None]], interval: int = 60
) -> dict[str, Any]:
    """Restarts, gaps, CPU and memory statistics, and the memory trend (MB per hour, least squares over samples with a stable pid)."""
    if not rows:
        return {"samples": 0}
    restarts, down = _restarts_and_down(rows)
    runs = [int(r["runs"]) for r in rows if r.get("runs") and str(r["runs"]).isdigit()]
    gaps = [b["t"] - a["t"] for a, b in zip(rows, rows[1:], strict=False)]
    cpu = [r["cpu_pct"] for r in rows if r.get("cpu_pct") is not None]
    rss = [(r["t"], r["rss_mb"]) for r in rows if r.get("rss_mb")]
    return {
        "samples": len(rows),
        "from": rows[0]["ts"],
        "to": rows[-1]["ts"],
        "hours": round((rows[-1]["t"] - rows[0]["t"]) / 3600, 2),
        "restarts_seen": restarts,
        "run_counter_delta": (max(runs) - min(runs)) if runs else None,
        "samples_without_service": down,
        "longest_sampler_gap_s": round(max(gaps), 0) if gaps else 0,
        "cpu_pct": _cpu_stats(cpu),
        "rss_mb": _rss_stats(rows, rss),
        "threads_max": max((r.get("threads") or 0) for r in rows),
        "open_files_max": max((r.get("open_files") or 0) for r in rows),
        "disk_free_gb_min": min(
            (r.get("disk_free_gb") for r in rows if r.get("disk_free_gb") is not None), default=None
        ),
    }


def report(since: Any | None = None) -> Any:
    from julius.service import logscan

    s = summarize(load(since=since))
    lines = ["Julius soak report"]
    if not s["samples"]:
        return "no samples yet (python -m julius.service.soak install)"
    lines += [
        f"{s['samples']} samples over {s['hours']} h ({s['from'][:19]} to {s['to'][:19]}), longest sampler gap {s['longest_sampler_gap_s']:.0f}s",
        f"restarts seen: {s['restarts_seen']} (launchd run counter moved by {s['run_counter_delta']}); samples with the service down: {s['samples_without_service']}",
    ]
    if s["cpu_pct"]:
        lines.append(
            f"CPU: mean {s['cpu_pct']['mean']}%, p95 {s['cpu_pct']['p95']}%, max {s['cpu_pct']['max']}% of one core"
        )
    if s["rss_mb"]:
        lines.append(
            f"memory: {s['rss_mb']['min']} to {s['rss_mb']['max']} MB (now {s['rss_mb']['last']}), trend {s['rss_mb']['trend_mb_per_hour']} MB/hour within one run; threads max {s['threads_max']}, open files max {s['open_files_max']}; disk free min {s['disk_free_gb_min']} GB"
        )
    lines += ["", logscan.render(logscan.scan(since=since))]
    return "\n".join(lines)


def install(runner: Callable = subprocess.run) -> Any:
    services = platforms.current().services
    d = services.definition(
        Job(
            LABEL,
            [PY, "-m", "julius.service.soak", "run"],
            cwd=str(ROOT),
            at_load=True,
            keep_alive=True,
            stdout=str(LOG_DIR / "soak.out"),
            stderr=str(LOG_DIR / "soak.err"),
            kind="background",
            nice=10,
        )
    )
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    PLIST.write_bytes(services.encode(d))
    runner(platforms.current().services.unload(LABEL), capture_output=True, text=True)
    r = runner(platforms.current().services.load(PLIST), capture_output=True, text=True)
    return r.returncode == 0, (r.stderr or r.stdout).strip()


def uninstall(runner: Callable = subprocess.run) -> Any:
    runner(platforms.current().services.unload(LABEL), capture_output=True, text=True)
    if PLIST.exists():
        PLIST.unlink()
    return True, "sampler stopped and removed"


def status(runner: Callable = subprocess.run) -> Any:
    r = runner(platforms.current().services.describe(LABEL), capture_output=True, text=True)
    rows = load()
    return {
        "installed": PLIST.exists(),
        "running": r.returncode == 0 and "state = running" in (r.stdout or ""),
        "samples": len(rows),
        "last_sample": rows[-1]["ts"] if rows else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["install", "uninstall", "status", "report", "run"])
    ap.add_argument("--since", default="")
    ap.add_argument("--interval", type=int, default=60)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.interval)
        return 0
    if a.cmd == "report":
        print(report(a.since or None))
        return 0
    if a.cmd == "status":
        print(status())
        return 0
    ok, msg = install() if a.cmd == "install" else uninstall()
    print(msg or ("ok" if ok else "failed"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
