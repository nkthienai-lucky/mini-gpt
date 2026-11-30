"""Start `python app.py`, wait for HTTP 200, call /generate 5 times, write JSON.

Usage: python scripts/measure_serving.py --out result.json
Runs the app with the interpreter running this script (sys.executable), so
launch it with the venv python you want to measure.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
GENERATE_ARGS = ("ROMEO:", 96, 0.0, 50, 1337, True)
CALLS = 5
READY_TIMEOUT = 300


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def http_ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            return response.status == 200
    except OSError:
        return False


def vm_hwm_kb(pid: int) -> int:
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1])
    raise RuntimeError("VmHWM not found")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    out = Path(parser.parse_args().out)

    port = free_port()
    url = f"http://127.0.0.1:{port}/"
    env = {**os.environ, "GRADIO_SERVER_NAME": "127.0.0.1", "GRADIO_SERVER_PORT": str(port)}
    started = time.monotonic()
    proc = subprocess.Popen([sys.executable, "app.py"], cwd=REPO, env=env)
    try:
        while not http_ok(url):
            if proc.poll() is not None:
                raise SystemExit(f"app.py exited early with code {proc.returncode}")
            if time.monotonic() - started > READY_TIMEOUT:
                raise SystemExit("app.py did not become ready in time")
            time.sleep(0.25)
        startup_seconds = time.monotonic() - started

        from gradio_client import Client

        client = Client(url, verbose=False)
        outputs, timings = [], []
        for _ in range(CALLS):
            t0 = time.perf_counter()
            outputs.append(client.predict(*GENERATE_ARGS, api_name="/generate"))
            timings.append((time.perf_counter() - t0) * 1000)
        if len(set(outputs)) != 1:
            raise SystemExit("greedy outputs differ between calls")
        rss_peak_kb = vm_hwm_kb(proc.pid)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    result = {
        "python": platform.python_version(),
        "startup_seconds": round(startup_seconds, 2),
        "rss_peak_kb": rss_peak_kb,
        "generate_ms_median": round(statistics.median(timings), 1),
        "greedy_output": outputs[0],
        "torch_installed": importlib.util.find_spec("torch") is not None,
    }
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
