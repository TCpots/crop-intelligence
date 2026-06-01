"""
main.py
=======
One-command launcher for the Tripura Crop Analytics suite.

Starts:
  • gateway.py            → http://0.0.0.0:8081  (single public entry point)
  • backend_2.py          → http://127.0.0.1:5000 (crop yield / stats API)
  • irrigation_backend2.py→ http://127.0.0.1:5001 (irrigation advisory API)

Public URLs (access from browser):
  http://<your-ip>:8081/dashboard     — Crop Dashboard
  http://<your-ip>:8081/irrigation    — Irrigation Advisory
  http://<your-ip>:8081/recommender   — Crop Recommender
  http://<your-ip>:8081/alerts        — Alert Dashboard (EWAS)

Usage:
    python main.py

Stop:
    Ctrl+C  (shuts down all servers cleanly)
"""

import os
import sys
import time
import signal
import socket
import subprocess
import threading
import webbrowser
from pathlib import Path

# ── CONFIG ────────────────────────────────────────────────────────────────────

GATEWAY_PORT    = 8081
CROP_PORT       = 5000
IRRIGATION_PORT = 5001
DASHBOARD_URL   = f"http://localhost:{GATEWAY_PORT}/dashboard"

READY_TIMEOUT = 30

# ── COLOUR HELPERS ────────────────────────────────────────────────────────────

GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def log(colour, tag, msg):
    print(f"{colour}{BOLD}[{tag}]{RESET} {msg}")

# ── PORT CHECK ────────────────────────────────────────────────────────────────

def port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) != 0


def wait_for_port(port: int, timeout: int = READY_TIMEOUT) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not port_free(port):
            return True
        time.sleep(0.3)
    return False

# ── PROCESS REGISTRY ─────────────────────────────────────────────────────────

_procs: list[subprocess.Popen] = []


def start_process(label: str, cmd: list[str]) -> subprocess.Popen:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    _procs.append(proc)

    def _stream():
        for line in proc.stdout:
            print(f"  {CYAN}[{label}]{RESET} {line}", end="")

    threading.Thread(target=_stream, daemon=True).start()
    return proc


def shutdown(*_):
    log(YELLOW, "main", "Shutting down all servers…")
    for p in _procs:
        try:
            p.terminate()
        except Exception:
            pass
    time.sleep(1)
    for p in _procs:
        try:
            p.kill()
        except Exception:
            pass
    log(GREEN, "main", "Done. Goodbye!")
    sys.exit(0)


signal.signal(signal.SIGINT,  shutdown)
signal.signal(signal.SIGTERM, shutdown)

# ── MAIN ─────────────────────────────────────────────────────────────────────

def main():
    print()
    print(f"{BOLD}{CYAN}{'='*58}{RESET}")
    print(f"{BOLD}{CYAN}  TRIPURA CROP ANALYTICS — unified launcher{RESET}")
    print(f"{BOLD}{CYAN}{'='*58}{RESET}")
    print()

    script_dir = Path(__file__).resolve().parent
    os.chdir(script_dir)

    python = sys.executable

    # ── Pre-flight port checks ─────────────────────────────────────────────
    for port, name in [
        (GATEWAY_PORT,    "Gateway (public)"),
        (CROP_PORT,       "Crop backend"),
        (IRRIGATION_PORT, "Irrigation backend"),
    ]:
        if not port_free(port):
            log(RED, "main",
                f"Port {port} is already in use ({name}). "
                "Stop the existing process or change the port.")
            sys.exit(1)

    # ── Gateway ───────────────────────────────────────────────────────────
    gateway_script = script_dir / "gateway.py"
    if not gateway_script.exists():
        log(RED, "main", f"gateway.py not found in {script_dir}")
        sys.exit(1)

    log(GREEN, "main", f"Starting gateway on port {GATEWAY_PORT}…")
    start_process("gw", [python, str(gateway_script)])

    # ── Crop backend ──────────────────────────────────────────────────────
    backend_script = script_dir / "backend_2.py"
    if not backend_script.exists():
        log(RED, "main", f"backend_2.py not found in {script_dir}")
        shutdown()

    log(GREEN, "main", f"Starting crop backend on port {CROP_PORT}…")
    start_process("crop", [python, str(backend_script)])

    # ── Irrigation backend ────────────────────────────────────────────────
    irr_script = script_dir / "irrigation_backend2.py"
    if not irr_script.exists():
        log(RED, "main", f"irrigation_backend2.py not found in {script_dir}")
        shutdown()

    log(GREEN, "main", f"Starting irrigation backend on port {IRRIGATION_PORT}…")
    start_process("irr", [python, str(irr_script)])

    # ── Wait until all three are up ───────────────────────────────────────
    print()
    for port, label in [
        (GATEWAY_PORT,    "Gateway          "),
        (CROP_PORT,       "Crop backend     "),
        (IRRIGATION_PORT, "Irrigation backend"),
    ]:
        log(YELLOW, "wait", f"Waiting for {label} (port {port})…")
        if wait_for_port(port):
            log(GREEN, "ready", f"{label} is up ✓")
        else:
            log(RED, "timeout",
                f"{label} did not start within {READY_TIMEOUT}s. "
                "Check output above for errors.")
            shutdown()

    # ── Open browser ──────────────────────────────────────────────────────
    print()
    log(GREEN, "main", f"Opening dashboard → {DASHBOARD_URL}")
    webbrowser.open(DASHBOARD_URL)

    # ── Keep alive ────────────────────────────────────────────────────────
    print()
    print(f"{BOLD}  All services running. Press Ctrl+C to stop.{RESET}")
    print()
    print(f"  {BOLD}Public URLs:{RESET}")
    for slug in ["dashboard", "irrigation", "recommender", "alerts"]:
        print(f"    {CYAN}http://localhost:{GATEWAY_PORT}/{slug}{RESET}")
    print()
    print(f"  {BOLD}Internal APIs (not exposed publicly):{RESET}")
    print(f"    Crop API  : http://127.0.0.1:{CROP_PORT}")
    print(f"    Irr  API  : http://127.0.0.1:{IRRIGATION_PORT}")
    print()

    try:
        while True:
            for p in list(_procs):
                if p.poll() is not None:
                    log(RED, "main",
                        f"A subprocess exited unexpectedly (pid {p.pid}). "
                        "Check output above.")
            time.sleep(5)
    except KeyboardInterrupt:
        shutdown()


if __name__ == "__main__":
    main()
