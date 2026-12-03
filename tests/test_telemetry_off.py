"""The runtime under fastembed (onnxruntime) ships with telemetry on by default from 1.29.

Its own Privacy.md: on macOS and Linux it sends trace events to Microsoft over HTTPS unless
ORT_DISABLE_TELEMETRY=1 is set before the runtime initialises. The package sets it on import,
before anything can load the runtime, so the README's "no telemetry" holds whatever version of
Bibliome's engine is installed.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROBE = ("import os, sys; import bibliome_mcp.server; "
         "print(os.environ.get('ORT_DISABLE_TELEMETRY'), 'onnxruntime' in sys.modules)")


def _run(extra_env):
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    env.update(extra_env)
    r = subprocess.run([sys.executable, "-B", "-c", PROBE], cwd=ROOT, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return r.stdout.split()


def test_importing_the_server_turns_runtime_telemetry_off_before_the_runtime_loads():
    assert _run({}) == ["1", "False"]


def test_a_stray_setting_cannot_turn_it_back_on():
    assert _run({"ORT_DISABLE_TELEMETRY": "0"}) == ["1", "False"]
