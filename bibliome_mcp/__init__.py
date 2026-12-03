"""bibliome-mcp: MCP connector for Bibliome's local PDF search engine."""
import os

# onnxruntime (the runtime under fastembed) ships with telemetry ON by default from 1.29:
# on macOS and Linux it sends trace events to Microsoft unless this is set before the
# runtime initialises (its own Privacy.md). Set here, on import, so it is in place before
# the engine can load the runtime, whatever version of Bibliome is installed. Forced, not
# defaulted: a stray "0" must never turn it on. tests/test_telemetry_off.py.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"

__version__ = "0.1.0"
