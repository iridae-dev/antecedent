"""Compile the QR probe with the shared bootstrap solver builder."""

import subprocess
import sys
from pathlib import Path

builder = Path(__file__).resolve().parents[1] / "bootstrap_solver/build.py"
subprocess.run([sys.executable, builder, *sys.argv[1:], "--qr"], check=True)
