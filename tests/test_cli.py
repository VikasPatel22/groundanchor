"""Tests for groundanchor CLI."""

import io
import sys
from groundanchor.cli import main


def run_cli_capture(args):
    old_stdout = sys.stdout
    sys.stdout = buffer = io.StringIO()
    try:
        code = main(args)
        return code, buffer.getvalue()
    finally:
        sys.stdout = old_stdout


def test_cli_verify_pass():
    ret, out = run_cli_capture([
        "verify",
        "--context", "EdgeMind accelerates generation using 1-step Hyper-SD.",
        "--response", "EdgeMind accelerates generation with 1-step Hyper-SD.",
        "--threshold", "0.70"
    ])
    assert ret == 0
    assert "PASS" in out


def test_cli_verify_json_output():
    ret, out = run_cli_capture([
        "verify",
        "--context", "PyTorch 2.1 is required.",
        "--response", "PyTorch 2.1 is required.",
        "--json"
    ])
    assert ret == 0
    assert '"is_grounded": true' in out


def test_cli_sanitize():
    ret, out = run_cli_capture([
        "sanitize",
        "--context", "Model uses 8GB VRAM.",
        "--response", "Model uses 8GB VRAM. It also flies to the moon."
    ])
    assert ret == 0
    assert "8GB VRAM" in out
    assert "moon" not in out
