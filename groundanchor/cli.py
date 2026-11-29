"""Command-line interface (CLI) for groundanchor."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

from groundanchor.verifier import Verifier


def _load_text(path_or_str: str) -> str:
    path = Path(path_or_str)
    if path.is_file():
        return path.read_text(encoding="utf-8")
    return path_or_str


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="groundanchor",
        description="High-assurance deterministic factual grounding and hallucination detection CLI."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Subcommand: verify
    verify_cmd = subparsers.add_parser("verify", help="Audit an LLM response against context documents.")
    verify_cmd.add_argument("--context", "-c", required=True, help="Path to source document file or literal text.")
    verify_cmd.add_argument("--response", "-r", required=True, help="Path to response file or literal text.")
    verify_cmd.add_argument("--threshold", "-t", type=float, default=0.75, help="Grounding pass threshold (0.0 to 1.0).")
    verify_cmd.add_argument("--json", action="store_true", help="Output full report as formatted JSON.")

    # Subcommand: sanitize
    sanitize_cmd = subparsers.add_parser("sanitize", help="Strip hallucinated sentences from a response.")
    sanitize_cmd.add_argument("--context", "-c", required=True, help="Path to source document file or literal text.")
    sanitize_cmd.add_argument("--response", "-r", required=True, help="Path to response file or literal text.")

    # Subcommand: redline
    redline_cmd = subparsers.add_parser("redline", help="Highlight hallucinated spans in response text.")
    redline_cmd.add_argument("--context", "-c", required=True, help="Path to source document file or literal text.")
    redline_cmd.add_argument("--response", "-r", required=True, help="Path to response file or literal text.")

    args = parser.parse_args(argv)

    context = _load_text(args.context)
    response = _load_text(args.response)

    if args.command == "verify":
        engine = Verifier(grounding_threshold=args.threshold)
        report = engine.verify(sources=context, response=response)

        if args.json:
            print(report.to_json())
        else:
            status_symbol = "✅ PASS" if report.is_grounded else "❌ FAIL"
            print("=" * 60)
            print(f"groundanchor Verification Audit: {status_symbol}")
            print("=" * 60)
            print(f"Grounding Score:     {report.grounding_score:.2f} (Threshold: {args.threshold:.2f})")
            print(f"Fidelity Score:      {report.fidelity_score:.2f}")
            print(f"Coverage Score:      {report.coverage_score:.2f}")
            print(f"Risk Level:          {report.risk_level.value.upper()}")
            print(f"Latency:             {report.latency_ms:.2f} ms")
            print(f"Supported Claims:    {report.supported_claims_count} / {report.total_claims}")
            
            if report.contradictions:
                print("\n[!] CRITICAL CONTRADICTIONS:")
                for c in report.contradictions:
                    print(f"  - {c.message}")
            
            if report.violations:
                print(f"\n[!] VIOLATIONS ({len(report.violations)} detected):")
                for v in report.violations:
                    print(f"  - [{v.severity.upper()}] {v.message}")
            print("=" * 60)

        return 0 if report.is_grounded else 1

    elif args.command == "sanitize":
        engine = Verifier()
        report = engine.verify(sources=context, response=response)
        print(report.sanitized_response())
        return 0

    elif args.command == "redline":
        engine = Verifier()
        report = engine.verify(sources=context, response=response)
        print(report.redlined_response())
        return 0

    return 0


if __name__ == "__main__":
    sys.exit(main())
