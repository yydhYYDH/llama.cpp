#!/usr/bin/env python3
"""Validate one native llama-cli benchmark sample."""

import argparse
import json
import math
import re
from pathlib import Path


TIMING = re.compile(
    r"\bslot print_timing:\s+id\s+(?P<slot>\d+)\s+\|\s+task\s+(?P<task>\d+)\s+\|\s*"
    r"(?P<phase>prompt eval|eval) time\s*=\s*(?P<values>.*)"
)
DECIMAL = r"[0-9]+(?:\.[0-9]+)?"
TIMING_VALUES = re.compile(
    rf"(?P<ms>{DECIMAL})\s+ms\s*/\s*(?P<tokens>[0-9]{{1,10}})\s+tokens\s+"
    rf"\(\s*{DECIMAL} ms per token,\s*{DECIMAL} tokens per second\)\s*"
)


def timings(stderr, expected_prompt_tokens, expected_eval_tokens, required_markers):
    records = [match for line in stderr.splitlines() if (match := TIMING.search(line))]
    if [match["phase"] for match in records] != ["prompt eval", "eval"]:
        raise ValueError("expected one completed request with prompt and eval timings")

    prompt, generated = records
    if (prompt["slot"], prompt["task"]) != (generated["slot"], generated["task"]):
        raise ValueError("prompt and eval timings belong to different requests")

    for marker in required_markers:
        if marker not in stderr:
            raise ValueError(f"missing stderr evidence: {marker}")

    result = {}
    for name, match, expected in (
        ("prompt_eval", prompt, expected_prompt_tokens),
        ("eval", generated, expected_eval_tokens),
    ):
        values = TIMING_VALUES.fullmatch(match["values"])
        if values is None:
            raise ValueError(f"malformed {name} timing")
        tokens = int(values["tokens"])
        ms = float(values["ms"])
        if tokens != expected:
            raise ValueError(f"{name} token count: expected {expected}, got {tokens}")
        if not math.isfinite(ms) or ms <= 0:
            raise ValueError(f"{name} duration must be finite and positive")
        # Both timers start the generation interval at the first sampled token.
        timed_tokens = tokens - 1 if name == "eval" else tokens
        rate = 1000 * timed_tokens / ms
        if not math.isfinite(rate):
            raise ValueError(f"{name} rate must be finite")
        result[name] = {"tokens": tokens, "timed_tokens": timed_tokens, "ms": ms, "tokens_per_second": rate}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stderr", type=Path, required=True, help="Native stderr capture")
    parser.add_argument("--exit-code", type=int, required=True, help="Native CLI exit code")
    parser.add_argument("--prompt-tokens", type=int, required=True, help="Expected processed prompt tokens")
    parser.add_argument("--eval-tokens", type=int, required=True, help="Expected generated tokens")
    parser.add_argument("--require-stderr", action="append", default=[], metavar="TEXT",
                        help="Require a literal marker in stderr (repeatable)")
    args = parser.parse_args()
    if args.prompt_tokens < 1 or args.eval_tokens < 2:
        parser.error("expected at least one prompt token and two output tokens")
    if any(not marker.strip() or "\n" in marker or "\r" in marker for marker in args.require_stderr):
        parser.error("stderr markers must be nonempty and single-line")
    try:
        stderr = args.stderr.read_text(encoding="utf-8", errors="replace")
    except OSError as error:
        parser.error(str(error))

    result = {"schema_version": 1, "native_exit_code": args.exit_code, "valid": False}
    try:
        if args.exit_code != 0:
            raise ValueError(f"native CLI exited with {args.exit_code}")
        result.update(timings(stderr, args.prompt_tokens, args.eval_tokens, args.require_stderr))
        result["valid"] = True
    except ValueError as error:
        result["reason"] = str(error)

    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
