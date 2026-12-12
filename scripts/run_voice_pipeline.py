#!/usr/bin/env python3
"""Run one local voice-to-voice request and save the response WAV."""

import argparse
import sys
from pathlib import Path

from _voice_pipeline_cli import (
    add_provider_options, build_pipeline, require_new_report, run_attempt, serialize_result,
    write_report,
)
from echothread.llm import LLMError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_wav", type=Path)
    parser.add_argument("output_wav", type=Path)
    parser.add_argument("--report", type=Path, help="Optional new JSON result file")
    add_provider_options(parser)
    args = parser.parse_args()
    require_new_report(parser, args.report)
    if args.report is not None and args.report.resolve() == args.output_wav.resolve():
        parser.error("Use distinct paths for the WAV and JSON report.")
    try:
        pipeline, configuration = build_pipeline(args)
    except (ValueError, OSError, LLMError) as exc:
        print(f"Status: failure (setup: {exc})", file=sys.stderr)
        return 2

    result = run_attempt(pipeline, args, args.input_wav, args.output_wav)
    print(f"Status: {result.status}")
    if result.transcription is not None:
        print(f"Transcript: {result.transcription.text}")
    if result.response is not None:
        print(f"Response: {result.response.text}")
        ttft = result.response.time_to_first_text_seconds
        if ttft is not None:
            print(f"LLM time to first text: {ttft:.3f} s")
    for stage, elapsed in result.timings.stage_seconds.items():
        print(f"{stage}: {elapsed:.3f} s")
    print(f"Unattributed overhead: {result.timings.unattributed_seconds:.3f} s")
    print(f"Total: {result.timings.total_seconds:.3f} s")
    if result.output_wav is not None:
        print(f"Output WAV: {result.output_wav}")
    if result.failure is not None:
        print(f"Failed at {result.failure.stage}: {result.failure.reason}", file=sys.stderr)
    if args.report is not None:
        try:
            write_report(args.report, {
                "schema_version": 1, "first_observed": True,
                "configuration": configuration, "result": serialize_result(result),
            })
        except OSError as exc:
            print(f"Could not write report: {exc}", file=sys.stderr)
            return 2
    return int(result.status == "failure")


if __name__ == "__main__":
    raise SystemExit(main())
