#!/usr/bin/env python3
"""Generate a per-build FPE header without changing CUTE's elaboration output."""

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rtl-bitsize", type=int, choices=(256, 512), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    # These are the default CuteFPEParams used by the standalone testbench.
    # The integrated CUTE flow gets every value from CuteParams via FReducePE.
    macros = {
        "ReduceWidth": args.rtl_bitsize,
        "ResultWidth": 32,
        "MinGroupSize": 16,
        "MinDataTypeWidth": 4,
        "ScaleElementWidth": 8,
        "ScaleBusWidth": args.rtl_bitsize // 8,
        "cmptreelayers": 4,
        "fp8cmptreelayers": 4,
        "FP4P0AddNum": 2,
    }
    lines = [
        "// Generated for standalone RTL/C-model tests, not CUTE elaboration.",
        "`ifndef CUTE_FPE_CONFIG_SVH",
        "`define CUTE_FPE_CONFIG_SVH",
        "",
        *(f"`define {name:<17} {value}" for name, value in macros.items()),
        "",
        "`endif",
        "",
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines), encoding="ascii")


if __name__ == "__main__":
    main()
