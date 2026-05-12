"""
Phase A — CI/CD Script
======================
CLI script để GitHub Actions chạy eval và check threshold.
Exit code 1 nếu metric < threshold.

Usage:
  python scripts/run_eval.py --threshold faithfulness=0.75
"""

import argparse
import json
import os
import sys


def parse_thresholds(threshold_args: list[str]) -> dict:
    result = {}
    for arg in threshold_args:
        key, val = arg.split("=")
        result[key.strip()] = float(val.strip())
    return result


def check_thresholds(summary: dict, thresholds: dict) -> tuple[bool, list[str]]:
    failures = []
    for metric, min_val in thresholds.items():
        actual = summary.get(metric, 0.0)
        if actual < min_val:
            failures.append(
                f"  ❌ {metric}: {actual:.4f} < threshold {min_val:.2f}"
            )
    return len(failures) == 0, failures


def main():
    parser = argparse.ArgumentParser(description="RAGAS Eval Gate for CI/CD")
    parser.add_argument(
        "--threshold",
        nargs="+",
        default=["faithfulness=0.75"],
        help="Threshold(s) in format metric=value",
    )
    parser.add_argument(
        "--summary",
        default="phase-a/ragas_summary.json",
        help="Path to ragas_summary.json",
    )
    parser.add_argument(
        "--skip-eval",
        action="store_true",
        help="Skip running eval (use existing summary)",
    )
    args = parser.parse_args()

    # Optionally run eval
    if not args.skip_eval and not os.path.exists(args.summary):
        print("Running RAGAS evaluation...")
        os.system("python phase-a/run_ragas.py")

    # Load summary
    if not os.path.exists(args.summary):
        print(f"❌ Summary file not found: {args.summary}")
        sys.exit(1)

    with open(args.summary, encoding="utf-8") as f:
        summary = json.load(f)

    print("\n=== RAGAS Eval Gate ===")
    print(f"Summary: {json.dumps(summary, indent=2)}")

    thresholds = parse_thresholds(args.threshold)
    print(f"\nThresholds: {thresholds}")

    passed, failures = check_thresholds(summary, thresholds)

    if passed:
        print("\n✅ All thresholds passed!")
        sys.exit(0)
    else:
        print("\n❌ Threshold failures:")
        for f in failures:
            print(f)
        sys.exit(1)


if __name__ == "__main__":
    main()
