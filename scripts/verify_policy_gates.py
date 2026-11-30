"""Policy-as-Code CI gate verification against versioned reference snapshots."""

import json
import sys
from pathlib import Path

from dermatofusion.eval.metrics import evaluate_policy_gates, load_policy_gate_config


def main() -> int:
    policy = load_policy_gate_config(Path("configs/gates/policy_gates.yaml"))
    payload = json.loads(
        Path("configs/gates/reference_snapshots.json").read_text(encoding="utf-8")
    )
    failures = 0
    print(f"Verifying Policy-as-Code gates on: {payload['dataset']}\n")
    for item in payload["snapshots"]:
        name = item["name"]
        expected = item["expected_decision"]
        verdict = evaluate_policy_gates(item["metrics"], policy)
        status = "OK" if verdict.decision == expected else "DRIFT"
        if verdict.decision != expected:
            failures += 1
        print(
            f"  [{status}] {name:34s} -> decision={verdict.decision:12s} "
            f"(expected={expected})"
        )

    if failures:
        print(f"\nFAILED: {failures} snapshot(s) drifted from expected verdict.")
        return 1
    print("\nALL POLICY GATES VERIFIED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
