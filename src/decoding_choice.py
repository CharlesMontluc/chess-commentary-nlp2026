"""Choose the decoding of the final Flan-T5 from the decoding comparison (run B).

Rule (fixed before the results): among the candidate decodings whose distinct-2 is at least
`min_distinct2_ratio` x greedy's, the one with the lowest false-claim rate; if none qualifies,
greedy. Scores are the point estimates on the 3,000-row test subset.

    python -m src.decoding_choice results/decoding_b_subset3000.json   # prints the name, writes results/decoding_choice.json
"""

import argparse
import json
from pathlib import Path

from src.utils import DEFAULT_CONFIG, REPO_ROOT, load_config


def choose_decoding(results: dict, model: str, candidates: list[str], min_ratio: float) -> tuple[str, dict]:
    """(chosen decoding name, the numbers behind the choice). `model`: the system name without
    the [decoding] suffix; systems are named <model>[<decoding>] in the results."""
    scores = results["scores"]

    def point(decoding: str, metric: str) -> float:
        """Point estimate of a metric for the model with this decoding, on all rows."""
        return float(scores[f"{model}[{decoding}]"]["all"][metric][0])

    floor = min_ratio * point("greedy", "distinct_2")
    table = {d: {"distinct_2": point(d, "distinct_2"), "false_claim_rate": point(d, "false_claim_rate"),
                 "qualifies": point(d, "distinct_2") >= floor} for d in ["greedy", *candidates]}
    qualified = [d for d in candidates if table[d]["qualifies"]]
    chosen = min(qualified, key=lambda d: table[d]["false_claim_rate"]) if qualified else "greedy"
    return chosen, {"chosen": chosen, "distinct_2_floor": floor, "rule": f"distinct-2 >= {min_ratio} x greedy's, "
                    "then the lowest false-claim rate; else greedy", "decodings": table}


def main() -> None:
    """Command line: apply the decoding-choice rule of the config to a decoding report and write the choice (json)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path, help="report of the decoding comparison (json)")
    parser.add_argument("--model", default="flan-t5-base_lr3e-05")
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "decoding_choice.json")
    args = parser.parse_args()
    rule = load_config(args.config)["evaluation"]["decoding_choice"]
    chosen, report = choose_decoding(json.loads(args.results.read_text()), args.model, rule["candidates"],
                                     rule["min_distinct2_ratio"])
    args.out.write_text(json.dumps(report, indent=1))
    for name, row in report["decodings"].items():
        print(f"{name:18s} distinct-2 {row['distinct_2']:.3f}  false-claim rate {row['false_claim_rate']:.3f}"
              f"  {'qualifies' if row['qualifies'] else ''}")
    print(chosen)


if __name__ == "__main__":
    main()
