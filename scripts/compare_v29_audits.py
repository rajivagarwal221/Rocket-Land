"""Compare two completed simulation audits on identical scenario seeds."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np


def read_outcomes(path):
    outcomes = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            seed = int(row["seed"])
            if seed in outcomes:
                raise ValueError(f"{path}: duplicate seed {seed}")
            outcomes[seed] = row["outcome"]
    if not outcomes:
        raise ValueError(f"{path}: empty audit")
    return outcomes


def compare(classical, learned):
    if classical.keys() != learned.keys():
        raise ValueError("Audits must contain the same scheduled seeds")
    transitions = Counter((classical[s], learned[s]) for s in classical)
    if any((a == "SCRUBBED") != (b == "SCRUBBED") for a, b in transitions):
        raise ValueError("Audits disagree on which scenarios were eligible")
    flown = [(a, b, n) for (a, b), n in transitions.items() if a != "SCRUBBED"]
    n = sum(count for _, _, count in flown)
    scheduled = len(classical)
    wins = sum(count for a, b, count in flown if a != "PRECISE" and b == "PRECISE")
    losses = sum(count for a, b, count in flown if a == "PRECISE" and b != "PRECISE")
    first = Counter(classical.values())
    second = Counter(learned.values())
    result = {
        "scheduled": scheduled, "flown": n, "scrub_rate": (scheduled - n) / scheduled,
        "classical_outcomes": dict(first), "learned_outcomes": dict(second),
        "classical_precise_per_scheduled": first["PRECISE"] / scheduled,
        "learned_precise_per_scheduled": second["PRECISE"] / scheduled,
        "classical_precise_per_flown": first["PRECISE"] / n if n else None,
        "learned_precise_per_flown": second["PRECISE"] / n if n else None,
        "learned_rescues": wins, "learned_regressions": losses,
        "transitions": {f"{a} -> {b}": count for (a, b), count in sorted(transitions.items())},
        "learned_minus_classical_flown": None,
        "paired_bootstrap95": None,
    }
    if n:
        rng = np.random.default_rng(29)
        samples = rng.multinomial(n, np.array([wins, losses, n - wins - losses]) / n, 20_000)
        result["learned_minus_classical_flown"] = (wins - losses) / n
        result["paired_bootstrap95"] = np.quantile((samples[:, 0] - samples[:, 1]) / n, [.025, .975]).tolist()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("classical", type=Path)
    parser.add_argument("learned", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(read_outcomes(args.classical), read_outcomes(args.learned)), indent=2))
