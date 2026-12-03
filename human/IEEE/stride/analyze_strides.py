"""Reproduce Table IV with Python 3.10+ and its standard library.

python analyze_strides.py
python analyze_strides.py --traces /path/to/walk_right_contact --output stride_summary.csv

The default reads the accompanying trial totals. --traces rebuilds them from
the force and episode CSVs produced by collect_walk_right_contact.py.
"""

import argparse
import csv
from pathlib import Path
from statistics import mean


SEEDS = range(100, 105)
MODES = ("direct", "synergy")
THRESHOLDS = (20, 30, 40)
SUMMARY = Path(__file__).with_name("stride_summary.csv")


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def measure_foot(rows, threshold):
    time = [float(row["time_s"]) for row in rows]
    speed = [float(row["com_speed_m_s"]) for row in rows]
    loaded = [float(row["vertical_force_n"]) >= threshold for row in rows]
    onsets = []
    previous = None
    for i, state in enumerate(loaded[:-2]):
        if state == previous or loaded[i + 1] != state or loaded[i + 2] != state:
            continue
        if previous is False and state and time[i] >= 1.0:
            onsets.append(i)
        previous = state
    intervals = list(zip(onsets, onsets[1:]))
    duration = sum(time[b] - time[a] for a, b in intervals)
    distance = sum((time[i + 1] - time[i]) * (speed[i] + speed[i + 1]) / 2
                   for a, b in intervals for i in range(a, b))
    return len(intervals), duration, distance


def measure_trials(root):
    results = []
    for seed in SEEDS:
        for mode in MODES:
            prefix = root / f"s{seed}"
            episodes = read_rows(prefix / f"{mode}_episodes.csv")
            if [int(ep["episode"]) for ep in episodes] != list(range(1, 5)):
                raise ValueError(f"Expected the first four evaluation starts for {seed} {mode}")
            groups = {}
            for row in read_rows(prefix / f"{mode}_force.csv"):
                groups.setdefault((row["episode"], row["foot"]), []).append(row)
            for ep in episodes:
                for threshold in THRESHOLDS:
                    measures = []
                    for side in ("right", "left"):
                        trace = groups[ep["episode"], side]
                        if [int(r["step"]) for r in trace] != list(range(1, int(ep["steps"]) + 1)):
                            raise ValueError(f"Incomplete trace for {seed} {mode} {side}")
                        measures.append(measure_foot(trace, threshold))
                    results.append(dict(training_seed=seed, evaluation_seed=0,
                                        episode=int(ep["episode"]), controller=mode,
                                        threshold_n=threshold, reached_limit=ep["reached_6s"],
                                        right_cycles=measures[0][0], left_cycles=measures[1][0],
                                        cycle_seconds=sum(m[1] for m in measures),
                                        forward_metres=sum(m[2] for m in measures)))
    return results


def summarize(rows):
    trials = {(int(r["threshold_n"]), int(r["training_seed"]), int(r["episode"]),
               r["controller"]): r for r in rows}
    expected = {(t, s, e, m) for t in THRESHOLDS for s in SEEDS
                for e in range(1, 5) for m in MODES}
    if trials.keys() != expected or len(rows) != len(expected):
        raise ValueError("Expected one trial per threshold, seed, episode and controller")
    print("threshold_N  controller  pairs  steps/min  advance_m/step  speed_m/s")
    for threshold in THRESHOLDS:
        means = {mode: [] for mode in MODES}
        count = 0
        for seed in SEEDS:
            paired = {mode: [] for mode in MODES}
            for episode in range(1, 5):
                pair = [trials[threshold, seed, episode, m] for m in MODES]
                if any(r["reached_limit"] != "True" or min(int(r["right_cycles"]),
                       int(r["left_cycles"])) == 0 for r in pair):
                    continue
                count += 1
                for r in pair:
                    steps = 2 * (int(r["right_cycles"]) + int(r["left_cycles"]))
                    seconds = float(r["cycle_seconds"])
                    metres = float(r["forward_metres"])
                    paired[r["controller"]].append((60 * steps / seconds, metres / steps,
                                                    metres / seconds))
            for mode in MODES:
                if not paired[mode]:
                    raise ValueError(f"No eligible pairs for seed {seed} at {threshold} N")
                means[mode].append(tuple(map(mean, zip(*paired[mode]))))
        for mode in MODES:
            cadence, advance, speed = map(mean, zip(*means[mode]))
            print(f"{threshold:11}  {mode:10}  {count:5}  {cadence:9.1f}  "
                  f"{advance:14.3f}  {speed:9.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, help="Directory containing s100 through s104")
    parser.add_argument("--output", type=Path, help="Save regenerated trial totals here")
    args = parser.parse_args()
    if args.output and not args.traces:
        parser.error("--output requires --traces")
    rows = measure_trials(args.traces) if args.traces else read_rows(SUMMARY)
    summarize(rows)
    if args.output:
        with args.output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
