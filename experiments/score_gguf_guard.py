"""Score paired width-seven guard verification against a default probe CSV.

python -m experiments.score_gguf_guard --cases heldout.txt --reference full.csv --pairs pairs.csv

The fixture defines the evaluated states and their order. The reference may
cover additional states; each evaluated state needs all six width-seven calls.
The reference oracle is the independent scalar decode on the same candidates.
"""

import argparse
import csv
import json
import math
import re
from itertools import takewhile
from pathlib import Path
from statistics import median


VOCAB = 262144


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_cases(path):
    cases = {}
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                ident, rnd, size, *ids = line.split()
                key = ident, int(rnd)
                n = int(size)
                require(re.fullmatch(r"[A-Za-z0-9_-]+", ident) and key[1] >= 0, "invalid case ID or round")
                require(2 <= n <= 4090 and len(ids) == n + 6, "invalid prefix length or candidate count")
                tokens = list(map(int, ids))
                require(all(0 <= t < VOCAB for t in tokens), "token ID outside vocabulary")
                first, second = tokens[n:n+3], tokens[n+3:]
                require(len(set(first)) == len(set(second)) == 3, "duplicate sibling proposal")
                require(key not in cases, f"duplicate state {key}")
                cases[key] = n, first, second
            except ValueError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    require(cases, f"{path}: empty fixture")
    return cases


def read_csv(path, required, process):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        names = reader.fieldnames or []
        require(len(names) == len(set(names)), f"{path}: duplicate column")
        require(set(required) <= set(names), f"{path}: missing columns {sorted(set(required)-set(names))}")
        for row in reader:
            try:
                require(None not in row and None not in row.values(), "wrong number of CSV fields")
                process(row)
            except ValueError as exc:
                raise ValueError(f"{path}:{reader.line_num}: {exc}") from exc


def follow(first, second, top):
    ids = [top[0]]
    i = first.index(ids[0]) if ids[0] in first else -1
    j = -1
    if i >= 0:
        ids.append(top[1+i])
        if i == 0 and ids[1] in second:
            j = second.index(ids[1])
            ids.append(top[4+j])
    return ids, i, j


def load_reference(path, cases):
    paths = {}
    seen = set()
    columns = [f"{name}_{i}" for name in ("oracle", "observed") for i in range(7)]

    def visit(row):
        key = row["case_id"], int(row["round"])
        if key not in cases or int(row["width"]) != 7:
            return
        rep = int(row["rep"])
        n, first, second = cases[key]
        require(0 <= rep < 6 and int(row["parent_tokens"]) == n, f"invalid reference repetition or prefix length for {key}")
        require((key, rep) not in seen, f"duplicate width-seven repetition {key}, {rep}")
        seen.add((key, rep))
        sync, elapsed = float(row["sync_ms"]), float(row["with_argmax_ms"])
        require(0 < sync <= elapsed and math.isfinite(elapsed), f"invalid reference timing for {key}")
        ids = [int(row[k]) for k in columns]
        require(all(0 <= t < VOCAB for t in ids), f"invalid reference token ID for {key}")
        gold, _, _ = follow(first, second, ids[:7])
        packed, i, j = follow(first, second, ids[7:])
        require((len(gold), gold[-1]) == (int(row["oracle_committed"]), int(row["oracle_bonus_id"])),
                f"inconsistent scalar path length or bonus for {key}")
        require((len(packed), i, j, packed[-1]) == tuple(int(row[k]) for k in ("committed","first_rank","second_rank","bonus_id")),
                f"inconsistent packed path, ranks or bonus for {key}")
        pair = gold, packed
        require(key not in paths or paths[key] == pair, f"reference path changes across repetitions for {key}")
        paths[key] = pair

    read_csv(path, ["case_id","round","parent_tokens","width","rep","sync_ms","with_argmax_ms","oracle_committed","oracle_bonus_id",
                    "committed","first_rank","second_rank","bonus_id", *columns], visit)
    for key in cases:
        missing = [i for i in range(6) if (key, i) not in seen]
        require(not missing, f"{path}: missing width-seven repetitions {missing} for {key}")
    return paths


def read_ids(row, stem, count_field, first, second):
    count = int(row[count_field])
    ids = [int(row[f"{stem}{i}"]) for i in range(3)]
    require(1 <= count <= 3 and all(0 <= t < VOCAB for t in ids[:count]) and all(t == -1 for t in ids[count:]),
            f"invalid {stem} token ID, length or unused slot")
    expected = 1 + (ids[0] in first) + (ids[0] == first[0] and ids[1] in second)
    require(count == expected, f"{stem} length is inconsistent with the selected branch")
    return ids[:count]


def score(cases, reference, pairs_path):
    order = {k: i for i, k in enumerate(cases)}
    seen = set()
    results = {mode: dict(states=0, scalar_retries=0, scalar_steps=0, packed_vs_scalar_errors=0,
                          packed_vs_reference_packed_errors=0, output_vs_scalar_errors=0, retries_on_packed_errors=0,
                          emitted_ids=0, correct_prefix_ids=0, times=[]) for mode in ("plain", "guard")}

    def visit(row):
        key = row["case_id"], int(row["round"])
        mode = row["mode"]
        require(key in cases and mode in results, f"unexpected state or mode {key}, {mode!r}")
        require((key,mode) not in seen, f"duplicate pair row {key}, {mode}")
        seen.add((key,mode))
        n, first, second = cases[key]
        require(int(row["parent_tokens"]) == n and int(row["order"]) == ((order[key] + (mode == "guard")) % 2),
                f"wrong prefix length or AB/BA order for {key}, {mode}")
        packed = read_ids(row, "packed", "packed_steps", first, second)
        output = read_ids(row, "output", "output_count", first, second)
        flag, steps = int(row["flag"]), int(row["scalar_steps"])
        require(flag in (0,1) and steps == (len(output) if flag else 0), "invalid retry flag or scalar step count")
        if mode == "guard":
            gap = float(row["min_margin"])
            require(math.isfinite(gap) and gap >= 0, "invalid minimum logit margin")
        else:
            require(not flag and not row["min_margin"], "unexpected retry or margin in plain mode")
        require(flag or output == packed, "output differs from packed path without a retry")
        full, after, retry = (float(row[k]) for k in ("full_ms","after_setup_ms","retry_ms"))
        require(all(map(math.isfinite, (full,after,retry))) and 0 <= retry <= after <= full and full > 0
                and (flag or retry == 0), "invalid timing")
        gold, ref_packed = reference[key]
        totals = results[mode]
        totals["states"] += 1
        totals["scalar_retries"] += flag
        totals["scalar_steps"] += steps
        totals["packed_vs_scalar_errors"] += packed != gold
        totals["packed_vs_reference_packed_errors"] += packed != ref_packed
        totals["output_vs_scalar_errors"] += output != gold
        totals["retries_on_packed_errors"] += bool(flag and packed != gold)
        totals["emitted_ids"] += len(output)
        totals["correct_prefix_ids"] += sum(1 for _ in takewhile(lambda pair: pair[0]==pair[1], zip(output,gold)))
        totals["times"].append(full)

    columns = ["case_id","round","parent_tokens","mode","order","flag","scalar_steps","packed_steps","min_margin",
               "output_count","full_ms","after_setup_ms","retry_ms"]
    read_csv(pairs_path, columns + [f"{stem}{i}" for stem in ("packed","output") for i in range(3)], visit)
    for key in cases:
        for mode in results:
            require((key,mode) in seen, f"{pairs_path}: missing {mode} row for {key}")
    for totals in results.values():
        times = totals.pop("times")
        total = math.fsum(times)
        totals.update(full_ms_sum=total, full_ms_median=median(times),
                      emitted_ids_per_second=1000*totals["emitted_ids"]/total,
                      correct_prefix_ids_per_second=1000*totals["correct_prefix_ids"]/total)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "reference", "pairs"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    try:
        cases = load_cases(args.cases)
        reference = load_reference(args.reference, cases)
        print(json.dumps(score(cases, reference, args.pairs), indent=2, allow_nan=False))
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
