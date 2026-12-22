"""Regenerate Table 2 from saved PushT decisions with Python 3.9+ (no GPU or network)."""

import argparse
import csv
import gzip
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "Results"
LABELS = {
    "A": "Qwen + geometry",
    "B": "Latent MPC",
    "C": "Hybrid",
    "rule": "Fixed geometric rule",
    "random": "Random choice",
}
DEADLINES = (1000, 3000, 6000, 12000)
# Match the direction of each difference in the archived paired comparisons.
PAIRS = (("A", "rule"), ("C", "B"), ("A", "random"), ("B", "A"), ("C", "A"),
         ("B", "random"), ("B", "rule"), ("C", "random"), ("C", "rule"),
         ("random", "rule"))


def first_hits(steps):
    """Use the clock at the end of the simulator step, including controller time."""
    coarse = strict = math.inf
    for _, elapsed, coverage, *_ in steps:
        if coverage >= 0.8:
            coarse = min(coarse, elapsed)
        if coverage > 0.95:
            strict = min(strict, elapsed)
    return {"ge80": coarse, "gt95": strict}


def load_records():
    first = {m: {} for m in LABELS}
    times = {m: [] for m in LABELS}
    calls = {m: 0 for m in LABELS}
    with gzip.open(RESULTS / "decision_log.jsonl.gz", "rt", encoding="utf-8") as src:
        for line in src:
            ep = json.loads(line)
            m, seed, steps = ep["method"], ep["seed"], ep["steps"]
            first[m][seed] = first_hits(steps)
            for ms, _, _, called, *_ in steps:
                times[m].append(ms)
                calls[m] += called
    return first, times, calls


def wilson(k, n):
    """Two-sided 95% Wilson interval across scenes for one fixed controller."""
    z = statistics.NormalDist().inv_cdf(0.975)
    center = (k + 0.5 * z**2) / (n + z**2)
    half = z * math.sqrt(k * (1 - k / n) + z**2 / 4) / (n + z**2)
    return max(0.0, center - half), min(1.0, center + half)


def score(first, times, calls):
    """Derive both episode-budget success and per-decision timings from the log."""
    table, budgets, wins = [], [], {}
    for m in LABELS:
        n = len(first[m])
        ms = times[m]
        quantiles = statistics.quantiles(ms, n=100, method="inclusive")
        row = dict(method=m, n=n, decisions=len(ms), llm_calls=calls[m],
                   p50_ms=quantiles[49], p95_ms=quantiles[94],
                   decisions_per_s=1000 * len(ms) / math.fsum(ms))
        for deadline in DEADLINES:
            prefix = dict(method=m, budget_ms=deadline, n=n)
            for key in ("ge80", "gt95"):
                hit = {seed for seed, at in first[m].items() if at[key] <= deadline}
                prefix[key + "_hits"] = len(hit)
                prefix[key + "_rate"] = len(hit) / n
                if deadline == DEADLINES[-1]:
                    wins[m, key] = hit
                    row[key + "_hits"] = len(hit)
                    row[key + "_rate"] = len(hit) / n
                    row[key + "_low"], row[key + "_high"] = wilson(len(hit), n)
            budgets.append(prefix)
        table.append(row)
    return table, budgets, wins


def paired(wins, n):
    rows = []
    for left, right in PAIRS:
        for key in ("ge80", "gt95"):
            a, b = wins[left, key], wins[right, key]
            x, y = len(a - b), len(b - a)
            tail = sum(math.comb(x + y, i) for i in range(min(x, y) + 1)) / 2**(x + y)
            rows.append(dict(left=left, right=right, threshold=key, paired=n,
                             unpaired_left=0, unpaired_right=0, both=len(a & b),
                             left_only=x, right_only=y, neither=n - len(a | b),
                             delta_pp=100 * (x - y) / n, mcnemar_exact_p=min(1.0, 2 * tail)))
    return rows


def verify(rows, name, keys):
    """Compare every generated field to the archived CSV before publishing outputs."""
    def key(r):
        return tuple(str(r[k]) for k in keys)

    with (RESULTS / name).open(encoding="utf-8-sig", newline="") as handle:
        archived = list(csv.DictReader(handle))
    expected = {key(r): r for r in archived}
    if len(rows) != len(archived) or {key(r) for r in rows} != expected.keys():
        raise ValueError(f"{name}: row identities differ")
    for row in rows:
        ref = expected[key(row)]
        for col, val in row.items():
            if col in keys:
                continue
            # Keep relative accuracy even for very small p-values.
            atol = 0.0 if col == "mcnemar_exact_p" else 1e-12
            if not math.isclose(val, float(ref[col]), rel_tol=1e-9, abs_tol=atol):
                raise ValueError(f"{name} {key(row)} {col}: computed {val}, archived {ref[col]}")


def markdown(table):
    lines = [
        "# Table 2. Randomized PushT",
        "",
        f"Each policy saw the same {table[0]['n']} scenes, with 300 steps and 12 seconds per scene.",
        "",
        "| Policy | >=80% | >95% | Strict rate [95% CI] | P50 (ms) | P95 (ms) | Steps/s |",
        "|:--|--:|--:|--:|--:|--:|--:|",
    ]
    for r in table:
        m = r["method"]
        label = (m + " " if m in ("A", "B", "C") else "") + LABELS[m]
        lines.append(
            f"| {label} | {r['ge80_hits']} | {r['gt95_hits']} | {r['gt95_rate']:.1%} "
            f"[{r['gt95_low']*100:.1f}, {r['gt95_high']*100:.1f}] | "
            f"{r['p50_ms']:.2f} | {r['p95_ms']:.2f} | {r['decisions_per_s']:,.1f} |"
        )
    lines += [
        "",
        "Success uses peak coverage. Intervals are 95% Wilson intervals across scenes.",
        "Throughput divides all decisions by total controller time. The shorter deadlines in",
        "`budgets.csv` use recorded episode prefixes, including simulation time.",
        "",
        "![Strict success versus median decision time](success_vs_latency.svg)",
    ]
    return "\n".join(lines) + "\n"


def scatter(table):
    """A log-scaled latency axis keeps controller and LLM timings on the same plot."""
    def x(ms):
        return 90 + 835 * math.log(ms / 0.18) / math.log(40 / 0.18)

    def y(p):
        return 460 - 355 * p

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 980 560" role="img">',
        '<title>Strict success versus median decision latency</title>',
        '<rect width="980" height="560" fill="white"/>',
        '<g font-family="Arial, sans-serif" font-size="15" fill="#405071">',
        '<text x="47" y="42" font-size="25" font-weight="700" fill="#162649">'
        'PushT success versus decision latency</text>',
        f'<text x="47" y="72">Peak overlap &gt;95%   /   {table[0]["n"]} paired scenes'
        '   /   300 steps or 12 seconds per scene</text>',
    ]
    for tick in (0, 25, 50, 75, 100):
        h = y(tick / 100)
        parts.append(f'<path d="M90 {h}H925" stroke="#dce2ee"/>'
                     f'<text x="76" y="{h+5}" text-anchor="end">{tick}%</text>')
    for tick in (0.2, 0.5, 1, 2, 5, 10, 20, 40):
        u = x(tick)
        parts.append(f'<path d="M{u} 105V460" stroke="#e5eaf4"/>'
                     f'<text x="{u}" y="490" text-anchor="middle">{tick}</text>')
    parts.append('<text x="507" y="534" text-anchor="middle" font-size="17">'
                 'Median decision time (ms, log scale)</text>')
    # Leader lines separate the two MPC labels while preserving the actual coordinates.
    labels = {
        "A": (-43, -42, "#b63c18"), "B": (-45, 42, "#6031b5"),
        "C": (45, -26, "#007564"), "rule": (35, 46, "#375884"),
        "random": (44, -32, "#57637a"),
    }
    for r in table:
        m = r["method"]
        u, v = x(r["p50_ms"]), y(r["gt95_rate"])
        dx, dy, color = labels[m]
        align, pad = ("start", 8) if dx > 0 else ("end", -8)
        size = 2 if m in ("B", "C") else 5
        parts.append(
            f'<g fill="{color}"><path d="M{u} {v}l{dx} {dy}" stroke="{color}"/>'
            f'<circle cx="{u}" cy="{v}" r="{size}"/>'
            f'<text x="{u+dx+pad}" y="{v+dy+4}" text-anchor="{align}" font-weight="700">'
            f'{LABELS[m]}   {r["gt95_rate"]:.1%}</text>'
            f'<text x="{u+dx+pad}" y="{v+dy+24}" text-anchor="{align}">'
            f'{r["p50_ms"]:.2f} ms</text></g>'
        )
    return "\n".join(parts + ["</g></svg>\n"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build", help="output folder (default: build/)")
    out = parser.parse_args().out.resolve()
    if out == RESULTS.resolve() or RESULTS.resolve() in out.parents:
        parser.error("choose an output folder outside the source archive Results/")

    # Run the original audit in an isolated interpreter with assertions enabled.
    subprocess.run([sys.executable, "-I", str(RESULTS / "check_results.py")], check=True)
    table, budgets, wins = score(*load_records())
    pairs = paired(wins, table[0]["n"])
    verify(table, "summary.csv", ("method",))
    verify(budgets, "budgets.csv", ("method", "budget_ms"))
    verify(pairs, "paired.csv", ("left", "right", "threshold"))

    out.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("table2.csv", table), ("budgets.csv", budgets), ("paired.csv", pairs)):
        with (out / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (out / "table2.md").write_text(markdown(table), encoding="utf-8")
    (out / "success_vs_latency.svg").write_text(scatter(table), encoding="utf-8")
    print(f"Table 2, budgets, paired tests and latency plot written to {out}")


if __name__ == "__main__":
    main()
