"""Aggregate the saved PushT traces on E72. Usage: python report_v4.py runs/formal"""

import argparse
import csv
import io
import json
import math
import os
from collections import defaultdict
from itertools import combinations
from pathlib import Path


LIMIT = 300
BUDGETS = (1000, 3000, 6000, 12000)
THRESHOLDS = (("ge80", "≥80%", lambda c: c >= .80),
              ("gt95", ">95%", lambda c: c > .95))


def wilson(hits, n):
    z = 1.959963984540054
    p = hits / n
    m = p + z * z / (2 * n)
    d = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    k = 1 + z * z / n
    return max(0., (m - d) / k), min(1., (m + d) / k)


def quantile(sorted_values, q):
    if not sorted_values:
        return None
    x = (len(sorted_values) - 1) * q
    i = int(x)
    return sorted_values[i] + (x - i) * (sorted_values[math.ceil(x)] - sorted_values[i])


def numeric(x, low=0., high=math.inf):
    x = float(x)
    if not math.isfinite(x) or not low <= x <= high:
        raise ValueError(f"invalid number {x}, expected [{low}, {high}]")
    return x


def read_episode(path):
    trace = json.loads(path.read_text(encoding="utf-8-sig"))
    method, seed = trace["method"], int(trace["seed"])
    if seed != int(path.stem) or method != path.parent.name:
        raise ValueError("method or seed does not match file path")
    start, goal = tuple(trace["initial"]), tuple(trace["goal"])
    if len(start) != 5 or len(goal) != 3 or not all(map(math.isfinite, start + goal)):
        raise ValueError("invalid initial state or goal")
    initial = numeric(trace["initial_coverage"], high=1.000001)
    ep = dict(method=method, seed=seed, initial_coverage=initial, stop=trace["stop"],
              elapsed_ms=numeric(trace["elapsed_ms"]), counted_steps=0,
              final_coverage=initial, peak_coverage=initial)
    for key, _, test in THRESHOLDS:
        ep[key + "_ms"] = 0. if test(initial) else None
    times, calls, prev = [], 0, 0.
    for step in trace["steps"][:LIMIT]:
        times.append(numeric(step["ms"]))
        calls += int(bool(step.get("meta", {}).get("llm_call", False)))
        end = numeric(step["end_ms"], low=prev)
        prev = end
        if end > BUDGETS[-1] or not step.get("executed", True):
            continue
        cov = numeric(step["coverage"], high=1.000001)
        ep["counted_steps"] += 1
        ep["final_coverage"] = cov
        ep["peak_coverage"] = max(cov, ep["peak_coverage"])
        for key, _, test in THRESHOLDS:
            if ep[key + "_ms"] is None and test(cov):
                ep[key + "_ms"] = end
    ep.update(decisions=len(times), llm_calls=calls, decision_ms=sum(times))
    return (start, goal, initial), ep, times


def hit(ep, key, budget=BUDGETS[-1]):
    t = ep[key + "_ms"]
    return t is not None and t <= budget


def paired_results(groups):
    preferred = [("A", "rule"), ("C", "B"), ("A", "random"), ("B", "A"), ("C", "A")]
    pairs = [pair for pair in preferred if all(m in groups for m in pair)]
    for left, right in combinations(sorted(groups), 2):
        if (left, right) not in pairs and (right, left) not in pairs:
            pairs.append((left, right))
    for left, right in pairs:
        l, r = groups[left], groups[right]
        common = sorted(l.keys() & r.keys())
        n = len(common)
        for key, _, _ in THRESHOLDS:
            tally = defaultdict(int)
            for seed in common:
                tally[hit(l[seed], key), hit(r[seed], key)] += 1
            a, b = tally[True, False], tally[False, True]
            d = a + b
            # Two-sided exact paired test with equal discordant probabilities.
            p = min(1., 2 * sum(math.comb(d, i) for i in range(min(a, b) + 1)) / (2 ** d))
            yield dict(left=left, right=right, threshold=key, paired=n,
                       unpaired_left=len(l)-n, unpaired_right=len(r)-n,
                       both=tally[True, True], left_only=a, right_only=b,
                       neither=tally[False, False], delta_pp=100 * (a-b)/n if n else None,
                       mcnemar_exact_p=p if n else None)


def write(path, text):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def save_csv(path, rows, fields=None):
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=fields or list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    write(path, buf.getvalue())


def report(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    groups, latencies, scenes = defaultdict(dict), defaultdict(list), {}
    for path in sorted(folder.glob("*/*.json")):
        if not path.stem.isdecimal():
            continue
        try:
            scene, ep, times = read_episode(path)
        except Exception as err:
            raise ValueError(f"{path}: {err}") from err
        seed, method = ep["seed"], ep["method"]
        old = scenes.setdefault(seed, scene)
        # Keep coordinates bit-identical. GEOS area sums may differ by a few ULPs.
        if old[:2] != scene[:2] or not math.isclose(old[2], scene[2], rel_tol=0., abs_tol=1e-12):
            raise ValueError(f"Unpaired initial state or goal in {path}")
        if seed in groups[method]:
            raise ValueError(f"Duplicate episode {path}")
        groups[method][seed] = ep
        latencies[method].extend(times)
    if not groups:
        print("尚无已完成的逐局记录。")
        return
    rows, budgets, paired = [], [], list(paired_results(groups))
    shared = set.intersection(*(set(g) for g in groups.values()))
    lines = [f"# PushT 配对结果 · {folder.name}", "",
             f"已保存 {sum(map(len, groups.values()))} 局，覆盖 {len(scenes)} 个场景。"
             f"当前 {len(groups)} 组共同完成 {len(shared)} 个场景。"
             "同一种子对应的起点、目标和初始重合率均已核对。", "",
             "## 每局 12 秒、最多 300 步", "",
             "| 组别 | ≥80% 成功率及 95% 区间 | >95% 成功率及 95% 区间 | P50 毫秒 | P95 毫秒 | 决策/秒 |",
             "|---|---|---|---:|---:|---:|"]

    def fmt(x):
        return "—" if x is None else f"{x:.2f}"

    for method, data in sorted(groups.items()):
        values = list(data.values())
        n = len(values)
        t = sorted(latencies[method])
        row = dict(method=method, n=n, decisions=len(t), llm_calls=sum(e["llm_calls"] for e in values),
                   p50_ms=quantile(t, .50), p95_ms=quantile(t, .95),
                   decisions_per_s=1000 * len(t) / sum(t) if sum(t) else None)
        cells = [method]
        for key, _, test in THRESHOLDS:
            h = sum(hit(e, key) for e in values)
            lo, hi = wilson(h, n)
            row[key+"_initial"] = sum(test(e["initial_coverage"]) for e in values)
            row[key+"_hits"], row[key+"_rate"] = h, h/n
            row[key+"_low"], row[key+"_high"] = lo, hi
            cells.append(f"{h}/{n} · {h/n:.1%} [{lo:.1%}, {hi:.1%}]")
        rows.append(row)
        cells.extend(fmt(row[k]) for k in ("p50_ms", "p95_ms", "decisions_per_s"))
        lines.append("| " + " | ".join(cells) + " |")
        for budget in BUDGETS:
            result = dict(method=method, budget_ms=budget, n=n)
            for key, _, _ in THRESHOLDS:
                count = sum(hit(e, key, budget) for e in values)
                result[key+"_hits"], result[key+"_rate"] = count, count/n
            budgets.append(result)

    lines += ["", "区间为 Wilson 95% 置信区间。以首次达到阈值计成功，之后滑出仍计成功。"
              "计时从每局开始至环境完成该步，恰好在截止时刻完成的动作计入。"
              "延迟汇总逐步记录的决策耗时，吞吐量为记录的决策数除以其总耗时，未计入仿真时间。",
              f"起始即达标的场景按 0 秒计入，去重后 ≥80% 有 {sum(s[2] >= .80 for s in scenes.values())} 个，"
              f">95% 有 {sum(s[2] > .95 for s in scenes.values())} 个。", "",
              "## 缩短时间预算", "",
              "沿用同一条轨迹的已执行前缀。表内为两档成功率，依次为 ≥80% 和 >95%。", "",
              "| 组别 | 1 秒 | 3 秒 | 6 秒 | 12 秒 |", "|---|---:|---:|---:|---:|"]
    for method in sorted(groups):
        cells = [f"{r['ge80_rate']:.1%} / {r['gt95_rate']:.1%}" for r in budgets if r["method"] == method]
        lines.append("| " + " | ".join([method] + cells) + " |")
    if paired:
        lines += ["", "## 相同场景逐局比较", "",
                  "仅统计两组都完成的场景。差值为左组成功率减右组成功率，单位为百分点。", "",
                  "| 左 / 右 | 阈值 | 配对局数 | 都成功 | 仅左成功 | 仅右成功 | 都失败 | 差值 |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for p in paired:
            if p["left"] not in ("A", "B", "C") and len(groups) > 3:
                continue
            label = "≥80%" if p["threshold"] == "ge80" else ">95%"
            lines.append(f"| {p['left']} / {p['right']} | {label} | {p['paired']} | {p['both']} | "
                         f"{p['left_only']} | {p['right_only']} | {p['neither']} | {fmt(p['delta_pp'])} |")
        lines += ["", "完整配对结果见 paired.csv。双侧精确 McNemar 检验仅供探索，未校正多重比较。"]
    save_csv(folder/"episodes.csv", [e for data in groups.values() for e in data.values()])
    save_csv(folder/"summary.csv", rows)
    save_csv(folder/"budgets.csv", budgets)
    save_csv(folder/"paired.csv", paired, ["left", "right", "threshold", "paired", "unpaired_left",
             "unpaired_right", "both", "left_only", "right_only", "neither", "delta_pp", "mcnemar_exact_p"])
    write(folder/"report.md", "\n".join(lines)+"\n")
    print("\n".join(lines[:9+len(rows)]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
