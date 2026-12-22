"""Offline scoring checks. Run from the repository root with unittest discovery."""

import csv
import math
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import reproduce


class ScoringTests(unittest.TestCase):
    def test_thresholds_and_peak(self):
        # Coarse is inclusive, strict is exclusive, and later slides do not undo a hit.
        steps = [(1, 20, 0.80), (1, 40, 0.95), (1, 60, 0.951), (1, 80, 0.70)]
        self.assertEqual(reproduce.first_hits(steps[:2]), {"ge80": 20, "gt95": math.inf})
        self.assertEqual(reproduce.first_hits(steps), {"ge80": 20, "gt95": 60})

    def test_counts_at_deadline(self):
        records = {
            0: reproduce.first_hits([(10, 1000.0, 0.96)]),
            1: reproduce.first_hits([(10, 1000.1, 0.96)]),
        }
        first = {m: records for m in reproduce.LABELS}
        times = {m: [10, 10] for m in reproduce.LABELS}
        table, budgets, _ = reproduce.score(first, times, dict.fromkeys(first, 0))
        self.assertEqual(budgets[0]["budget_ms"], 1000)
        self.assertEqual(budgets[0]["gt95_hits"], 1)
        self.assertEqual(table[0]["gt95_hits"], 2)
        self.assertEqual(table[0]["decisions_per_s"], 100)

    def test_frozen_archive(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "new results"
            proc = subprocess.run(
                [sys.executable, str(reproduce.ROOT / "reproduce.py"), "--out", str(out)],
                cwd=temp, capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            with (out / "table2.csv").open(encoding="utf-8") as f:
                counts = {r["method"]: int(r["gt95_hits"]) for r in csv.DictReader(f)}
            self.assertEqual(counts, {"A": 97, "B": 168, "C": 169, "rule": 146, "random": 0})
            svg = ET.parse(out / "success_vs_latency.svg")
            self.assertEqual(len(svg.findall(".//{*}circle")), len(counts))


if __name__ == "__main__":
    unittest.main()
