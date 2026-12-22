"""Validate the published split, checkpoint metadata and replay materials."""
import hashlib
import json
import unittest
from pathlib import Path

import ablation
import replay_saved
import run_eval


BASE = Path(__file__).resolve().parents[1]


class ReleaseTests(unittest.TestCase):
    def test_frozen_sources_and_split(self):
        pins = run_eval.frozen_files()
        protocol = run_eval.read(BASE / "Results/protocol.json")
        for key, value in run_eval.split_definition("formal", False).items():
            self.assertEqual(protocol[key], value)
        for path, digest in protocol["sha256"].items():
            self.assertEqual(pins[path], digest)
        metadata = run_eval.read(BASE / "Results/training.json")
        self.assertEqual(pins["pusht_jepa.npz"], metadata["checkpoint_sha256"])
        self.assertEqual(metadata["inference_parameters"], 11710)
        val_log = (BASE / "Results/validation.csv").read_bytes()
        self.assertEqual(hashlib.sha256(val_log).hexdigest(),
                         run_eval.read(BASE / "formal.lock.json")["validation_sha256"])

    def test_replays(self):
        records = replay_saved.validated_examples()
        self.assertEqual(len(records), 9)
        self.assertEqual(records["C", 946078]["steps"][36]["meta"]["strategy"], "B")
        self.assertTrue(records["C", 946078]["gt95"])
        self.assertFalse(records["B", 946078]["gt95"])
        self.assertTrue(records["B", 946092]["gt95"])
        self.assertFalse(records["C", 946092]["gt95"])

    def test_ablation_split(self):
        rows = json.loads((BASE / "Results/persistence.json").read_bytes())["per_seed"]
        wins = ablation.summarize(rows)
        self.assertEqual(len(wins["latent"]), 47)
        self.assertEqual(len(wins["persistence"]), 9)
        self.assertEqual(len(wins["latent"] & wins["persistence"]), 9)


if __name__ == "__main__":
    unittest.main()

