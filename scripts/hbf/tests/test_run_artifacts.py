"""Exercise run artifact publication without launching a simulator."""

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import run_artifacts


class RunArtifactsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(run_artifacts.finish)
        self.root = Path(self.tmp.name) / "results/hbf"
        self.case = self.root / "runs/dse/example/split/case"
        self.case.mkdir(parents=True)

    def put(self, basename, value="original\n", case=None):
        path = (case or self.case) / basename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
        return path

    def test_file_roles_and_existing_rank_links(self):
        conf = self.put("SimAI.conf")
        topology = self.put("dataflow/memory_topology.txt")
        tables = self.put("dataflow/rank_0/op_table.txt")
        stats = self.put("dataflow_stats.csv")
        ledger = self.put("capacity_ledger.csv")
        rank = topology.parent / "rank_1"
        rank.symlink_to("rank_0", target_is_directory=True)
        count, unknown = run_artifacts.publish(self.case)
        self.assertEqual((count, unknown), (5, []))
        for path in (conf, topology, tables):
            self.assertEqual(path.resolve().parent, self.root / "configs")
        for path in (stats, ledger):
            self.assertEqual(path.resolve().parent,
                             self.root / "data/sim_outputs/dse/example/split/case")
        self.assertEqual(rank.joinpath("op_table.txt").read_text(), "original\n")
        self.assertEqual(run_artifacts.publish(self.case), (0, []))

    def test_parallel_cases_and_retry_only_changes_own_files(self):
        other = self.case.with_name("other")

        def finish_case(case):
            run_artifacts.register(case)
            self.put("metrics.json", '{"status":"OK"}', case)
            self.put("simulator.log", case=case)

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(finish_case, (self.case, other)))
        run_artifacts.finish()
        prior = self.case / "simulator.log"
        old_target = prior.resolve()
        run_artifacts.register(self.case, reset=True)
        shutil.rmtree(self.case)
        self.put("simulator.log", "failed\n")
        self.assertEqual(old_target.read_text(), "original\n")
        run_artifacts.finish()
        self.assertEqual(prior.read_text(), "failed\n")
        self.assertFalse((old_target.parent / "metrics.json").exists())
        self.assertEqual((other / "simulator.log").read_text(), "original\n")
        self.assertTrue((other / "metrics.json").is_symlink())

    def test_interrupted_promotion_is_recoverable(self):
        output = self.put("capacity_ledger.csv")
        target = run_artifacts.destination(self.root, output)
        target.parent.mkdir(parents=True)
        os.link(output, target)
        self.assertEqual(run_artifacts.publish(self.case), (1, []))
        self.assertTrue(output.is_symlink())
        self.assertEqual(output.read_text(), "original\n")

    def test_failure_still_publishes_log(self):
        def work():
            run_artifacts.register(self.case)
            self.put("simulator.log", "failure")
            raise ValueError("simulator failed")

        with self.assertRaisesRegex(ValueError, "simulator failed"):
            run_artifacts.run_entry(work)
        self.assertTrue((self.case / "simulator.log").is_symlink())

    def test_existing_distinct_destination_rejects_migration(self):
        output = self.put("capacity_ledger.csv")
        other = self.put("SimAI.conf")
        target = run_artifacts.destination(self.root, output)
        target.parent.mkdir(parents=True)
        target.write_text("unrelated")
        with self.assertRaises(FileExistsError):
            run_artifacts.publish(self.case)
        self.assertFalse(output.is_symlink())
        self.assertFalse(other.is_symlink())
        self.assertEqual(target.read_text(), "unrelated")


if __name__ == "__main__":
    unittest.main()
