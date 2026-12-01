"""Data-free checks for the NormWear result comparator."""
import csv
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('nw_runner', ROOT / 'normwear/run_normwear.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)

class NormWearComparisonTest(unittest.TestCase):
    def test_reference_detects_changed_value(self):
        reference = ROOT / 'reference/normwear_paired_differences.csv'
        self.assertTrue(runner.compare(reference, reference)['pass'])
        with reference.open(newline='') as f:
            rows = list(csv.DictReader(f))
        rows[0]['mean_difference'] = '123'
        with tempfile.TemporaryDirectory() as tmp:
            changed = Path(tmp) / 'changed.csv'
            with changed.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
            self.assertFalse(runner.compare(changed, reference)['pass'])

if __name__ == '__main__': unittest.main()
