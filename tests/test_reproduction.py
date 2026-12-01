import importlib.util
import csv
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location("run_study", Path(__file__).resolve().parents[1] / "run_study.py")
repo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repo)


class ReproductionTests(unittest.TestCase):
    def test_existing_run_directory_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            sentinel = Path(tmp)/"keep.txt"
            sentinel.write_text("existing result")
            with self.assertRaisesRegex(ValueError, 'refusing to overwrite'):
                repo.run(SimpleNamespace(output=Path(tmp)))
            self.assertEqual(sentinel.read_text(), "existing result")

    def test_packaged_files_match_provenance(self):
        self.assertEqual(repo.source_integrity()["status"], "PASS")

    def test_csv_comparison_tolerates_roundoff_and_rejects_result_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a.csv", Path(tmp)/"b.csv"
            a.write_text("dataset,BA\nWESAD,0.861287878788\n")
            b.write_text("dataset,BA\nWESAD,0.861287878789\n")
            self.assertEqual(repo.compare_csv(a,b)["status"], "PASS")
            b.write_text("dataset,BA\nWESAD,0.86\n")
            self.assertEqual(repo.compare_csv(a,b)["status"], "FAIL")

    def test_main_full_comparison_excludes_separate_normwear_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reference = root / "reference"
            reference.mkdir()
            (reference / "main.csv").write_text("metric,value\nba,0.5\n")
            (reference / "normwear_paired_differences.csv").write_text("metric,value\nba,0.7\n")
            out = root / "run"
            actual = out / "work" / repo.STUDY
            actual.mkdir(parents=True)
            (actual / "main.csv").write_text("metric,value\nba,0.5\n")
            old_root = repo.ROOT
            try:
                repo.ROOT = root
                report = repo.compare_run(out, full=True)
            finally:
                repo.ROOT = old_root
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(report["compared_files"], 1)
            self.assertEqual(report["unexecuted_reference_files"], [])

    def test_csv_comparison_rejects_row_identity_and_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a.csv", Path(tmp)/"b.csv"
            a.write_text("dataset,BA\nWESAD,0.86\n")
            b.write_text("dataset,BA\nNon-EEG,0.86\n")
            self.assertEqual(repo.compare_csv(a,b)["status"], "FAIL")
            b.write_text("dataset,BA\nWESAD,nan\n")
            self.assertEqual(repo.compare_csv(a,b)["status"], "FAIL")

    def test_no_participant_or_window_level_data_in_public_reference(self):
        for p in (repo.ROOT/"reference").rglob("*.csv"):
            fields, _ = repo.read_csv(p)
            self.assertNotIn("participant", fields, str(p))
            self.assertNotIn("window_id", fields, str(p))

    def test_same_size_cohort_with_different_window_ids_is_rejected(self):
        features = [f'{c}_{s}' for c in ('eda', 'temp') for s in (
            'mean', 'median', 'std', 'variance', 'min', 'max', 'range', 'rms',
            'mean_abs', 'first_diff_mean', 'first_diff_std', 'first_diff_mean_abs')] + ['hr_median_bpm']
        rows = []
        for dataset, n, people, rest_n, rest, stress in (
                ('WESAD', 400, 15, 240, 'baseline', 'stress'),
                ('Non-EEG', 139, 20, 38, 'relaxation', 'cognitive_stress')):
            for i in range(n):
                rows.append({'dataset': dataset, 'participant': str(i % people),
                             'window_id': f'changed-{dataset}-{i}', 'scoring_included': '1',
                             'all_three_valid': '1', 'scoring_role': 'primary',
                             'condition': rest if i < rest_n else stress,
                             **{f: '0' for f in features}})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p = root / repo.INPUT_FILES[0]
            p.parent.mkdir(parents=True)
            with p.open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            with self.assertRaisesRegex(ValueError, 'window identities differ'):
                repo.validate_features(root)

    def test_heldout_labels_do_not_change_that_participants_fitted_predictions(self):
        import numpy as np
        code = repo.ROOT / "workflow/study2a_protocol_time_audit/src/stage2_loso.py"
        definition = importlib.util.spec_from_file_location("stage2", code)
        stage2 = importlib.util.module_from_spec(definition)
        definition.loader.exec_module(stage2)
        rows = []
        for person in ("A", "B", "C"):
            for j, condition in enumerate(("baseline", "baseline", "stress", "stress")):
                row = {"participant": person, "condition": condition,
                       "window_id": person + str(j)}
                row.update({f: str(j + (ord(person)-65)*0.1) for f in stage2.FEATURES})
                rows.append(row)
        original, _, checks = stage2.run_dataset("WESAD", rows)
        changed = [dict(r) for r in rows]
        for row in changed:
            if row["participant"] == "A":
                row["condition"] = "stress" if row["condition"] == "baseline" else "baseline"
        after, _, _ = stage2.run_dataset("WESAD", changed)
        def heldout_predictions(predictions):
            return [float(r["stress_probability"]) for r in predictions if r["participant"] == "A"]
        np.testing.assert_array_equal(heldout_predictions(original), heldout_predictions(after))
        self.assertTrue(all(not c["train_test_participant_overlap"] for c in checks))


if __name__ == "__main__":
    unittest.main()
