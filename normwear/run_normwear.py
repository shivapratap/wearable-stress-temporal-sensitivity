#!/usr/bin/env python3
"""Run the Study 2A NormWear comparison in an isolated workspace."""
import argparse
import csv
import hashlib
import json
import importlib.metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CHECKPOINT = '36d0bca18356ccfc8e8916058bf838f26f1212a646f5780b487ad78581a92561'
COMMIT = 'ae87d940d907e1a0d104d313bde968aa8ce23099'

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1048576), b''): h.update(part)
    return h.hexdigest()

def compare(actual, reference, tolerance=1e-8):
    with actual.open(newline="") as f: rows = list(csv.DictReader(f))
    with reference.open(newline="") as f: expected = list(csv.DictReader(f))
    keys = ("dataset", "arm", "metric", "contrast")
    def index(items):
        result = {tuple(r[k] for k in keys): r for r in items}
        if len(result) != len(items): raise ValueError("duplicate comparison keys")
        return result
    left, right = index(rows), index(expected)
    if left.keys() != right.keys(): return {"pass": False, "reason": "comparison keys differ"}
    max_difference = 0.0
    for key, a in left.items():
        b = right[key]
        if a["n_participants"] != b["n_participants"]: return {"pass": False, "reason": "participant count differs"}
        for col in ("mean_difference", "sd", "ci95_lo", "ci95_hi"):
            import math
            x, y = float(a[col]), float(b[col])
            if not math.isfinite(x) or not math.isfinite(y): return {"pass": False, "reason": "non-finite value"}
            max_difference = max(max_difference, abs(x-y))
    return {"pass": max_difference <= tolerance, "rows": len(left), "max_absolute_difference": max_difference, "tolerance": tolerance}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--study-run', required=True, type=Path, help='Completed main Study 2A run directory')
    ap.add_argument('--representations', type=Path, help='Existing private representation tables; skips raw extraction')
    ap.add_argument('--windows', type=Path, help='Directory containing noneeg_windows_60s.csv and wesad_windows_60s.csv')
    ap.add_argument('--wesad', type=Path)
    ap.add_argument('--noneeg', type=Path)
    ap.add_argument('--normwear-repo', type=Path, help='Official checkout directory named NormWear')
    ap.add_argument('--checkpoint', type=Path)
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    analysis = args.study_run.resolve() / 'work/study2a_protocol_time_audit'
    inputs = [analysis/'manifests/generated/STAGE1_COMMON_FEATURE_TABLE.csv', analysis/'reports/generated/STAGE3_TIME_VARIABLES.csv']
    for p in inputs:
        if not p.is_file(): ap.error(f'Missing main-run input: {p}')
    if not args.representations:
        if not all([args.wesad, args.noneeg, args.normwear_repo, args.checkpoint]): ap.error('Raw mode requires --wesad, --noneeg, --normwear-repo and --checkpoint')
        if not args.windows:
            missing = [f'Subject{i}_AccTempEDA.atr' for i in range(1, 21) if not (args.noneeg / f'Subject{i}_AccTempEDA.atr').is_file()]
            if missing: ap.error(f'Non-EEG annotation files are required to generate windows in {args.noneeg}; missing: {", ".join(missing)}. Supply the complete Non-EEG release or pass --windows with the frozen technical manifests.')
        if args.normwear_repo.name != 'NormWear': ap.error('Official checkout directory must be named NormWear')
        if digest(args.checkpoint) != CHECKPOINT: ap.error('Checkpoint SHA-256 does not match the frozen release')
        commit = subprocess.check_output(['git', '-C', str(args.normwear_repo), 'rev-parse', 'HEAD'], text=True).strip()
        if commit != COMMIT: ap.error(f'NormWear commit mismatch: {commit}')
        dirty = subprocess.check_output(['git', '-C', str(args.normwear_repo), 'status', '--porcelain', '--untracked-files=no'], text=True)
        if dirty.strip(): ap.error('NormWear checkout has modified tracked files')
        if args.windows:
            for name in ('noneeg_windows_60s.csv','wesad_windows_60s.csv'):
                if not (args.windows/name).is_file(): ap.error(f'Missing manifest {args.windows/name}')
    out = args.output.resolve()
    if out.exists(): ap.error(f'Output already exists: {out}')
    work = out/'work'; data = work/'data/study2e'; data.mkdir(parents=True)
    (work/'study2a_protocol_time_audit/manifests/generated').mkdir(parents=True)
    (work/'study2a_protocol_time_audit/reports/generated').mkdir(parents=True)
    for p in inputs:
        dest = work/'study2a_protocol_time_audit'/p.relative_to(analysis)
        shutil.copy2(p, dest)
    env = os.environ.copy(); env['STUDY2A_NW_WORK'] = str(work)
    hashes = {p.name:digest(p) for p in inputs}
    if args.representations:
        (data/'representations_v1').symlink_to(args.representations.resolve(), target_is_directory=True)
        for p in sorted(args.representations.glob('*.csv')): hashes[p.name] = digest(p)
    else:
        windows = work/'01_data/manifests/windows_60s'; windows.mkdir(parents=True)
        if args.windows:
            for name in ('noneeg_windows_60s.csv','wesad_windows_60s.csv'):
                p = args.windows/name; shutil.copy2(p, windows/name); hashes[name] = digest(p)
        raw = work/'raw'; raw.mkdir(); (raw/'WESAD').symlink_to(args.wesad.resolve(),target_is_directory=True); (raw/'physionet-noneeg').symlink_to(args.noneeg.resolve(),target_is_directory=True)
        (work/'Raw Data').symlink_to(raw, target_is_directory=True)
        env.update(STUDY2A_NW_RAW=str(raw), STUDY2A_NW_REPO=str(args.normwear_repo.resolve()), STUDY2A_NW_CHECKPOINT=str(args.checkpoint.resolve()))
        hashes['checkpoint'] = CHECKPOINT
        for root in (args.wesad, args.noneeg):
            for p in sorted(root.rglob('*')):
                if p.is_file() and p.suffix.lower() in ('.pkl', '.hea', '.dat', '.atr', '.csv'):
                    hashes[f'{root.name}/{p.relative_to(root)}'] = digest(p)
    versions = {}
    for name in ('numpy', 'scipy', 'scikit-learn', 'torch', 'timm', 'psutil', 'pandas'):
        try: versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError: versions[name] = None
    manifest = {'packages': versions, 'input_mode':'representations' if args.representations else 'raw', 'input_sha256':hashes, 'python':sys.version, 'status':'running', 'normwear_commit': COMMIT if not args.representations else None}
    out.joinpath('run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    try:
        stages = ([] if args.representations else ([] if args.windows else ['generate_windows.py']) + ['extract.py']) + ['cohort.py','probes.py','residualization.py']
        for stage in stages:
            print('Running',stage,flush=True)
            with (out/(stage+'.log')).open('w') as log:
                subprocess.run([sys.executable,str(HERE/stage)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        comparison = compare(data/'residualization_v1/stress_residualization_paired_differences.csv', HERE.parent/'reference/normwear_paired_differences.csv')
        out.joinpath('comparison.json').write_text(json.dumps(comparison,indent=2)+'\n')
        manifest['status']='complete' if comparison['pass'] else 'comparison_failed'
        if not comparison['pass']: raise RuntimeError(f'Reference comparison failed: {comparison}')
        manifest['output_sha256']={str(p.relative_to(out)):digest(p) for p in (data/'residualization_v1').glob('*') if p.is_file()}
    except Exception:
        if manifest['status'] == 'running': manifest['status']='failed'
        raise
    finally:
        out.joinpath('run_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')

if __name__ == '__main__': main()
