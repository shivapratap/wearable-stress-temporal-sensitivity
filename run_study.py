#!/usr/bin/env python3
"""Portable, standard-library orchestration for the Study 2A analysis."""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
STUDY = 'study2a_protocol_time_audit'
PUB = Path('reports/publication_20261022')
PACKAGES = ('numpy', 'scipy', 'scikit-learn', 'matplotlib', 'PyYAML', 'joblib', 'threadpoolctl')
INPUT_FILES = (
    'manifests/generated/STAGE1_COMMON_FEATURE_TABLE.csv',
    'manifests/generated/STAGE1_WINDOW_MANIFEST.csv',
    'manifests/generated/participant_timeline.csv',
    'manifests/generated/STAGE1_WINDOW_EXCLUSIONS.csv',
    'reports/generated/STUDY2A_WESAD_ORDER_PARTICIPANTS.csv',
    'reports/generated/STUDY2A_WESAD_ORDER_POSTURE_CROSSTAB.csv',
)


def utc():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def source_integrity():
    _, rows = read_csv(ROOT / 'provenance/source_manifest.csv')
    errors = []
    for row in rows:
        p = ROOT / row['repository_path']
        if not p.is_file() or digest(p) != row['packaged_sha256']:
            errors.append(row['repository_path'])
    release = ROOT / 'provenance/package_hashes.json'
    package_count = 0
    if release.exists():
        for relative, expected in json.loads(release.read_text()).items():
            p = ROOT / relative
            package_count += 1
            if not p.is_file() or digest(p) != expected:
                errors.append(relative)
    return {'status': 'FAIL' if errors else 'PASS', 'checked_files': len(rows),
            'package_files': package_count, 'mismatches': sorted(set(errors))}


def environment(python):
    code = ('import importlib.metadata as m, json, platform, sys; '
            f'names={PACKAGES!r}; '
            'print(json.dumps({"python":sys.version,"platform":platform.platform(),'
            '"executable":sys.executable,"packages":{n:m.version(n) for n in names '
            'if list(m.distributions(name=n))}}))')
    return json.loads(subprocess.check_output([str(python), '-c', code], text=True))


def validate_features(study):
    _, rows = read_csv(study / INPUT_FILES[0])
    ids = [r['window_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate feature-table window IDs')
    feature_names = [f'{c}_{s}' for c in ('eda', 'temp') for s in (
        'mean', 'median', 'std', 'variance', 'min', 'max', 'range', 'rms',
        'mean_abs', 'first_diff_mean', 'first_diff_std', 'first_diff_mean_abs')] + ['hr_median_bpm']
    counts = {}
    selected_ids = []
    for dataset, expected in [('WESAD', (400, 15, 240, 160)), ('Non-EEG', (139, 20, 38, 101))]:
        primary = [r for r in rows if r['dataset'] == dataset and r['scoring_included'] == '1']
        rest, stress = ('baseline', 'stress') if dataset == 'WESAD' else ('relaxation', 'cognitive_stress')
        observed = (len(primary), len({r['participant'] for r in primary}),
                    sum(r['condition'] == rest for r in primary), sum(r['condition'] == stress for r in primary))
        if observed != expected:
            raise ValueError(f'{dataset}: cohort {observed}, expected {expected}')
        for r in primary:
            if r['all_three_valid'] != '1' or r['scoring_role'] == 'calibration_baseline_reserved':
                raise ValueError(f'Invalid primary row: {r["window_id"]}')
            if any(not math.isfinite(float(r[f])) for f in feature_names):
                raise ValueError(f'Nonfinite primary features: {r["window_id"]}')
        counts[dataset] = dict(zip(('windows', 'participants', 'rest', 'stress'), observed))
        selected_ids.extend(r['window_id'] for r in primary)
    primary_hash = hashlib.sha256('\n'.join(sorted(selected_ids)).encode()).hexdigest()
    frozen = json.loads((ROOT/'reference/cohort_fingerprints.json').read_text())
    if primary_hash != frozen['primary_id_sha256']:
        raise ValueError('Primary window identities differ from the frozen study cohort')
    return {'status': 'PASS', 'primary_cohort': counts, 'features': feature_names,
            'primary_id_sha256': primary_hash}


def compare_csv(reference, actual, atol=1e-8, rtol=1e-6):
    fields, expected = read_csv(reference)
    got_fields, got = read_csv(actual)
    errors = []
    max_abs = 0.0
    cells = 0
    if fields != got_fields or len(expected) != len(got):
        return {'status': 'FAIL', 'reason': 'Column names/order or row count differ',
                'expected_rows': len(expected), 'actual_rows': len(got)}
    for i, (a, b) in enumerate(zip(expected, got), 2):
        for key in fields:
            x, y = a[key], b[key]
            cells += 1
            if x == y:
                continue
            try:
                xf, yf = float(x), float(y)
                same = math.isfinite(xf) and math.isfinite(yf) and math.isclose(xf, yf, abs_tol=atol, rel_tol=rtol)
                if math.isfinite(xf) and math.isfinite(yf):
                    max_abs = max(max_abs, abs(xf - yf))
            except (ValueError, TypeError):
                same = False
            if not same and len(errors) < 25:
                errors.append({'line': i, 'column': key, 'expected': x, 'actual': y})
    return {'status': 'FAIL' if errors else 'PASS', 'rows': len(got), 'cells': cells,
            'max_absolute_numeric_difference': max_abs, 'first_mismatches': errors,
            'absolute_tolerance': atol, 'relative_tolerance': rtol}


def compare_run(output, full=False):
    study = Path(output) / 'work' / STUDY
    comparisons = {}
    missing = []
    for expected in sorted((ROOT / 'reference').rglob('*.csv')):
        relative = expected.relative_to(ROOT / 'reference')
        # The separately run NormWear analysis owns this reference.
        if relative == Path('normwear_paired_differences.csv'):
            continue
        actual = study / relative
        if actual.exists():
            comparisons[str(relative)] = compare_csv(expected, actual)
        else:
            missing.append(str(relative))
    bad = [k for k, v in comparisons.items() if v['status'] != 'PASS']
    status = 'PASS' if comparisons and not bad and not (full and missing) else 'FAIL'
    report = {'status': status, 'coverage': 'full' if full else 'partial',
              'compared_files': len(comparisons), 'failed_files': bad,
              'unexecuted_reference_files': missing, 'comparisons': comparisons}
    write_json(Path(output) / 'comparison.json', report)
    return report


def local_options():
    p = ROOT / 'local_config.json'
    return json.loads(p.read_text()) if p.exists() else {}


def raw_preflight(wesad, noneeg):
    if not wesad or not noneeg:
        raise ValueError('Supply --wesad and --noneeg paths (see docs/DATA.md)')
    wesad, noneeg = Path(wesad).resolve(), Path(noneeg).resolve()
    people = {f'S{i}' for i in range(2, 18) if i != 12}
    got = {p.name for p in wesad.iterdir() if p.is_dir() and p.name[1:].isdigit() and p.name.startswith('S')}
    if got != people:
        raise ValueError(f'WESAD participant folders differ: missing={people-got}, extra={got-people}')
    needed = [wesad/p/f'{p}.pkl' for p in sorted(people)]
    needed += [wesad/p/f'{p}_quest.csv' for p in sorted(people)]
    needed += [noneeg/f'Subject{i}_{record}.{ext}' for i in range(1, 21)
               for record, exts in [('AccTempEDA', ('hea', 'dat', 'atr')), ('SpO2HR', ('hea', 'dat'))]
               for ext in exts]
    absent = [str(p) for p in needed if not p.is_file()]
    if absent:
        raise ValueError('Missing raw inputs: ' + '\n'.join(absent))
    return wesad, noneeg


def run(args):
    config = local_options()
    output = args.output.resolve()
    if output.exists():
        raise ValueError(f'Choose a new output directory; refusing to overwrite {output}')
    integrity = source_integrity()
    if integrity['status'] != 'PASS':
        raise ValueError(f'Packaged-source integrity failed: {integrity["mismatches"]}')
    # Preserve the venv executable path: resolving its symlink loses the venv.
    sim_python = Path(os.path.abspath(args.simulation_python or config.get('simulation_python', sys.executable)))
    main_env = environment(sys.executable)
    for name in PACKAGES:
        if name not in main_env['packages']:
            raise ValueError(f'Missing {name}; install requirements.txt in the active Python environment')
    sim_env = environment(sim_python) if args.profile != 'core' else None
    if sim_env:
        for name in ('numpy', 'scipy', 'scikit-learn', 'PyYAML'):
            if name not in sim_env['packages']:
                raise ValueError(f'Missing {name} in simulation Python; see requirements-simulation.txt')
    bundle = args.input_bundle.resolve() if args.input_bundle else None
    if bundle:
        absent = [n for n in INPUT_FILES if not (bundle/n).is_file()]
        if absent:
            raise ValueError(f'Incomplete input bundle: {absent}')
    else:
        wesad, noneeg = raw_preflight(args.wesad or config.get('wesad'), args.noneeg or config.get('noneeg'))
    output.mkdir(parents=True)
    shutil.copy2(ROOT/'run_study.py', output/'run_study_driver.py')
    for lock in ('requirements.txt', 'requirements-simulation.txt'):
        shutil.copy2(ROOT/lock, output/lock)
    work = output / 'work'
    shutil.copytree(ROOT/'workflow', work)
    study = work/STUDY
    (study/'manifests/generated').mkdir(parents=True, exist_ok=True)
    (study/'reports/generated').mkdir(parents=True, exist_ok=True)
    logs = output/'logs'; logs.mkdir()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg',
               MPLCONFIGDIR=str(output/'matplotlib_cache'), OMP_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
               PYTHONHASHSEED='0')
    record = {'status': 'RUNNING', 'started_utc': utc(), 'profile': args.profile,
              'driver_sha256': digest(output/'run_study_driver.py'),
              'input_mode': 'features' if bundle else 'raw', 'source_integrity': integrity,
              'environments': {'analysis': main_env, 'simulation': sim_env},
              'input_sha256': {}, 'steps': []}
    write_json(output/'run_manifest.json', record)

    def step(name, relative, arguments=(), python=sys.executable):
        command = [str(python), '-B', str(study/relative), *map(str, arguments)]
        print(f'[{utc()}] {name}', flush=True)
        item = {'name': name, 'started_utc': utc(), 'command': command}
        record['steps'].append(item)
        write_json(output/'run_manifest.json', record)
        with (logs/f'{name}.log').open('w') as log:
            result = subprocess.run(command, cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT)
        item.update(returncode=result.returncode, finished_utc=utc())
        write_json(output/'run_manifest.json', record)
        if result.returncode:
            raise RuntimeError(f'{name} failed; see {logs/name}.log\n' + (logs/f'{name}.log').read_text()[-4000:])

    try:
        if bundle:
            for name in INPUT_FILES:
                target = study/name; target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(bundle/name, target)
                record['input_sha256'][name] = digest(target)
        else:
            raw = work/'Raw Data'; raw.mkdir()
            (raw/'WESAD').symlink_to(wesad, target_is_directory=True)
            (raw/'physionet-noneeg').symlink_to(noneeg, target_is_directory=True)
            record['raw_locations'] = {'WESAD': str(wesad), 'Non-EEG': str(noneeg)}
            for name in ('audit_stage0', 'closure_checks'):
                step(name, Path('src')/(name+'.py'), ['--project-root', work])
            closure = json.loads((study/'reports/generated/STAGE0_CLOSURE_CHECKS.json').read_text())
            if closure['overall'] != 'PASS':
                raise ValueError(f'Raw protocol closure failed: {closure}')
            for name in ('hr_rules', 'noneeg_alignment_check', 'stage1_partial', 'stage1_three_signal'):
                step(name, Path('src')/(name+'.py'), ['--project-root', work])
            # Every raw input hash is retained in the fresh provenance manifest.
            record['raw_provenance_sha256'] = digest(study/'manifests/generated/provenance_manifest.csv')
            step('wesad_order', 'src/wesad_order_feasibility_audit.py')
        record['cohort_validation'] = validate_features(study)
        for name in INPUT_FILES[:4]:
            record['input_sha256'][name] = digest(study/name)
        step('stage2', 'src/stage2_loso.py')
        step('stage3_time', 'src/stage3_time_diagnostics.py')
        step('stage3_protocol', 'src/stage3_protocol_only.py', ['--project-root', study])
        step('stage4', 'src/stage4_nuisance_loso.py')
        step('stage4_covariance', 'src/stage4_time_covariance_decomposition.py')
        step('relaxation', 'src/noneeg_relaxation_probability_audit.py')
        step('wesad_model_gate', 'src/reproduce_stage2_wesad_gate.py')
        step('wesad_amusement_eligibility', 'src/freeze_wesad_amusement_spec.py')
        step('wesad_amusement', 'src/score_wesad_amusement.py')
        step('hr_temp_transfer', 'src/stage6_hr_temp_transfer.py', ['--project-root', study])
        step('hr_free', PUB/'hr_free_sensitivity_20261022/run_hr_free_sensitivity.py')
        if args.profile == 'full':
            step('stage5_500_shuffles', 'src/stage5_shuffled_time.py', ['--project-root', study])
        if args.profile in ('full', 'smoke'):
            mode = 'production' if args.profile == 'full' else 'smoke'
            sim_out = study/PUB/'minimal_simulation_20261022'/('production_run_20261022' if mode == 'production' else 'smoke_run')
            step('simulation_'+mode, PUB/'minimal_simulation_20261022/run_minimal_simulation.py',
                 ['--mode', mode, '--out', sim_out], python=sim_python)
        if args.profile == 'full':
            step('diagnostic_figures', 'src/generate_validated_figures.py')
            step('publication_displays', PUB/'publication_displays_20261022/assemble_publication_displays.py')
        comparison = compare_run(output, full=args.profile == 'full')
        record['comparison'] = {'status': comparison['status'], 'compared_files': comparison['compared_files']}
        record['status'] = 'PASS' if comparison['status'] == 'PASS' else 'COMPARISON_FAILED'
        record['finished_utc'] = utc()
        write_json(output/'run_manifest.json', record)
        hashes = {str(p.relative_to(output)): digest(p) for p in sorted(output.rglob('*'))
                  if p.is_file() and not p.is_symlink() and 'Raw Data' not in p.parts
                  and p.name != 'output_hashes.json'}
        write_json(output/'output_hashes.json', hashes)
        print(json.dumps({'status': record['status'], 'output': str(output), 'compared_files': comparison['compared_files']}, indent=2))
        return 0 if record['status'] == 'PASS' else 1
    except BaseException as error:
        record.update(status='FAILED', finished_utc=utc(), error=str(error))
        write_json(output/'run_manifest.json', record)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('check', help='Verify packaged source and reference file integrity; no dataset required')
    p = sub.add_parser('run', help='Run from raw releases or a private local feature bundle')
    p.add_argument('--output', type=Path, required=True, help='New output directory; existing paths are refused')
    p.add_argument('--profile', choices=('core', 'smoke', 'full'), default='full')
    p.add_argument('--wesad', type=Path, help='Directory containing WESAD S2, S3, ... folders')
    p.add_argument('--noneeg', type=Path, help='Directory containing Non-EEG Subject*_AccTempEDA/SpO2HR records')
    p.add_argument('--input-bundle', type=Path, help='Private cache with manifests/generated and reports/generated (see DATA.md)')
    p.add_argument('--simulation-python', type=Path, help='Python from the pinned simulation environment')
    p = sub.add_parser('compare', help='Compare an existing run with aggregate reference CSVs')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--full', action='store_true', help='Require every reference CSV')
    args = parser.parse_args()
    if args.command == 'check':
        result = source_integrity(); print(json.dumps(result, indent=2))
        return int(result['status'] != 'PASS')
    if args.command == 'compare':
        result = compare_run(args.output, args.full)
        print(json.dumps({k:v for k,v in result.items() if k != 'comparisons'}, indent=2))
        return int(result['status'] != 'PASS')
    return run(args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as error:
        print(f'ERROR: {error}', file=sys.stderr)
        raise SystemExit(1)
