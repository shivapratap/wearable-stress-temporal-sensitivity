"""Generate WESAD and Non-EEG technical windows using the frozen rules."""
import json
from pathlib import Path
from provenance_segmentation import (ROOT, noneeg_intervals, wesad_intervals,
                                      make_windows, wesad_bounds, validate_windows)

def main():
    noneeg, exceptions_n = noneeg_intervals()
    wesad, exceptions_w = wesad_intervals()
    if any(x['exception'] != 'temperature_attachment' for x in exceptions_n + exceptions_w):
        raise RuntimeError(f'Unexpected source exceptions: {exceptions_n + exceptions_w}')
    out = ROOT / '01_data/manifests/windows_60s'
    out.mkdir(parents=True, exist_ok=True)
    for intervals, name, bounds in ((noneeg, 'noneeg', None), (wesad, 'wesad', wesad_bounds)):
        windows, _ = make_windows(intervals, bounds)
        if len(windows) == 0 or not (validate_windows(windows)['validation_status'] == 'PASS').all():
            raise RuntimeError(f'Invalid {name} windows')
        windows.to_csv(out / f'{name}_windows_60s.csv', index=False)
        print(json.dumps({'dataset': name, 'windows': len(windows)}), flush=True)

if __name__ == '__main__': main()
