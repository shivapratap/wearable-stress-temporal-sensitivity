# Stage 1 alignment-independent EDA/temperature specification

This specification applies identically to WESAD and Non-EEG. It is limited to
raw EDA and skin-temperature quality/features; it does not solve the pending
Non-EEG HR-to-annotation alignment and does not create the common three-signal
table.

## Window source and timing

`src/stage1_partial.py` reconstructs intervals from WESAD raw label runs and
Non-EEG `AccTempEDA.atr` annotations. Each complete window is anchored at the
condition interval start and is represented as the half-open interval
`[start, start + 60 s)`. A window never crosses an annotation boundary. The
incomplete tail of each interval is recorded in
`manifests/generated/STAGE1_WINDOW_EXCLUSIONS.csv`; no transition window is
created. WESAD EDA/TEMP are read at 4 Hz (240 samples/window). Non-EEG EDA and
temperature are read at 8 Hz (480 samples/window). Annotation-clock and
sensor-clock sample indices are both retained in the manifest.

The first three windows of WESAD Baseline and the first raw Non-EEG Relaxation
1 block are `calibration_baseline_reserved`. Primary scored roles are
`primary_rest_scored` and `primary_stress_scored`. Later Relax blocks and
other raw conditions remain in the manifest as diagnostic/non-primary roles.

## Features and units

For each channel, using the finite samples in the native-rate slice and no
resampling, the code computes: mean, median, population standard deviation,
population variance, minimum, maximum, range, RMS, mean absolute value, mean
first difference per second, population standard deviation of first
differences per second, and mean absolute first difference per second. If
`x[i]` is the finite native-rate sequence and `fs` is 4 Hz for WESAD or 8 Hz
for Non-EEG, the derivative sequence is
`dx_dt[i] = fs * (x[i+1] - x[i])`. Thus all three dynamics features have
channel-units/second, not channel-units/native-sample. RMS is
`sqrt(mean(x^2))`.

WESAD EDA uses the source wrist EDA unit (microsiemens, as documented by the
local WESAD README); WESAD TEMP is degrees C. Non-EEG EDA retains the WFDB
header unit `NU` and is not silently converted to microsiemens; Non-EEG
temperature is degrees C. Feature column names identify the channel and
formula. Because `NU` has no demonstrated physical conversion in the original
Non-EEG documentation, Non-EEG EDA levels and their derived statistics are
not claimed to be physically comparable to WESAD EDA.

## Missing-sample and quality rule

There is no imputation. A window is feature-eligible only when each channel
has the full expected 60-second slice, at least two finite samples, and at
least 90% finite samples. Non-finite values are omitted from the calculation
only when that quality rule is met. A failure in either EDA or temperature
marks the window excluded from the partial feature output with an explicit
reason. This rule is fixed without reference to stress/rest differences.

## Three-signal Stage 1 convention

The primary three-signal table uses exactly one HR feature, `hr_median_bpm`.
For WESAD it is derived from wrist BVP under the frozen rule in
`docs/HR_DERIVATION_PROPOSAL.md`. For Non-EEG it is the median of valid
recorded 1-Hz HR samples under the recorded-HR rule. The primary convention
aligns the first `SpO2HR` sample to the first `AccTempEDA` sample. Metadata
records `NONEEG_SAME_START_UNVERIFIED` and zero shift. This is an explicit,
unverified assumption, not verified synchronization; the 6.125-second
duration difference does not establish the offset. Fixed label-blind shifts
are reported separately as sensitivity checks, not as offset estimates. No
HRV or HR-dynamics features are included.
