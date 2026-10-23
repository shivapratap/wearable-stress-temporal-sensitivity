# HR measurement decision for Stage 1

This is the frozen measurement specification used by Stage 1. No threshold or alignment convention was selected using labels or classification results.

WESAD wrist data contain BVP at 64 Hz, not a recorded HR channel. The frozen derivation rule is:

1. Use wrist BVP only; do not substitute chest ECG or a chest-derived reference.
2. Apply a zero-phase third-order Butterworth band-pass filter from 0.5 to 4.0 Hz to each 60-second BVP segment.
3. Detect positive peaks with a minimum separation of 0.273 seconds (220 bpm upper bound) and an adaptive prominence threshold of `max(0.5 × MAD, 0.1 × IQR)` of the filtered segment. Do not tune this threshold by stress label or classification result.
4. Retain only consecutive inter-beat intervals from 0.273 to 2.0 seconds (30–220 bpm). Report window HR as the median of `60 / IBI_seconds`, in bpm; do not interpolate across rejected gaps.
5. A WESAD 60-second HR window is usable only when the **sum of accepted IBI durations** is at least 45 seconds and there are at least 8 accepted intervals. Rejected gaps contribute zero usable seconds; the first-to-last-peak span is not counted across a rejected gap. Otherwise it is marked `HR_INVALID_POOR_BVP` and contributes no HR value.

Non-EEG contains recorded HR in the `Subject*_SpO2HR` WFDB record at 1 Hz. Decode the header gain/baseline into bpm, retain finite values from 30 through 220 bpm inclusive, and require at least 45 valid samples in a 60-second window. Otherwise mark the window `HR_INVALID_MISSING_OR_IMPLAUSIBLE`; do not impute missing values. This rule is applied identically to all participants.

The participant-level HR feasibility rule is defined on **valid scored windows**, not total condition windows. The earlier requirement of three usable windows per primary condition is corrected before modelling because the frozen endpoint audit reserves the first three Relaxation 1/Baseline windows for calibration. Non-EEG Relaxation 1 has 5 complete windows for 18 participants (300–303 seconds) and 4 for Subject12 and Subject20 (298 seconds), so it leaves 2 or 1 scored windows respectively. The exact arithmetic is in `manifests/generated/STAGE0_NONEEG_RELAX1_ARITHMETIC.csv`. A participant is retained in the HR-specific primary comparison if at least one valid scored HR window exists in each primary class: WESAD scored Baseline and Stress, or Non-EEG scored Relaxation 1 and Cognitive Stress. Participants failing this rule are excluded from the HR-specific endpoint only, with the reason recorded; this does not alter raw intervals or eligibility for other modalities. This is a pre-modelling feasibility correction, not a response to classifier results.

The primary common HR feature is exactly one scalar per valid scored 60-second window: the median accepted beat-to-beat HR, in bpm, under the rule above. No HRV, IBI variability, or first-difference HR feature is claimed. Such features would require a separately specified and validated comparable within-window HR series in both datasets.

The remaining non-scientific implementation check is to unit-test this frozen rule on representative raw BVP and WFDB HR files before Stage 1, including the separate-record alignment limitation documented in the Stage 0 audit. The cross-dataset measurement is intentionally non-equivalent in provenance—derived wrist BVP HR for WESAD versus recorded HR for Non-EEG—and must be reported as such. This choice was not made from classifier performance.

## Non-EEG alignment status

The two Non-EEG records are not source-verified as sharing sample zero. The local headers omit WFDB base time/date fields and signal-skew fields; the `.atr` files annotate only the AccTempEDA record; `RECORDS`, `ANNOTATORS`, and `subjectinfo.csv` provide no cross-record timing metadata. The PhysioNet dataset page documents the two-record structure and one annotation file per subject but does not specify a cross-record start offset. The authors’ cited SiPS methods publication is linked by PhysioNet, but the publicly accessible dataset documentation does not add a synchronization rule. Same-start is therefore an explicit provisional assumption, not a verified fact.

For the primary three-signal Stage 1 table, the first sample of `SpO2HR` is aligned to the first sample of `AccTempEDA` (same-start). This is an explicit, unverified convention adopted for reproducible primary analysis; it is not source-verified synchronization. The 6.125-second duration difference does not establish which record started first. Table metadata records `NONEEG_SAME_START_UNVERIFIED` and `hr_alignment_shift_sec=0`.

`src/noneeg_alignment_check.py` and the Stage 1 audit perform a label-blind uncertainty check at fixed illustrative shifts of -5, -2, -1, +1, +2, and +5 seconds. They report changed 60-second HR values and validity without using condition labels. These shifts are not estimates of the true offset.
