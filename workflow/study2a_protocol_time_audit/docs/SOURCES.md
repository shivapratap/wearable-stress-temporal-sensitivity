# Original public releases

## WESAD

Primary source: [WESAD public release](https://ubi29.informatik.uni-siegen.de/usi/data_wesad.html). The source page identifies the original ICMI 2018 release and states that the original data are a 2.5 GB ZIP containing chest and wrist recordings plus subject self-reports. The local release is already present under `../Raw Data/WESAD/`; the audit checks it in place and does not use processed feature tables. The source page describes scientific, non-commercial use with attribution. Because the source page does not state a machine-readable version number or SPDX identifier, the repository records that wording rather than inventing a license label.

Expected raw content is 15 subject folders (`S2` through `S17`, excluding `S12`), each containing a synchronized `.pkl` recording, an Empatica E4 ZIP, a subject readme, Respiban text, and a questionnaire, plus the WESAD README PDF. The source README identifies the chest channels as ECG, EDA, EMG, respiration, temperature, and 3-axis acceleration at 700 Hz, and wrist channels as BVP at 64 Hz, EDA/TEMP at 4 Hz, and ACC at 32 Hz. The Stage 0 auditor verifies the actual array shapes and the synchronized 700-Hz label stream directly from each pickle.

## PhysioNet Non-EEG

Primary source: [Non-EEG Dataset for Assessment of Neurological Status, v1.0.0](https://physionet.org/content/noneeg/1.0.0/), DOI [10.13026/C26Q2Z](https://doi.org/10.13026/C26Q2Z). The release page states 20 healthy subjects, seven stages, WFDB records, one state annotation file per subject, and a 2017-07-19 v1.0.0 release under the Open Data Commons Attribution License v1.0.

The documented sequence is First Relaxation (5 min), Physical Stress, Second Relaxation (5 min), a 40-second instruction/miniemotional segment followed by Cognitive Stress (3 min backward sevens plus 2 min Stroop), Third Relaxation (5 min), Emotional Stress, and Fourth Relaxation (5 min). The audit does not infer missing boundaries: it decodes every local `.atr` AUX label, checks monotonicity and bounds against the 8-Hz `AccTempEDA` header, and records the resulting interval endpoints as raw sample/time provenance.

The source page does not expose a download-size number; the local mirror size is measured in `source_inventory.json`. Re-download instructions are:

```bash
wget -r -N -c -np https://physionet.org/files/noneeg/1.0.0/
```

The WESAD source page's direct download is linked there; use the original ZIP and verify the resulting file inventory before extraction.
