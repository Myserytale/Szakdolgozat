# Thesis Overview and Spindle-Detection Methodology

**Working title:** *Sleep Spindle, Infraslow Oscillation and HRV Coupling in Polysomnography*

This document summarizes the implemented analysis, provides thesis-ready methods and limitations text, and identifies the main improvements needed before treating the exploratory findings as inferential results. It complements `analysis/methodology.docx`, which documents the ECG preprocessing and HRV pipeline, and `PLOTS.md`, which indexes the generated figures.

## 1. Thesis overview

### Research aim

The project investigates the temporal organization of non-rapid eye movement (NREM) sleep and its association with cardiac dynamics. In particular, it examines whether sleep-spindle occurrence and sigma-band activity vary with ECG-derived heart-rate variability (HRV), and whether spindle activity is organized on infraslow timescales. The analysis combines event-level spindle detection, sleep-stage-resolved EEG spectral measures, ECG-derived RR-interval measures, and infraslow time-series analysis.

The central relationship is associative, not causal: simultaneous EEG and ECG recordings can show coordinated changes but cannot, by themselves, establish that a neural spindle event causes a cardiac response or vice versa.

### Data and analysis pipeline

The repository contains 14 polysomnographic recordings at 256 Hz, spanning two coded participant series and seven recording sessions per series. The pipeline reads scalp EEG, ECG, hypnograms and artifact annotations; analyzes sleep stages and EEG spectral power; detects spindles with custom, dip-bridged and YASA methods; computes ECG-derived beat intervals and HRV; and aligns the outputs for full-night, segment-level and event-level plots. The current analyses use C3 for several spindle and HRV comparisons and P3 for the parietal sigma–cardiac infraslow analysis.

The ECG pipeline cleans the ECG, detects and corrects R peaks, removes implausible RR intervals, and calculates time-domain, frequency-domain and nonlinear HRV measures. ECG analysis is divided at 20-minute boundaries and further split at sleep-stage transitions. Segments carry quality-control fields and are marked usable according to prespecified criteria. The separate infraslow coupling analysis cleans the beat series and interpolates instantaneous heart rate to a 4-Hz grid.

For spindle analysis, the project compares a threshold-based custom detector and a dip-bridged variant with YASA. It also examines stage-wise EEG power, slow-wave power, spindle density and fast/slow spindle summaries. Infraslow spindle organization is assessed using a binary spindle-event train and an excess-infra-power (EIP) comparison against shuffled surrogates.

The primary spindle–HRV analysis uses each continuous N2 hypnogram bout containing `≤20%` `C3` EEG artifact (`--max-eeg-artifact-frac 0.20`; `--max-eeg-artifact-frac 0.0` reproduces strict zero-artifact splitting). Tolerating brief EEG artifacts prevents isolated `C3` glitches from shattering 5-minute ECG windows; spindle density is normalized per *clean EEG minute* inside each bout, and spindles are assigned by event midpoint and divided into slow (<13 Hz) and fast (≥13 Hz) events. The identical EDF sample interval is passed to the ECG quality, R-peak correction, RR filtering and HRV pipeline. Both ECG and EEG usability flags remain attached to each interval, and descriptive Spearman correlations (annotated with interval count `n` per night) are calculated separately within each recording for spindle density versus log HF power and RMSSD. Frequency-domain HRV is not reported for intervals shorter than 300 seconds; shorter intervals can still contribute time-domain metrics such as RMSSD if they pass ECG and EEG quality checks. Since interval durations vary and are not adjusted for in these descriptive correlations, results should be interpreted cautiously. No interval-level p-values are used.

The analysis is implemented in `initial_edf_parsing/ecg/n2_window_coupling.py` and is run from the project root with `.venv/bin/python initial_edf_parsing/ecg/n2_window_coupling.py`. It produces a segment-level CSV, within-recording and participant-level descriptive summaries, and a plot of recording-specific correlations (`n2_segment_coupling.png`). An optional `--window-sec 300` retains fixed-window analysis (`n2_window_coupling_300s.png`) as a sensitivity comparison. The dataset contains 14 recordings across two coded participants, with repeated sessions per participant. Respiration is checked in each EDF but is not processed as a covariate; no respiration channel was found in the recordings inspected, so HF-HRV associations are not respiration-adjusted.

### Exploratory findings currently documented

The plot index reports analyses across 575 usable N2 segments from the 14 recordings. Within-participant z-scored correlations are negative between segment mean heart rate and fast-spindle density (*r* = −0.20) and slow-spindle density (*r* = −0.16); the pooled unadjusted association has the opposite sign (*ρ* = +0.35). The same plot reports a stronger negative within-participant association between log HF power and fast-spindle density (*r* = −0.22) than slow-spindle density (*r* = −0.05). These are descriptive, exploratory results: the segments are repeated observations from only two participant series and are not independent biological replicates.

The infraslow EIP figure for one N2 recording reports a peak near 43 mHz (approximately a 23-second period). This differs from the approximately 20-mHz/50-second spindle-band rhythm described by Lecci et al. (2017). The observed peak should therefore be described as a dataset-specific exploratory estimate, not as a replication of the published 0.02-Hz rhythm. The infraslow plots (`ecg_spindle_micro_and_infraslow.png`) also report a small night-level lagged association between filtered parietal sigma activity and heart-rate variation; this should be treated as exploratory until evaluated with participant-level uncertainty and stronger null models.

## 2. Thesis-ready methods: custom spindle detection

The standard custom detector was implemented as a single-channel, amplitude-envelope threshold method. For each EEG recording, the signal was filtered between 11 and 16 Hz using a fourth-order Butterworth band-pass filter in second-order-section form. Forward–backward filtering was used to obtain a zero-phase filtered signal. The analytic signal was calculated using the Hilbert transform, and its magnitude was used as the spindle-band amplitude envelope.

The detection threshold was calculated from artifact-free N2 samples as the mean envelope amplitude plus 1.5 standard deviations. Samples exceeding this threshold within the eligible detection mask were grouped into contiguous candidate events. Events with durations outside 0.5–2.5 seconds were discarded. For each retained event, the implementation estimates a peak frequency from a Hann-windowed segment and a zero-padded FFT; it records amplitude as the maximum absolute voltage in the corresponding unfiltered EEG segment.

A second, dip-bridged variant was implemented to reduce fragmentation when the envelope briefly falls below threshold. It initially uses the same 1.5-standard-deviation threshold. Adjacent above-threshold segments are merged when the intervening dip is no longer than 0.2 seconds, each segment is at least 0.05 seconds long, the detection mask remains valid across the gap, and the combined envelope reaches a higher confirmation threshold of 2.0 standard deviations. The final merged event must still satisfy the 0.5–2.5-second duration criterion.

The custom detector is compared with YASA as an algorithmic reference. In the saved single-recording benchmark, the comparison uses C3 from one recording, 183.05 minutes of clean N2, and event matching at intersection-over-union (IoU) ≥ 0.2. The standard custom detector uses an 11–16-Hz band, whereas the benchmark’s default YASA detector uses 12–15 Hz. Consequently, this comparison reflects both implementation and parameter differences and should not be interpreted as a controlled comparison of algorithms under identical settings.

## 3. Why the custom detections are weak

In the saved default-band benchmark, the standard custom detector identified 242 events and YASA identified 482. At IoU ≥ 0.2, event-level precision was 0.661, recall was 0.332 and F1 was 0.442 for the custom detector relative to YASA. Sample-level F1 was 0.371. The dip-bridged method increased event recall to 0.606 and event F1 to 0.537, but precision fell to 0.483 and the number of custom events rose to 605. These results show a sensitivity–specificity trade-off: bridging recovers more YASA-matched events but also produces substantially more unmatched detections.

These are agreement statistics against YASA, not accuracy against expert labels. No independent, consensus-scored spindle annotation set is represented in this benchmark. YASA is a useful comparator, but it is not biological ground truth; spindle boundaries and event labels vary across human scorers and automated methods (Warby et al., 2014; Lacourse et al., 2019).

Several properties of the current detector plausibly contribute to the mismatch:

1. **One global amplitude threshold.** A mean-plus-standard-deviation threshold over all clean N2 samples is sensitive to skewed envelope distributions, recording-specific amplitude, channel/reference differences and changes in background activity during the night. A single cut-off does not adapt to local amplitude or distinguish spindle activity from other high-amplitude sigma-band bursts.
2. **Limited event morphology criteria.** The standard detector accepts a sufficiently long envelope crossing in the selected band. It does not independently require spindle-like waxing and waning, a minimum number of oscillatory cycles, a peak-to-background contrast, or a measure of how well the band-limited waveform resembles a spindle. A band-limited transient or artifact can therefore resemble a candidate event.
3. **Hard thresholding can split or miss events.** A brief envelope dip divides an event into multiple intervals; the duration filter can then reject the fragments. Conversely, lowering the threshold can join unrelated activity or increase false positives. The dip-bridged variant addresses some splits but can also merge distinct events across short gaps.
4. **Filter and envelope boundary effects.** Filtering and Hilbert-envelope calculation are performed on the continuous recording before the stage/artifact mask is applied. Activity near recording edges, stage transitions or masked artifacts can influence nearby envelope values. The mask prevents many ineligible samples from being labeled as events, but it does not prevent the preceding filtering operation from being influenced by those samples.
5. **Comparator settings are not fully harmonized.** The custom and default YASA detectors use different spindle frequency ranges (11–16 versus 12–15 Hz), and different detection criteria. The benchmark therefore cannot isolate the effect of the envelope-threshold algorithm alone.
6. **Threshold tuning risks overfitting.** The saved sweep reaches a higher custom F1 at a 1.0-SD threshold than at the default 1.5-SD threshold, but this sweep was evaluated against YASA on the same recording used to assess performance. The optimum is not an independent estimate of generalization performance.
7. **Optional channel coincidence is not a gold-standard safeguard.** Requiring a detection to coincide across several channels may remove isolated artifacts, but real spindles can be spatially localized or have different amplitudes across channels. Coincidence filtering should be reported as a separate analysis choice, not assumed to improve validity in every case.

The literature provides a rationale for these concerns. Expert spindle scoring itself is variable (Warby et al., 2014). The A7 method developed by Lacourse et al. (2019), for example, combines absolute and relative sigma power with signal-correlation criteria and was evaluated against expert consensus. Lázár et al. (2019) also emphasize that infraslow spindle-event analyses depend on detection choices and signal-processing settings.

## 4. Recommended improvements

### Highest priority: validate against human annotations

Create a stratified, manually reviewed subset of clean EEG that includes N2 and other analyzed stages, different recording sessions, and a range of signal quality. Use at least two trained scorers where feasible and adjudicate disagreements into a consensus reference. Report inter-scorer agreement as well as custom-versus-consensus and YASA-versus-consensus performance. Keep YASA as a comparator, not as the sole label source.

Report event-level precision, recall and F1 at more than one IoU threshold (including the current 0.2 threshold and stricter values), sample-level overlap metrics, and onset/offset errors. State the matching rule and reference annotation procedure. Do not select the detector threshold on the same recordings used for final performance reporting.

### Improve the detector comparison

For a fair algorithm comparison, harmonize the analyzed stage, artifact mask, channel, frequency range and duration limits. Report a second comparison using each algorithm’s recommended defaults if those defaults are scientifically relevant. Tune thresholds on training recordings and evaluate them on held-out recordings; with only two participant series, held-out performance will remain highly uncertain, so additional participants would be needed for population-level claims.

Test a detector with adaptive or robust channel-specific baselines and additional spindle-shape criteria. Compare the standard and bridged variants against YASA and expert consensus, and retain the current simple detector as a transparent baseline. For event matching, consider maximum-weight bipartite matching rather than greedy matching, and document how one-to-many splits and merged events are handled.

### Strengthen the EEG–ECG statistical design

Treat the 14 recordings and hundreds of N2 segments as repeated observations nested within two participants, not as hundreds of independent participants. With the present sample, emphasize individual trajectories and descriptive estimates; avoid population-level significance claims based on segment-level Pearson tests. If the intended conclusion is population-level, expand the participant sample. Otherwise, describe the work explicitly as an exploratory repeated-recording case series.

Predefine a small number of primary outcomes—for example, N2 fast-spindle density, HF-HRV, and infraslow spindle–heart coupling—and account for sleep stage, recording session, time of night/circadian phase, respiration and arousals. The five-minute N2-window analysis avoids pooling sleep stages and reports recording-specific descriptive associations, but it does not yet adjust for time-of-night trends or model within-recording temporal dependence. Report effect sizes and uncertainty at the participant or recording level. Use block-based or phase-randomized surrogates that preserve autocorrelation when testing temporal coupling.

For infraslow analysis, report the number and duration of clean segments and the number of observed cycles per segment. A 0.02-Hz cycle lasts about 50 seconds; 256-second segments contain only about five such cycles. Test whether conclusions persist across segment lengths, frequency bands, spindle definitions and surrogate choices. Increase the number of surrogates beyond 30 for inferential null distributions, and distinguish a broad infraslow excess from a narrow, reproducible oscillatory peak.

Because HF-HRV depends on respiratory modulation, use recorded respiration as a covariate or stratification measure where available. Interpret HRV indices as ECG-derived proxies of autonomic modulation, not direct measurements of sympathetic or parasympathetic nerve firing. Avoid treating LF/HF as a direct “sympathovagal balance” measure.

### Suggested thesis structure

1. Background: NREM microarchitecture, spindle physiology, infraslow organization, ECG-derived HRV and brain–heart interaction.
2. Research questions and hypotheses, with primary outcomes stated in advance.
3. Dataset, PSG preprocessing, sleep-stage/artifact handling, spindle detectors and ECG/HRV methods.
4. Detector validation against expert consensus, followed by spindle–HRV and infraslow analyses.
5. Results separated into detector performance, descriptive sleep-stage trends, and within-recording coupling.
6. Discussion of effect sizes, uncertainty, repeated-measures structure, detector limitations and generalizability.

## 5. References

- Lacourse, K., Delfrate, J., Beaudry, J., Peppard, P., & Warby, S. C. (2019). A sleep spindle detection algorithm that emulates human expert spindle scoring. *Journal of Neuroscience Methods, 316*, 3–11. https://doi.org/10.1016/j.jneumeth.2018.08.014
- Lázár, Z. I., Dijk, D.-J., & Lázár, A. S. (2019). Infraslow oscillations in human sleep spindle activity. *Journal of Neuroscience Methods, 316*, 22–34. https://doi.org/10.1016/j.jneumeth.2018.12.002
- Lecci, S., Fernandez, L. M. J., Weber, F. D., Cardis, R., Chatton, J.-Y., Born, J., & Lüthi, A. (2017). Coordinated infraslow neural and cardiac oscillations mark fragility and offline periods in mammalian sleep. *Science Advances, 3*(2), e1602026. https://doi.org/10.1126/sciadv.1602026
- Mikutta, C., et al. (2022). Co-ordination of brain and heart oscillations during non-rapid eye movement sleep. *Journal of Sleep Research, 31*(2), e13466. https://doi.org/10.1111/jsr.13466
- Naji, M., Krishnan, G. P., McDevitt, E. A., Bazhenov, M., & Mednick, S. C. (2019). Coupling of autonomic and central events during sleep benefits declarative memory consolidation. *Neurobiology of Learning and Memory, 157*, 139–150. https://doi.org/10.1016/j.nlm.2018.12.008
- Warby, S. C., et al. (2014). Sleep-spindle detection: Crowdsourcing and evaluating performance of experts, non-experts and automated methods. *Nature Methods, 11*(4), 385–392. https://doi.org/10.1038/nmeth.2855
