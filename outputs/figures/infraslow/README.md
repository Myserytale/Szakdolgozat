# Infraslow Spindle Oscillations (`infraslow/`)

[← All Figure Categories](../README.md) · [Root `PLOTS.md`](../../../PLOTS.md)

## 1. NREM2 Excess Infra Power (EIP) & Smoothed Spindle Rate

![NREM2 Excess Infra Power](excess_infra_power.png)

- **Script:** [`excess_infra_power.py`](../../../initial_edf_parsing/infraslow/excess_infra_power.py) (core math in [`infraslow.py`](../../../initial_edf_parsing/infraslow/infraslow.py))
- **Data & Method:** `BB0008_SP2.edf` (`C3`, clean NREM2); YASA spindles converted to a 4 Hz binary square wave on contiguous `≥256 s` segments; 256 s Hann Welch PSD (75% overlap) vs. 30 duration- and gap-permuted surrogates (*Lázár et al., 2019*).
- **What It Shows:** **Top-left:** semi-log PSD (3–60 mHz) of real vs. surrogate trains. **Top-right:** relative $\text{EIP}(f) = \text{PSD}_{\text{orig}}/\text{PSD}_{\text{perm}} - 1$ (3–60 mHz) with integrated 0–35 mHz excess and peak ISO. **Bottom:** longest clean N2 binary spindle train (500 s) + 10 s Gaussian-smoothed rate (/min).

---

## 2. Reproduction of Fig. 5a of Lázár, Dijk & Lázár (2019)

![Fig 5a Reproduction](fig5_reproduction.png)

- **Script:** [`fsa.py`](../../../initial_edf_parsing/infraslow/fsa.py)
- **Data & Method:** Parietal `P3-A2` clean NREM2 YASA spindles (8–15 Hz) on contiguous `≥256 s` segments; log–log Welch PSD (`0.0039–2.0 Hz`) of the 4 Hz binary spindle square signal vs. shuffled reference.
- **What It Shows:** **Left:** single recording (`BB0008_SP3.edf`). **Right:** grand mean across all 14 recordings, revealing broadband infraslow excess (`<0.05 Hz`) above the flat surrogate baseline and identical `>0.3 Hz` pulse-duration roll-off.
