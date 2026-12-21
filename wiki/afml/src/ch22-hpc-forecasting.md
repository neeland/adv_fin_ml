---
marp: true
paginate: true
size: 16:9
math: katex
title: "AFML Ch. 22 · High-Performance Computational Intelligence and Forecasting Technologies"
footer: "adv_fin_ml · AFML Learning Wiki · built 2026-12-21 from frozen 31-month sweeps"
style: |
  section { font-family: Inter, ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif;
    color: #191919; background: #ffffff; padding: 48px 64px; font-size: 24px; }
  section h1 { color: #191919; font-size: 44px; font-weight: 750; letter-spacing: -0.02em;
    margin: 0 0 16px; }
  section h2 { font-size: 32px; font-weight: 700; letter-spacing: -0.01em; margin: 0 0 14px; }
  section.lead { justify-content: center; }
  section.lead h1 { font-size: 54px; }
  section .kicker { font-size: 16px; text-transform: uppercase; letter-spacing: .12em;
    color: #257de0; font-weight: 700; margin-bottom: 6px; }
  section p, section li { line-height: 1.42; }
  section small, section .note { color: #666666; font-size: 17px; }
  section code { font-size: .84em; background: #f3f5f8; padding: 1px 6px; border-radius: 4px; }
  section table { font-size: 15.5px; border-collapse: collapse; width: 100%; }
  section th, section td { padding: 6px 10px; }
  section th { text-align: left; border-bottom: 2px solid #c2c2c2; background: none; }
  section td { border-bottom: 1px solid #e7e7e7; background: none; }
  section blockquote { border-left: 4px solid #257de0; color: #191919; font-size: 20px;
    margin: 10px 0; padding: 4px 16px; background: #f8fafd; }
  .tiles { display: flex; gap: 16px; margin: 16px 0; }
  .tile { flex: 1; border: 1.5px solid #e7e7e7; border-radius: 12px; padding: 16px 18px; }
  .tile b { display: block; font-size: 38px; font-weight: 750; letter-spacing: -0.02em; }
  .tile span { color: #666666; font-size: 16px; }
  .cols { display: flex; gap: 28px; align-items: flex-start; }
  .cols > div { flex: 1; }
  .ok { color: #006c10; font-weight: 700; }
  .bad { color: #dc3c3d; font-weight: 700; }
  .mix { color: #b56500; font-weight: 700; }
  .pill { display: inline-block; padding: 2px 9px; border-radius: 999px; font-size: 14px;
    font-weight: 700; }
  .pill-ok { background: #e8f5e9; color: #006c10; }
  .pill-bad { background: #fdecea; color: #dc3c3d; }
  .pill-mix { background: #fff4e0; color: #b56500; }
  .pill-open { background: #eef2f7; color: #4a5568; }
  section.text { padding: 34px 60px 44px; font-size: 19px; place-content: start; }
  section.text h2 { font-size: 29px; margin: 0 0 8px; }
  section.text .kicker { font-size: 13px; margin-bottom: 2px; }
  section.text p, section.text li { line-height: 1.38; }
  section.text p, section.text ul, section.text ol { margin: 0 0 9px; }
  section.text table { font-size: 16px; margin: 4px 0 10px; }
  section.text th, section.text td { padding: 4px 10px; }
  section.text blockquote { font-size: 18px; margin: 6px 0; }
  section.text pre { font-size: 15px; line-height: 1.34; margin: 4px 0 10px; padding: 10px 14px; }
  section.text .katex-display { margin: 8px 0; }
  section.text img { max-height: 235px; }
  section.dense { padding-top: 32px; font-size: 20px; }
  section.dense h2 { font-size: 28px; }
  section.dense table { font-size: 14px; }
  section.dense th, section.dense td { padding: 3px 10px; }
  section.dense img { max-height: 340px; }
  section img { max-height: 410px; display: block; margin: 8px auto; }
  footer { color: #9c9c9c; font-size: 13px; }
---
<!-- _class: lead -->
<div class="kicker">Part 5 · High-Performance Computing · Chapter 22 Summary · Audible PDF pp. 207-218</div>

# Ch. 22 · High-Performance Computational Intelligence and Forecasting Technologies

Guest chapter (LBNL/NERSC): bare-metal HPC software (MPI, HDF5, in-situ ADIOS) cuts Flash Crash VPIN/HHI analysis from hours to seconds and avoids 2–10× cloud virtualisation slowdowns.

<div class="tiles">
  <div class="tile"><b>234×</b><span>512-core MPI speedup</span></div>
  <div class="tile"><b>720×</b><span>C++/HDF5 VPIN speedup</span></div>
  <div class="tile"><b>2–10×</b><span>cloud VM slowdown</span></div>
</div>

<div class="note">Sections: §22.1–22.8 (Wu &amp; Simon, LBNL) · Notebooks: <code>scripts/sweep.py</code> (<code>gpu-swarm</code>) ✅</div>

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch21-brute-force-quantum.html">← Ch. 21</a> · <b>Chapter 22 of 22</b></div>

---

<div class="kicker">Ch. 22 · Core Theory & Equations · §22.1–22.8 (Wu &amp; Simon, LBNL)</div>

## HPC vs. commercial cloud & the MPI / HDF5 / ADIOS triad

- **Flash Crash catalyst (§22.1–22.2):** SEC/CFTC took **5 months** to analyse ~20 TB from May 6, 2010; DOE/NERSC HPC routinely processes hundreds of TB in minutes.
- **HPC vs. Cloud (§22.3–22.4):** cloud optimises throughput across independent objects with distributed node storage & **virtualised** networking (running coupled scientific codes **2–10× slower**, up to 53×, and costing **1.5–7× more** TCO in Magellan/NAS studies); HPC uses bare-metal InfiniBand + concentrated parallel storage for low-latency coupled streams.
- **Core HPC software triad (§22.5):**
  1. **MPI (§22.5.1):** portable point-to-point & collective inter-node messaging (MPICH).
  2. **HDF5 (§22.5.2):** compressed, indexed multi-dimensional binary arrays (beats ASCII I/O by **21×**).
  3. **In-Situ Processing (§22.5.3):** ADIOS + ICEE analyse/filter streams *in-flight* to bypass slow disk growth (<5%/yr vs. 2×/18 mo CPU).


---

<div class="kicker">Ch. 22 · Pitfalls, Benchmarks & Evidence · Audible PDF pp. 207-218</div>

## CIFT financial & scientific benchmarks (§22.6)

| Case study (§22.6) | Key engineering & empirical result |
|---|---|
| **Flash Crash VPIN & HHI (§22.6.4)** | Serial HDF5 cut ASCII runtime **21×** (3.5 hr → 604 s); 512-core MPI reached **2.58 s** (**234×** speedup); HDF5 indexing added **3.7×** |
| **Global VPIN calibration (§22.6.5)** | 67 mo × 100 futures: C++/HDF5 cut 18 min → **1.5 s** (**720×**); global tuning cut false alarms **20% → 7%** (<1% on rates/index) |
| **Non-uniform FFT on ticks (§22.6.6)** | Irregular natural-gas ticks exposed daily (`366/yr`), weekly (`52/yr`), and **>10× once-per-minute (`527,040/yr`) TWAP spikes** in second 1 |
| **Cross-domain CIFT (§22.6.1–3)** | Supernovae (11 hr), fusion blobs (ms/step), smart-meter peaks (white-box LTAP beat recursive GTB error drift) |


---

<div class="kicker">Ch. 22 · Exercises & Primary Resources (quantresearch.org)</div>

## Applied synthesis drills & repo workflow (Ch. 22)

*(Note: AFML Chapter 22 ends at §22.8 Acknowledgments with no numbered book exercises; practical drills derived from §22.4–22.6:)*
1. **Binary vs. ASCII I/O (§22.5.2, §22.6.4):** Benchmark Parquet/HDF5 against gzipped CSV on `DOGEUSDT 2022-10` (9.7M ticks) and measure read latency and disk footprint.
2. **Non-uniform FFT for TWAP detection (§22.6.6):** Apply a Lomb–Scargle periodogram / NUFFT to irregular Binance trade timestamps and test for once-per-minute (`1/60 Hz`) and 8-hour funding periodicities.
3. **Distributed sweeps in `adv_fin_ml`:** Inspect `scripts/sweep.py` (`gpu-swarm` resumable work queue across free local/Kaggle workers) — the modern lightweight analogue of CIFT's batch orchestration.

- **YouTube:** [The Microstructure of the Flash Crash…](https://youtu.be/IngpJ18AhWU)
- **Slides:** [ORIE 5256 Lecture 9/10: High-Performance…](https://ssrn.com/abstract=3270316)

<div class="note"><a href="index.html">← Wiki Index</a> · <a href="ch21-brute-force-quantum.html">← Ch. 21</a> · <b>Chapter 22 of 22</b></div>
