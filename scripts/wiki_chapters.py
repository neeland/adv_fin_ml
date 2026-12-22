"""Structured content for all 22 per-chapter AFML Marp summary decks (ch01–ch22).

Synthesised in original technical prose from the verified EPUB structure,
Audible companion PDF pointers (research/book_index.yml), quantresearch.org
links (research/quantresearch.yml), and frozen 31-month sweep statistics.
Never copies verbatim copyrighted prose.
"""

from __future__ import annotations

# Each entry defines one 4-slide 16:9 Marp summary deck:
#   slug: output filename stem (wiki/afml/html/<slug>.html)
#   chapter: two-digit chapter key matching research/book_index.yml & quantresearch.yml
#   part: Part heading for wiki/afml/html/index.html grouping
#   sections: exact AFML section range
#   notebooks: built/planned repo notebooks
#   thesis: 1-sentence lead summary
#   tiles: list of 3 (big_value, caption) tuples on Slide 1
#   slide2_title / slide2_body: Core Theory, Architecture & Key Equations (KaTeX)
#   slide3_title / slide3_body: Pitfalls, Benchmarks & Real-Data Evidence (optional @@SVG_...@@)
#   slide4_title / slide4_body: Key AFML Exercises & Practice Checklist (@@QR_LINKS@@ appended)
CHAPTER_DECKS: list[dict] = [
    {
        "slug": "ch01-financial-ml",
        "chapter": "01",
        "part": "Preamble",
        "sections": "§1.1–1.6 · Tables 1.1–1.2",
        "notebooks": "`01_data` ✅",
        "thesis": "Financial ML projects fail primarily from organisational silos (the Sisyphus paradigm), not algorithms — replace lone-wolf quants with a specialised research factory.",
        "tiles": [("6", "assembly-line stations"), ("10", "core pitfalls (Table 1.2)"), ("8", "chapter exercises")],
        "slide2_title": "Sisyphus silos vs. the Meta-Strategy assembly line",
        "slide2_body": r"""
AFML §1.2–1.3 separates specialised stations so researchers do not overfit a single backtest:

| Station (§1.3.1) | Responsibility | Repo notebooks |
|---|---|---|
| **Data curators (§1.3.1.1)** | Audit, clean, and structure tick/bar/alternative feeds | `01_data`, `02a_bars`, `02b_event_sampling` |
| **Feature analysts (§1.3.1.2)** | Reusable signal library (labels, weights, FFD, importance) | `03`, `04`, `05`, `08` |
| **Strategists (§1.3.1.3)** | White-box economic theories explaining *who loses and why* | `06`, `07`, `09`, `10` |
| **Backtesters (§1.3.1.4)** | Track trial count & PBO/DSR; report *only* to management | `11x`, `14x`, `11–15` |
| **Deployment & oversight (§1.3.1.5–6)** | HPC scaling & concave lifecycle (*cursus honorum*) | `16–19`, `18x`, `19x`, Ch. 20–22 |

* **Macroscopic vs. microscopic alpha:** simple econometric regressions mined out macroscopic gold; ML extracts abundant microscopic alpha — then strategists form testable economic theories.
""",
        "slide3_title": "Ten common pitfalls & governance rules (Table 1.2)",
        "slide3_body": r"""
* **Why silos fail (§1.2.1):** putting 50 PhDs in isolated silos guarantees either crowded low-Sharpe factors or selection-biased false positives; even 5 winners cannot carry 50 salaries.
* **Backtest overfitting as finance's "P vs. NP" (§1.6):** short series, low SNR, and no controlled lab make flexible ML hazardous; knowingly overfitting is scientific fraud (§1.3.2.6).
* **Concave allocation lifecycle (§1.3.1.6):** Embargo → Paper trading → Graduation (small size) → Re-allocation (grow with live proof) → Decommission as alpha decays.
* **Quantamental centaur (§1.1, §1.6):** human + ML beats either alone; ML discovers non-linear features ("Kepler") to guide white-box theory ("Newton").

> **Repo link (`01_data`):** We begin at Station 1 (Data Curators), auditing 9.7M Binance DOGE/USDT perpetual trades and discovering an entire missing day (`2022-10-29`) and ~25% shared-millisecond timestamps.
""",
        "slide4_title": "Exercises & primary study path (Ch. 1)",
        "slide4_body": r"""
**Selected AFML Chapter 1 Exercises:**
* **Ex 1.2 & 1.7:** Why is an independently replicated journal strategy with annualised Sharpe $> 2$ at 95% confidence still likely a false discovery, and how does separating backtesters from researchers fix it?
* **Ex 1.5 & 1.6:** Contrast classical linear econometrics with ML, and address the paradox of dismissing ML as a "black box" while trusting discretionary PMs.
* **Ex 1.1 & 1.8:** Examine cultural obstacles in discretionary-to-quantamental transitions and how auditable algorithms reduce advisor conflicts of interest.

**Action loop:** run `notebooks/01_data.ipynb` → verify `my_tick_rule` → ask *"quiz me on chapter 1"*.
""",
    },
    {
        "slug": "ch02-financial-data-structures",
        "chapter": "02",
        "part": "Part 1 · Data Analysis",
        "sections": "§2.1–2.5 · Snippets 2.1–2.4",
        "notebooks": "`01_data` · `02a_bars` · `02b_event_sampling` ✅",
        "thesis": "Replace arbitrary clock-time slices with activity/information clocks, handle multi-product rolls cleanly via the ETF trick, and sample structural events with CUSUM.",
        "tiles": [("4", "data categories (§2.2)"), ("6", "bar families (§2.3)"), ("5", "chapter exercises")],
        "slide2_title": "Information-driven bars, ETF trick & CUSUM",
        "slide2_body": r"""
* **Four data types (§2.2, Table 2.1):** *Fundamental* (release lag ~1.5 mo, backfill, revisions), *Market* (>10 TB/day FIX), *Analytics*, *Alternative* (primary, costly, privacy-sensitive).
* **Imbalance bars (§2.3.2.1–2):** close at first $T^*$ where $|\theta_{T^*}| = |\sum_{t=1}^{T^*} b_t w_t| \ge \mathbb{E}_0[T]\,|\mathbb{E}_0[b_t w_t]|$. **Runs bars (§2.3.2.3–4)** track $\max\{\sum_{b_t=1} w_t,\; \sum_{b_t=-1} w_t\}$ without netting.
* **ETF trick & PCA weights (§2.4.1–2, Snippet 2.1):** virtual $1 basket $K_t = K_{t-1} + \sum_i h_{i,t-1}\varphi_{i,t}(\delta_{i,t}+d_{i,t})$ (keep rebalance cost $c_t$ *outside* $K_t$); PCA risk weights $\beta_n = \sigma\sqrt{R_n / \Lambda_{n,n}}$, $\omega = W\beta$.
* **Symmetric CUSUM filter (§2.5.2.1, Snippet 2.4):**
  $$S_t^+ = \max(0, S_{t-1}^+ + r_t), \quad S_t^- = \min(0, S_{t-1}^- + r_t), \quad \text{fire and reset when } \max(S_t^+, -S_t^-) \ge h_t.$$
""",
        "slide3_title": "Key pitfalls & real DOGE/USDT diagnostics",
        "slide3_body": r"""
* **Why clock time fails (§2.3.1.1):** oversamples quiet hours and undersamples bursts, injecting serial correlation, heteroskedasticity, and fat tails. **Dollar bars** stay invariant to 2× price swings and share buybacks.
* **Imbalance-bar instability (`02a_bars`):** AFML omits EWMA bounds on $\mathbb{E}_0[T]$; unclipped tick imbalance bars suffer positive-feedback collapse to 1-tick bars on DOGE 2022-10. **Run bars** stay bounded.
* **Futures roll traps (§2.4.3, Snippets 2.2–2.3):** use *rolled* prices for PnL but *raw* prices for position sizing/capital; use ratio-rolled $1 index (Snippet 2.3) when subtractive gaps turn prices negative.
* **CUSUM vs. Bollinger bands (§2.5.2.1, `02b_event_sampling`):** resetting $S_t^\pm \to 0$ prevents hover bursts; scale $h_t = k\hat\sigma_t$ so quiet days are not starved.
""",
        "slide4_title": "Exercises & primary study path (Ch. 2)",
        "slide4_body": r"""
**Selected AFML Chapter 2 Exercises:**
* **Ex 2.1 & 2.2:** Compare weekly count stability, serial correlation, variance-of-variances, and Jarque–Bera normality across tick, volume, dollar, and dollar-imbalance bars (`02a_bars`).
* **Ex 2.3:** Compute §2.4.2 PCA weights on a two-asset pair (e.g. DOGE/ETH), build the ETF-trick spread, and test ADF stationarity.
* **Ex 2.4 & 2.5:** Contrast 5% Bollinger breakouts vs. signed-return CUSUM and absolute-return CUSUM on event counts and heteroskedasticity (`02b_event_sampling`).

**Action loop:** run `01_data`, `02a_bars`, `02b_event_sampling` → implement `tick_rule`, `dollar_bars`, `cusum_filter`.
""",
    },
    {
        "slug": "ch03-labeling",
        "chapter": "03",
        "part": "Part 1 · Data Analysis",
        "sections": "§3.1–3.9 · Snippets 3.1–3.8",
        "notebooks": "`03_labelling` · `03x_bars_and_labels` ✅",
        "thesis": "Replace path-blind fixed-horizon labels with volatility-scaled triple barriers, and decouple bet direction from bet sizing via meta-labelling.",
        "tiles": [("8", "barrier configs [pt,sl,t1]"), ("F1", "precision/recall lever"), ("5", "chapter exercises")],
        "slide2_title": "Triple-barrier exits & meta-labelling",
        "slide2_body": r"""
* **Why fixed-horizon fails (§3.2):** constant $\tau$ drifts across volatility regimes (collapsing quiet bars to `0`) and ignores intra-horizon stop-outs or margin calls.
* **Triple barrier (§3.3–3.5, Snippets 3.1–3.5):** dynamic volatility $\sigma_{t_0}$ (EWM std), horizontal rails $+\pi\sigma_{t_0}$ (`pt`), $-\varsigma\sigma_{t_0}$ (`sl`), and vertical expiry $t_1^{\max}$:
  $$t_1 = \min\!\big(t_{\text{pt}},\; t_{\text{sl}},\; t_1^{\max}\big), \qquad r_i = \frac{p_{t_1}}{p_{t_0}} - 1.$$
  Without a primary side, barriers must be **symmetric** ($\pi = \varsigma$); only with an exogenous side can barriers be asymmetric (e.g., `[1, 2, 1]` or `[0, 1, 1]`).
* **Meta-labelling (§3.6–3.8, Snippets 3.6–3.7):** given high-recall primary side $s_i \in \{-1, +1\}$, secondary ML learns binary $y_i = \mathbf{1}[s_i r_i > 0]$ to filter false positives, lift **precision & $F_1$**, and size bets (enabling the **Quantamental Way**).
""",
        "slide3_title": "Pitfalls & 31-month empirical check (`03x`)",
        "slide3_body": r"""
* **Rare classes (§3.9, Snippet 3.8):** `dropLabels` removes classes below `minPct` while keeping $\ge 2$ classes; watch `sklearn` issue `#8566`.
* **Honest 31-month panel (`03x`, 10 bps taker fees):**

@@SVG_03X@@

**Verdicts:** `ch03-cusum-triple-barrier-wins` @@BADGE_03A@@ · `ch03-no-basis-for-deployment` @@BADGE_03B@@ (`cusum_tb − time_next = @@DIFF_03X@@` bps). Better bars/labels structure the task cleanly, but basic bar features do not manufacture alpha.
""",
        "slide4_title": "Exercises & primary study path (Ch. 3)",
        "slide4_body": r"""
**Selected AFML Chapter 3 Exercises:**
* **Ex 3.1–3.3:** Run CUSUM + daily-vol triple barriers (`ptSl=[1,1]`), apply `dropLabels` (Snippet 3.8), and test labelling vertical-barrier touches as `0` vs. `sign(ret)`.
* **Ex 3.4 & 3.5:** Pair a trend-following MA primary (`ptSl=[1,2]`) and a Bollinger mean-reversion primary (`ptSl=[0,2]`) with a random-forest meta-labeller and compare precision, recall, and $F_1$ before vs. after.

**Action loop:** run `03_labelling` and `03x_bars_and_labels` → implement `triple_barrier` and `edge`.
""",
    },
    {
        "slug": "ch04-sample-weights",
        "chapter": "04",
        "part": "Part 1 · Data Analysis",
        "sections": "§4.1–4.8 · Snippets 4.1–4.11",
        "notebooks": "`04_sample_weights` · `04x_overlapping_returns` ✅",
        "thesis": "Overlapping financial labels violate IID assumptions; weight by uniqueness and return attribution, decay by cumulative uniqueness, and sample with sequential bootstrap.",
        "tiles": [("11", "book code snippets"), ("0.6→0.7", "AFML MC uniqueness lift"), ("7", "chapter exercises")],
        "slide2_title": "Concurrency, uniqueness, sequential bootstrap & decay",
        "slide2_body": r"""
* **Concurrency & average uniqueness (§4.3–4.4, Snippets 4.1–4.2):** with indicator $\mathbf{1}_{t,i} \in \{0,1\}$,
  $$c_t = \sum_{i=1}^I \mathbf{1}_{t,i}, \qquad \bar u_i = \frac{1}{T_i}\sum_{t=t_{i,0}}^{t_{i,1}} \frac{1}{c_t} \in (0, 1].$$
* **Sequential bootstrap (§4.5, Snippets 4.3–4.5):** update draw probability $\delta_j^{(m)} \propto \bar u_j^{(m)}$ dynamically against already-drawn labels $\varphi^{(m-1)}$ to avoid oversampling overlaps (under $K \ll I$ blocks, standard bootstrap hits $(1 - e^{-I/K})K$).
* **Return attribution (§4.6, Snippet 4.10):** $\tilde w_i = |\sum_t r_{t-1,t}/c_t|$, normalised to $\sum w_i = I$.
* **Time decay (§4.7, Snippet 4.11):** linear $d[x] = \max\{0, a+bx\}$ over **cumulative uniqueness** $x \in (0, \sum \bar u_i]$; setting $c \in (-1, 0)$ zeroes the oldest $|c|$ share of unique info.
""",
        "slide3_title": "Pitfalls & 31-month overlap inflation (`04x`)",
        "slide3_body": r"""
* **Safe `t1` usage (§4.4):** using `t1` in training weights is *not* look-ahead leakage (never used as features or at test time). **Neutral-label trap (§4.6):** return attribution breaks on `0` labels; drop them. Watch `sklearn` issue `#4324` on class weights (§4.8).

@@SVG_04X@@

**Panel verdict (`04x`):** `ch04-overlap-inflates-momentum` @@BADGE_04@@ — at $L=48$, real mean $|t|$ collapses from `@@T_OVER_04@@` to `@@T_DIS_04@@` (`|t| > 1.96` drops `61% → 6%`).
""",
        "slide4_title": "Exercises & primary study path (Ch. 4)",
        "slide4_body": r"""
**Selected AFML Chapter 4 Exercises:**
* **Ex 4.1 & 4.2:** Plot bar concurrency $c_t$ against EWM return volatility and measure the AR(1) serial correlation of average uniqueness $\bar u_i$.
* **Ex 4.3–4.5:** Compare RF OOB vs. unshuffled CV on low-uniqueness data, implement exponential time decay over cumulative uniqueness, and test balanced class weights on imbalanced meta-labels.
* **Ex 4.6 & 4.7:** Compute exact draw-3 sequential bootstrap probabilities $\delta^{(3)}$ by hand on the §4.5.3 toy matrix.

**Action loop:** run `04_sample_weights` and `04x_overlapping_returns` → implement `num_concurrent`, `average_uniqueness`, `sequential_bootstrap`.
""",
    },
    {
        "slug": "ch05-fractional-differentiation",
        "chapter": "05",
        "part": "Part 1 · Data Analysis",
        "sections": "§5.1–5.7 · Snippets 5.1–5.4 · Table 5.1",
        "notebooks": "`05_fractional_differentiation` · `05x_rough_volatility` ✅",
        "thesis": "Integer differencing (d = 1) buys stationarity at the cost of complete memory loss; Fixed-Width Window Fracdiff (FFD) finds the minimum real d* < 1 passing ADF while preserving level memory.",
        "tiles": [("(1−B)<sup>d</sup>", "binomial operator"), ("&lt; 0.6", "all 87 futures (Table 5.1)"), ("6", "chapter exercises")],
        "slide2_title": "Binomial weights & Fixed-Width Window Fracdiff (FFD)",
        "slide2_body": r"""
* **Stationarity vs. memory dilemma (§5.2–5.3):** prices ($d=0$) have memory but drift; returns ($d=1$) are stationary but memoryless (possibly biasing academic finance toward EMH). Cointegration is scarce and fragile (§5.7).
* **Weight recursion (§5.4, Snippet 5.1):**
  $$(1 - B)^d = \sum_{k=0}^{\infty} w_k B^k, \qquad w_0 = 1, \qquad w_k = -w_{k-1}\frac{d - k + 1}{k}.$$
  For $d \in (0, 1)$, $-1 < w_k < 0\;\forall k \ge 1$ and $w_k \to 0^-$ algebraically; for $d \in (1, 2)$, $w_1 < -1$ and $w_k > 0\;\forall k \ge 2$.
* **FFD (§5.5.2, Snippet 5.3):** drop lags once $|w_k| < \tau$ (e.g., $10^{-5}$) so one constant causal kernel runs at every bar $t \ge K-1$ — eliminating the **negative drift** of expanding-window fracdiff (§5.5.1, Snippet 5.2).
""",
        "slide3_title": "Benchmarks, ADF caveats & rough volatility (`05x`)",
        "slide3_body": r"""
* **AFML Table 5.1 benchmark (§5.6):** across 87 global futures, $d=1$ over-differentiates *every contract*; E-mini S&P 500 passes 5% ADF (`-2.8623`) at **$d^* \approx 0.35$** with **0.995 correlation** to log-prices (vs. `0.03` for $d=1$).
* **Measurement-error caveat (`05x`, Cont & Das 2024):** additive noise in $\log RV_t$ makes smooth OU volatility ($H=0.5$) look rough ($d_{\text{mem}} = H - \tfrac{1}{2} \approx -0.4$):

@@SVG_05X@@

**Panel verdict (`05x`):** `ch05-roughness-is-an-artefact` @@BADGE_05@@ (`H_realised = @@HREAL_05@@`, `data − twin = @@GAP_05@@`).
""",
        "slide4_title": "Exercises & primary study path (Ch. 5)",
        "slide4_body": r"""
**Selected AFML Chapter 5 Exercises:**
* **Ex 5.1–5.3:** Test ADF on over-differentiated IID noise, build a shifted cumulative sinusoid, and compare sinusoidal $R^2$ preserved by FFD($d^*$) vs. $d = 1$.
* **Ex 5.4:** Test `fracDiff_FFD(fracDiff_FFD(series, d), -d)` and explain why truncation $\tau > 0$ breaks exact inversion.
* **Ex 5.5 & 5.6:** Test FFD($d^*$) for Engle–Granger cointegration and Jarque–Bera normality (memory retains skew/kurtosis), then feed FFD($d^*$) into the Ch. 2–4 pipeline.

**Action loop:** run `05_fractional_differentiation` and `05x_rough_volatility` → implement `ffd_weights`, `frac_diff_ffd`, `hurst`.
""",
    },
    {
        "slug": "ch06-ensemble-methods",
        "chapter": "06",
        "part": "Part 2 · Modelling",
        "sections": "§6.1–6.7 · Snippets 6.1–6.2",
        "notebooks": "`06_ensembles` ✅",
        "thesis": "Overlapping financial labels correlate trees and inflate random-forest OOB accuracy; cap bag draws to average uniqueness, enforce split diversity, and favour bagging over boosting.",
        "tiles": [("3", "error sources (§6.2)"), ("5", "RF remedies (§6.4)"), ("5", "chapter exercises")],
        "slide2_title": "Bias–variance, correlated bagging & Condorcet accuracy",
        "slide2_body": r"""
* **Error decomposition (§6.2):** $\mathbb{E}[(y - \hat f)^2] = \text{Bias}^2 + \text{Variance} + \sigma_\varepsilon^2$.
* **Variance floor under overlap (§6.3.1, Fig. 6.1):** for $N$ bagged learners with variance $\bar\sigma^2$ and average pairwise correlation $\bar\rho$:
  $$\mathbb{V}\!\left[\frac{1}{N}\sum_{i=1}^{N}\varphi_i\right] = \bar\sigma^2\!\left(\bar\rho + \frac{1 - \bar\rho}{N}\right) \xrightarrow{N\to\infty} \bar\rho\,\bar\sigma^2.$$
* **Condorcet Jury Theorem (§6.3.2, Snippet 6.1):** for $N$ independent $k$-class classifiers of accuracy $p$,
  $$\mathbb{P}\!\left[X > \frac{N}{k}\right] = 1 - \sum_{i=0}^{\lfloor N/k \rfloor}\binom{N}{i}p^i(1-p)^{N-i}.$$
  Ensemble accuracy beats $p$ whenever $p > 1/k$ and $N > p(1-p)(p-1/k)^{-2}$; bagging cures **variance**, never bias ($p < 1/k$).
""",
        "slide3_title": "OOB inflation, 5 RF fixes & bagging vs. boosting",
        "slide3_body": r"""
* **Two overlap failures (§6.3.3):** overlapping rows push $\bar\rho \to 1$ (killing variance reduction) and leak across in-bag / out-of-bag sets (**inflating OOB accuracy**). Also watch `sklearn` issue `#8933` on non-sequential OOB labels.
* **Five RF fixes (§6.4, Snippet 6.2):** (1) reduce `max_features`; (2) early stop via `min_weight_fraction_leaf = 0.05`; (3) `BaggingClassifier(DecisionTreeClassifier)` with `max_samples = u_bar`; (4) `BaggingClassifier(RF(n_estimators=1, bootstrap=False))` with `max_samples = u_bar`; (5) Ch. 4 sequential bootstrap + **PCA feature rotation** for shallower axis-aligned splits.
* **Bagging vs. boosting (§6.5–6.6):** boosting chases noisy financial outliers into overfitting; finance's low SNR favours parallel **bagging** — which also scales $O(n^3)$ learners like SVMs (§6.7).

> **Repo check (`06_ensembles`):** On 50-bar overlapping DOGE labels, default RF OOB accuracy overshoots purged CV dramatically; `max_samples = u_bar` + leaf regularisation collapses the gap.
""",
        "slide4_title": "Exercises & primary study path (Ch. 6)",
        "slide4_body": r"""
**Selected AFML Chapter 6 Exercises:**
* **Ex 6.1 & 6.2:** Why does bagging sample *with* replacement, and on low-uniqueness labels does bagging overfit or merely lose effectiveness?
* **Ex 6.3 & 6.4:** Configure `BaggingClassifier` to replicate a Random Forest (Snippet 6.2) and analyse how tree count interacts with feature count and sample size.
* **Ex 6.5:** Compare default RF OOB accuracy directly against shuffled stratified $k$-fold CV (`07_purged_cv`).

**Action loop:** run `notebooks/06_ensembles.ipynb` → measure tree correlation $\bar\rho$ and compare boosting (`HistGradientBoostingClassifier`).
""",
    },
    {
        "slug": "ch07-cross-validation",
        "chapter": "07",
        "part": "Part 2 · Modelling",
        "sections": "§7.1–7.5 · Snippets 7.1–7.4",
        "notebooks": "`07_purged_cv` ✅",
        "thesis": "Shuffled k-fold CV leaks overlapping labels across train and test; purge overlapping spans, apply an asymmetric post-test embargo, and fix sklearn's sample-weight scoring bug.",
        "tiles": [("2", "CV failure modes (§7.3)"), ("2", "sklearn bugs (§7.5)"), ("5", "chapter exercises")],
        "slide2_title": "Purging, asymmetric embargo & `PurgedKFold`",
        "slide2_body": r"""
* **Two ways financial CV fails (§7.3):** (1) *train/test leakage* when features and labels are **jointly** overlapping ($X_i \approx X_j$ AND $Y_i \approx Y_j$ — overlapping features alone do not leak if $Y$ is independent); (2) *repeated test reuse* causing selection bias (Ch. 11–14).
* **Purge condition (§7.4.1, Snippet 7.1):** for test fold spanning $[t_{\text{lo}}, t_{\text{hi}}]$, drop every training row $j$ with overlapping span:
  $$[t_{j,0}, t_{j,1}] \cap [t_{\text{lo}}, t_{\text{hi}}] \neq \emptyset \;\Longleftrightarrow\; (t_{j,0} \le t_{\text{hi}}) \land (t_{j,1} \ge t_{\text{lo}}).$$
* **Post-test embargo (§7.4.2, Snippet 7.2):** drop training rows in $[t_{\text{hi}}, t_{\text{hi}} + h]$ (typically $h \approx 0.01 T$). **Asymmetric:** never needed *before* the test fold because pre-test rows ending before $t_{\text{lo}}$ use zero test data.
""",
        "slide3_title": "The $k \to T$ diagnostic & two sklearn bugs (§7.5)",
        "slide3_body": r"""
* **$k \to T$ leakage diagnostic (§7.4.1–7.4.2):** if leakage remains, CV accuracy keeps climbing as $k \to T$ (more leaky fold edges); under valid purging + embargo, score rises with $k$ then **plateaus** past $k^*$.
* **Two scikit-learn bugs (AFML §7.5, Snippet 7.4 `cvScore`):**
  1. `scikit-learn/issues/9144`: `cross_val_score` forwards `sample_weight` to `.fit()` but silently **drops** it when calling the test-fold metric (`log_loss`, `accuracy_score`).
  2. `scikit-learn/issues/6231`: `log_loss` breaks whenever a test fold omits a class unless `labels=clf.classes_` is passed explicitly.
* **Dual defence (§7.3):** pair `PurgedKFold` with regularisation (`max_samples = u_bar`) so models cannot exploit residual boundary correlations.

> **Repo check (`07_purged_cv`):** On identical 50-bar DOGE labels, shuffled 5-fold CV invents a huge accuracy illusion; chronological splits remove most of it and purging + 2% embargo closes the boundaries.
""",
        "slide4_title": "Exercises & primary study path (Ch. 7)",
        "slide4_body": r"""
**Selected AFML Chapter 7 Exercises:**
* **Ex 7.1–7.3:** Explain why shuffling works on i.i.d. data yet breaks financial CV, and compare 10-fold shuffled, unshuffled, and purged + 1% embargo CV on the same Ch. 3 dataset.
* **Ex 7.4 & 7.5:** Identify the second CV failure mode (selection bias) and explain why running 1,000 configurations breaks even a 3-way train/validation/test split (`11x`, `14x`).

**Action loop:** run `notebooks/07_purged_cv.ipynb` → implement `PurgedKFold.split` → run the $k \to T$ sweep.
""",
    },
    {
        "slug": "ch08-feature-importance",
        "chapter": "08",
        "part": "Part 2 · Modelling",
        "sections": "§8.1–8.6 · Snippets 8.1–8.10",
        "notebooks": "`08_feature_importance` 🟡",
        "thesis": "Marcos's First Law: backtesting is not a research tool — out-of-sample feature importance (MDA, SFI, PCA-orthogonal checks, and stacking) is.",
        "tiles": [("Law 1", "Snippet 8.1"), ("3", "FI families (MDI/MDA/SFI)"), ("5", "chapter exercises")],
        "slide2_title": "MDI, MDA, SFI, PCA orthogonality & stacking",
        "slide2_body": r"""
| Method | Scope | Formula / mechanism | Blind spot |
|---|---|---|---|
| **MDI (§8.3.1, 8.2)** | In-sample, trees only | Mean impurity drop ($\sum_j \text{MDI}_j = 1$, noise $\approx 1/N$) | High-cardinality bias; splits credit across copies; flags pure noise |
| **MDA (§8.3.2, 8.3)** | OOS purged CV | $\text{MDA}_j = \frac{s_0 - s_j}{s_{\max} - s_j}$ after permuting col $j$ | Correlated copies can drive *both* features near zero |
| **SFI (§8.4.1, 8.4)** | OOS purged CV | Fit classifier on each single feature alone | Immune to substitution, but misses **joint / hierarchical interactions** |
| **PCA + Weighted $\tau$ (§8.4.2, 8.5–6)** | Orthogonalised $P=ZW$ | `scipy.stats.weightedtau` between FI on $P$ and $\text{pcRank}^{-1}$ | Removes *linear* substitution; high $\tau$ (~0.81) corroborates non-overfit |

* **Parallelised vs. Stacked FI (§8.5):** vertically stacking standardised cross-instrument datasets $(\tilde X_i, y_i)$ pools statistical power and avoids cross-asset rank dampening.
""",
        "slide3_title": "Substitution effects, masking & Marcos's First Law",
        "slide3_body": r"""
> **Marcos's First Law (Snippet 8.1):** *"Backtesting is not a research tool. Feature importance is."* Running ~20 backtest trials already guarantees a 5% false positive.

* **Substitution effects (ML multicollinearity):** redundant copies dilute MDI and can make MDA assign near-zero importance to *both* true drivers.
* **MDI masking trap (§8.3.1):** always set `max_features = int(1)` so every predictor gets split opportunities, and replace exact `0`s with `np.nan` before averaging across trees (`0` means *not sampled*, not *unimportant*).
* **Post-AFML upgrade (`quantresearch.org`):** **Clustered Feature Importance** (MDA over correlated clusters) and **Causal Factor Investing** (guarding against collider/confounder bias).
""",
        "slide4_title": "Exercises & primary study path (Ch. 8)",
        "slide4_body": r"""
**Selected AFML Chapter 8 Exercises:**
* **Ex 8.1–8.3:** Compare MDI, MDA, and SFI agreement on PCA-orthogonalised features $\dot X$, test substitution on the union $[X, \dot X]$, and drop top-ranked features to measure rank stability.
* **Ex 8.4 & 8.5:** Contrast parallelised vs. stacked FI across 10 subsets, and rerun MDI without `max_features = int(1)` to observe masking directly.

**Next build:** `notebooks/08_feature_importance.py` (`afml.importance`: MDI, MDA, SFI, PCA weighted-$\tau$ check).
""",
    },
    {
        "slug": "ch09-hyperparameter-tuning",
        "chapter": "09",
        "part": "Part 2 · Modelling",
        "sections": "§9.1–9.4 · Snippets 9.1–9.4",
        "notebooks": "`09_hyperparameters` 🟡",
        "thesis": "Tune hyperparameters strictly inside PurgedKFold using randomised log-uniform search, scoring with sample-weighted negative log-loss (or F1 for imbalanced meta-labels) — never raw accuracy.",
        "tiles": [("LogU", "scale-invariant prior"), ("−L[Y,P]", "calibrated scoring"), ("6", "chapter exercises")],
        "slide2_title": "Purged randomised search, log-uniform priors & log-loss",
        "slide2_body": r"""
* **Purged tuning (`clfHyperFit`, Snippets 9.1, 9.3):** wrap `GridSearchCV` or `RandomizedSearchCV` around `PurgedKFold` (Ch. 7) with `sample_weight` and optional post-tuning bagging.
* **Log-Uniform distribution (§9.3.1, Snippet 9.4):** $x \sim \operatorname{LogUniform}(a, b) \iff \log x \sim U[\log a, \log b]$:
  $$F[x] = \frac{\log x - \log a}{\log b - \log a}, \qquad f[x] = \frac{1}{x \ln(b/a)} \quad (a \le x \le b).$$
* **Cross-entropy / negative log-loss (§9.4):**
  $$L[Y, P] = -\frac{1}{N}\sum_{n=0}^{N-1}\sum_{k=0}^{K-1} y_{n,k}\log p_{n,k}, \qquad \texttt{neg\_log\_loss} = -L[Y, P].$$
  Sample-weighted log-loss aligns directly with PnL ingredients: label = side, probability = bet size, sample weight = return magnitude.
""",
        "slide3_title": "Uniform-grid traps, scoring pitfalls & sklearn workarounds",
        "slide3_body": r"""
* **Why uniform sampling fails on scale parameters (§9.3.1):** drawing `C` or `gamma` from $U[0, 100]$ puts **99% of draws above 1**, starving $[0.01, 1]$ despite equal sensitivity across orders of magnitude.
* **Why accuracy misleads (§9.4):** accuracy ignores confidence — treating a disastrous 99%-confident miss identically to a 51% coin-flip miss.
* **Meta-labelling exception (§9.4):** under severe class imbalance, predicting all `0`s inflates both `accuracy` and `neg_log_loss` with zero recall → use `scoring='f1'` (noting $F_1$ depends on which label is positive).
* **Sklearn traps (§9.2–9.4):** `Pipeline.fit()` rejects bare `sample_weight` (fix: `MyPipeline`, Snippet 9.2); `cross_val_score` drops weights in `neg_log_loss` (issue `#9144` → use Ch. 7 `cvScore`). Count **every** tuning trial toward DSR!
""",
        "slide4_title": "Exercises & primary study path (Ch. 9)",
        "slide4_body": r"""
**Selected AFML Chapter 9 Exercises:**
* **Ex 9.1 & 9.2:** Tune RBF SVC `(C, gamma)` on 10,000 synthetic rows via 10-fold $5\times 5$ grid search vs. 25-draw `logUniform(1e-2, 1e2)` randomised search under `neg_log_loss`.
* **Ex 9.3 & 9.4:** Compare in-sample Sharpe ratios from tuning with `neg_log_loss` versus `accuracy`.
* **Ex 9.5 & 9.6:** Why maximise $-L[Y, P]$ instead of $+L[Y, P]$, and when does accuracy fit a constant-bet-size strategy?

**Next build:** `notebooks/09_hyperparameters.py` (`log_uniform`, purged `RandomizedSearchCV`, calibration check).
""",
    },
    {
        "slug": "ch10-bet-sizing",
        "chapter": "10",
        "part": "Part 3 · Backtesting",
        "sections": "§10.1–10.6 · Snippets 10.1–10.4",
        "notebooks": "`10_bet_sizing` 🟡",
        "thesis": "Getting direction right is worthless if poor sizing forces deleveraging on path drawdowns; convert calibrated probabilities into averaged, discretised, and dynamic limit-priced sizes.",
        "tiles": [("2Z[z]−1", "probability → size"), ("4", "book code snippets"), ("7", "chapter exercises")],
        "slide2_title": "From calibrated probabilities to dynamic limit sizes",
        "slide2_body": r"""
* **Concurrency sizing (§10.2):** from net active bets $c_t = c_{t,l} - c_{t,s}$, size via 2-Gaussian EF3M CDF or budgeting $m_t = c_{t,l}/\bar c_l - c_{t,s}/\bar c_s$.
* **Probability $\to z \to$ size (§10.3, Snippet 10.1):** for $\|X\| \ge 2$ classes with $\tilde p = \max_i p_i$ on predicted label $x$:
  $$z = \frac{\tilde p - 1/\|X\|}{\sqrt{\tilde p(1 - \tilde p)}}, \qquad m = x\big(2Z[z] - 1\big) \in [-1, 1].$$
* **Averaging & discretisation (§10.4–10.5, Snippets 10.2–10.3):** average $m$ across all concurrently active spans $[t_{i,0}, t_{i,1}]$, then step-round $\bar m = \operatorname{round}[m/d]\,d$ to cut churn.
* **Dynamic sigmoid sizing & breakeven limit price (§10.6, Snippet 10.4):** for divergence $x = f_i - p_t$:
  $$m[\omega, x] = \frac{x}{\sqrt{\omega + x^2}}, \qquad \tilde q_t = \operatorname{Int}\!\big[m[\omega, f_i - p_t]\,Q\big], \qquad L[f_i, \omega, m] = f_i - m\sqrt{\frac{\omega}{1 - m^2}}.$$
""",
        "slide3_title": "Poker vs. chess, cash reserves & turnover control",
        "slide3_body": r"""
* **Poker vs. chess analogy (§10.1):** on price path $[1, 0.5, 1.25]$, sizing $[0.5, 1, 0]$ earns $+0.5$, whereas starting full and deleveraging on the dip $[1, 0.5, 0]$ *loses* $-0.125$ despite the identical correct forecast!
* **Cash-reserve discipline (§10.2):** never deploy 100% size on the first signal; keep dry powder to scale into stronger divergence.
* **Turnover suppression (§10.4–10.5):** overwriting active bets creates whipsaw fees; averaging concurrent bets and discretising step size $d$ keeps execution costs contained.
* **Power alternative (§10.6):** $m[\omega, x] = \operatorname{sgn}[x]|x|^\omega$ reaches exact $\pm 1$ and turns flat near $x = 0$ for $\omega > 1$.
""",
        "slide4_title": "Exercises & primary study path (Ch. 10)",
        "slide4_body": r"""
**Selected AFML Chapter 10 Exercises:**
* **Ex 10.1 & 10.5:** Plot $m(\tilde p)$ for $\|X\| = 2,\dots,10$ classes and measure turnover reduction across discretisation steps $d \in \{0.01, 0.05, 0.10\}$.
* **Ex 10.2–10.4:** Simulate 10,000 probabilities $U[0.5, 1]$ with random holding spans $U[1, 25]$; compare active-bet averaging, budgeting, and 2-Gaussian EF3M sizing.
* **Ex 10.6 & 10.7:** Re-derive §10.6 dynamic limit-price formulas for the power sizing function $m[\omega, x] = \operatorname{sgn}[x]|x|^\omega$.

**Next build:** `notebooks/10_bet_sizing.py` (`bet_size`, `avg_active_signals`, `discrete_signal`, dynamic limit prices).
""",
    },
    {
        "slug": "ch11-dangers-of-backtesting",
        "chapter": "11",
        "part": "Part 3 · Backtesting",
        "sections": "§11.1–11.6 · Snippet 11.1 · Figs. 11.1–11.2",
        "notebooks": "`11x_leaky_oracle` ✅ · `11_backtest_dangers` 🟡",
        "thesis": "Even a bug-free backtest is usually wrong because of selection bias under multiple testing; measure PBO via CSCV — and audit code separately for look-ahead bugs.",
        "tiles": [("7", "Sins of Quant Investing"), ("Law 2", "Snippet 11.1"), ("31/31", "leaky oracle passes (11x)")],
        "slide2_title": "Seven Sins, Marcos's Second Law & CSCV / PBO (§11.6)",
        "slide2_body": r"""
* **Seven Sins (§11.2, Luo et al. 2014):** (1) survivorship bias, (2) **look-ahead bias**, (3) ex-post storytelling, (4) **data mining / snooping**, (5) transaction costs, (6) outliers, (7) shorting/borrow limits.
* **Marcos's Second Law (§11.5, Snippet 11.1):** never research under the influence of a backtest; complete Ch. 1–10 first, model whole universes, bag, log every trial, and discard failed backtests cleanly.
* **CSCV / Probability of Backtest Overfitting (§11.6):** split $M \in \mathbb{R}^{T \times N}$ into an even number $S$ of contiguous blocks; across all $|C_S| = \binom{S}{S/2}$ half-sample splits, find IS winner $n^*$, its OOS relative rank $\bar\omega_c \in (0, 1)$, and logit $\lambda_c = \ln\frac{\bar\omega_c}{1-\bar\omega_c}$:
  $$\text{PBO} = \phi = \int_{-\infty}^{0} f(\lambda)\,d\lambda = \mathbb{P}(\bar\omega_c \le 0.5).$$
""",
        "slide3_title": "Blind spot exposed on 31 symbol-months (`11x`)",
        "slide3_body": r"""
Return-matrix tests (DSR, PBO) catch **Sin #4 (data snooping)**, never **Sin #2 (look-ahead bugs)**:

@@SVG_11X@@

**Panel verdict (`11x`):** `ch11-leaky-oracle-passes` @@BADGE_11@@ — one missing `.shift(1)` (`delay=0`) passes `DSR > 0.95` and `PBO < 0.05` in **31/31 (100%)** months (`min DSR 0.9999`, `max PBO 0.000`), while honest searches pass `0/31`. Shifting 1 bar flips Sharpe `@@LEAKY_SR@@ → @@FIXED_SR@@`.
""",
        "slide4_title": "Exercises & primary study path (Ch. 11)",
        "slide4_body": r"""
**Selected AFML Chapter 11 Exercises:**
* **Ex 11.1 & 11.2:** Diagnose the exact sin in (a) aligning seasonally adjusted employment data to its reference calendar month, and (b) filling trades at the same bar close used to compute the signal (`delay=0` in `11x`!).
* **Ex 11.3–11.5:** Diagnose spurious correlation (98.5% arcade revenue vs. CS PhDs), September seasonality mining, and Bloomberg P/E quartile survivorship/release-lag traps.

**Action loop:** run `notebooks/11x_leaky_oracle.ipynb` → implement `psr` and an automated `assert_causal` future-perturbation test.
""",
    },
    {
        "slug": "ch12-backtesting-through-cv",
        "chapter": "12",
        "part": "Part 3 · Backtesting",
        "sections": "§12.1–12.5 · Figs. 12.1–12.2",
        "notebooks": "`11x_leaky_oracle` ✅ · `12_cpcv` 🟡",
        "thesis": "Walk-forward tests only one easily overfit historical sequence and wastes early sample; Combinatorial Purged CV (CPCV) generates an entire distribution of Sharpe ratios across φ[N,k] complete paths.",
        "tiles": [("φ[N,k]", "complete backtest paths"), ("N−1", "paths at k = 2"), ("5", "chapter exercises")],
        "slide2_title": "Walk-forward flaws & CPCV combinatorics",
        "slide2_body": r"""
* **Walk-forward information deficiency (§12.2.1):** with warm-up $t_0$, the first half of all decisions uses only $(T + 3t_0)/(4T)$ of the data on average — and reversing time often flips an overfit WF winner into a loser! *(Note: WF needs purging, not embargoing; CV/CPCV need both.)*
* **CPCV (§12.4, Figs. 12.1–12.2):** split $T$ into $N$ sequential groups, test all $\binom{N}{k}$ combinations of $k$ test groups (with `PurgedKFold` + embargo), and stitch forecasts into complete backtest paths:
  $$\varphi[N, k] = \frac{k}{N}\binom{N}{k} = \binom{N - 1}{k - 1}, \qquad \theta_{\text{train}} = 1 - \frac{k}{N}.$$
* **Variance reduction against selection bias (§12.5):** averaging Sharpe across $\varphi$ paths with inter-path correlation $\bar\rho$ shrinks estimator variance to $\sigma^2[\bar y] = \sigma^2\big(\bar\rho + \frac{1-\bar\rho}{\varphi}\big) < \sigma^2$, curbing $\mathbb{E}[\max_i y_i]$.
""",
        "slide3_title": "Walk-Forward vs. Purged CV vs. CPCV",
        "slide3_body": r"""
| Paradigm (AFML Ch. 12) | Backtest paths | Warm-up loss | Overfitting resistance |
|---|---|---|---|
| **Walk-Forward (§12.2)** | 1 historical sequence | High ($(T+3t_0)/4T$) | Weak — single path easily mined; sensitive to sequence order |
| **Purged CV (§12.3)** | 1 composite path | None (equal train sizes) | Moderate — tests crises (e.g. 2008) but yields only 1 SR estimate |
| **CPCV (§12.4)** | $\varphi[N,k] = \binom{N-1}{k-1}$ paths | None ($\theta = 1 - k/N$) | **Strong** — full empirical SR distribution; referee picks unseen $(N,k)$ |

* **Practical rule of thumb (§12.4.3):** set $k = 2 \implies \varphi = N - 1$ (so $N = \varphi + 1$, requiring $\binom{\varphi+1}{2}$ fits); e.g. $N = 6, k = 2 \implies 15$ splits, $5$ complete paths.
* **Referee audit (§12.5):** a journal referee choosing an unanticipated $(N, k)$ exposes hidden trial mining immediately.
""",
        "slide4_title": "Exercises & primary study path (Ch. 12)",
        "slide4_body": r"""
**Selected AFML Chapter 12 Exercises:**
* **Ex 12.1:** Is there any mathematical reason to dismiss a time-reversed WF backtest (SR = −1.5) of a momentum rule that posted SR = +1.5 forward?
* **Ex 12.2 & 12.3:** Why does reporting only a short-warm-up WF (SR = 1.5) while hiding a longer-warm-up WF or CV result (SR = 0.7) constitute selection bias?
* **Ex 12.4 & 12.5:** Find $(N, k)$ pairs yielding $\varphi = 1{,}000$ CPCV paths from $T = 100{,}000$ forecasts, and evaluate the scientific ethics of journal shopping after failing a referee's CPCV check.

**Next build:** `notebooks/12_cpcv.py` (`CombinatorialPurgedKFold` + path stitcher on DOGE/USDT).
""",
    },
    {
        "slug": "ch13-synthetic-backtests",
        "chapter": "13",
        "part": "Part 3 · Backtesting",
        "sections": "§13.1–13.7 · Snippets 13.1–13.2 · Table 13.1",
        "notebooks": "`13_synthetic_backtests` 🟡",
        "thesis": "Avoid historical overfitting altogether when tuning profit-taking and stop-loss corridors: calibrate a discrete Ornstein–Uhlenbeck process and find the Optimal Trading Rule (OTR) across 100,000 synthetic paths.",
        "tiles": [("10<sup>5</sup>", "synthetic OU paths"), ("20×20", "(SL, PT) rule mesh"), ("6", "chapter exercises")],
        "slide2_title": "Discrete O–U calibration & Optimal Trading Rules (OTR)",
        "slide2_body": r"""
* **Discrete O–U process (§13.4):** with long-run equilibrium $E_0[P_{i,T_i}]$ and half-life $\tau = -\ln 2 / \ln\varphi$:
  $$P_{i,t} = (1 - \varphi)\,E_0[P_{i,T_i}] + \varphi P_{i,t-1} + \sigma\varepsilon_{i,t}, \qquad \varepsilon_{i,t} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, 1).$$
* **OLS calibration (§13.5.1):** pool $X = P_{i,t-1} - E_0$ and $Y = P_{i,t} - E_0$ to estimate $\hat\varphi = \frac{\operatorname{cov}[Y,X]}{\operatorname{cov}[X,X]}$ and $\hat\sigma = \sqrt{\operatorname{cov}[Y-\hat\varphi X, Y-\hat\varphi X]}$.
* **5-step OTR algorithm (Snippets 13.1–13.2):** (1) calibrate $(\hat\sigma, \hat\varphi)$; (2) form $20\times 20$ mesh $\Omega$ of stop-loss $\underline\pi < 0$ and profit-take $\bar\pi > 0$; (3) simulate $10^5$ paths (`maxHP = 100`); (4) compute non-annualised $SR_R$; (5) pick joint $(\underline\pi^*, \bar\pi^*)$ or constrained optimum given risk limit.
""",
        "slide3_title": "Three equilibrium regimes & the random-walk detector",
        "slide3_body": r"""
* **Scope (§13.2):** optimises the *exit corridor* for an already-opened position (execution problem), not joint entry+exit.
* **Three equilibrium heatmaps (§13.6, Table 13.1):**
  * **Zero equilibrium ($E_0 = 0$, market-maker):** short half-life ($\tau = 5$) favours tight PT + wide SL (`SR ≈ 3.2`, "asymmetric payoff dilemma"); tight SL + wide PT is worst.
  * **Positive equilibrium ($E_0 > 0$, position-taker):** strong rectangular OTR region (`SR ≈ 12` at $\tau=5$) collapses toward `0.32` as $\tau \to 100$.
  * **Negative equilibrium ($E_0 < 0$, stop-out unwind):** exact rotated photographic negative (`SR ≈ -12`).
* **Random-walk overfit detector:** as $\tau \to \infty$ ($\varphi \to 1$), the synthetic Sharpe heatmap goes **flat**, proving no OTR exists — whereas historical grid search blindly picks a noise spike!
""",
        "slide4_title": "Exercises & primary study path (Ch. 13)",
        "slide4_body": r"""
**Selected AFML Chapter 13 Exercises:**
* **Ex 13.1:** Evaluate a client's short-covering rule (entry 100, PT = 90, SL = 105) under O–U vs. alternative dynamics.
* **Ex 13.2–13.4:** Calibrate O–U parameters and OTR heatmaps on dollar bars across assets (e.g., DOGE, BTC, ETH) and test regime stability across pre- vs. post-pump windows.
* **Ex 13.6:** Parallelise the $20 \times 20 \times 10^5$ simulation mesh (`Snippets 13.1–13.2`) using Ch. 20 multiprocessing.

**Next build:** `notebooks/13_synthetic_backtests.py` (using official `quantresearch.org/OTR.py.txt`).
""",
    },
    {
        "slug": "ch14-backtest-statistics",
        "chapter": "14",
        "part": "Part 3 · Backtesting",
        "sections": "§14.1–14.9 · Snippets 14.1–14.5 · Table 14.1",
        "notebooks": "`14x_sharpe_inference` ✅ · `14_backtest_statistics` 🟡",
        "thesis": "Report every backtest across seven statistical families — bets, TWRR, HHI concentration, DD/TuW, PSR/DSR (with Marcos's Third Law), and 2026 AR(1)+non-Normal/oFDR Sharpe inference.",
        "tiles": [("7", "stat categories (§14.2)"), ("Law 3", "Snippet 14.5"), ("18.3%→5.2%", "AR(1) PSR fix (14x)")],
        "slide2_title": "HHI concentration, PSR/DSR & 2026 AR(1) inference",
        "slide2_body": r"""
* **Bets & HHI concentration (§14.3, §14.5, Snippets 14.1–14.4):** count *bets* (ending on flatten/sign flip), not trades; compute $h^+, h^-, h^{[t]} \in [0, 1]$ (`getHHI`) and 95th-percentile **Drawdown & Time under Water**.
* **2026 AR(1)+non-Normal variance factor (`afml.stats`, JPM 2026; $\rho=0 \implies$ AFML §14.7.2 PSR):**
  $$v(\rho) = \frac{1+\rho}{1-\rho} - \frac{1+\rho+\rho^2}{1-\rho^2}\,\gamma_3\,\widehat{SR} + \frac{1+\rho^2}{1-\rho^2}\,\frac{\gamma_4 - 1}{4}\,\widehat{SR}^2, \qquad \text{MinTRL} = 1 + v(\rho)\!\left(\frac{Z_{1-\alpha}}{\widehat{SR}-SR^*}\right)^2.$$
* **DSR (§14.7.3, Marcos's Third Law Snippet 14.5) & search-adjusted FDR (`lopezdeprado/FDR-in-Finance`):** deflate against $SR^*_{\text{luck}}(N_{\text{eff}})$ and report posterior $\operatorname{FDR}_{\text{search}}(K) = \frac{\alpha_K \pi_0^K}{\alpha_K \pi_0^K + (1 - \beta_K)(1 - \pi_0^K)}$ ($\alpha_K = 1 - (1-\alpha)^K$; $K = 1 \implies$ Bayesian oFDR).
""",
        "slide3_title": "Pitfalls & 31-month empirical check (`14x`)",
        "slide3_body": r"""
* **Scale/kurtosis & $F_1$ traps (§14.7–14.8, Table 14.1):** evaluate PSR at **non-annualised** frequency with **raw** $\gamma_4$; flip binary labels so negatives are the majority before using $F_1$ (else all-1s inflates $F_1$).

@@SVG_14X@@

**Panel verdict (`14x`):** `ch14-sharpe-inference-pitfalls` @@BADGE_14@@ — AR(1) PSR fixes $\rho=0.5$ false alarms (`18.3% → 5.2%`); on liquid crypto ($\hat\rho \approx 0.015$), **$N_{\text{eff}} = @@NEFF_14@@$ of 48** and **oFDR `@@OFDR_14@@`** (`>50%` in `@@OFDR_HI_14@@`/31 months) dominate.
""",
        "slide4_title": "Exercises & primary study path (Ch. 14)",
        "slide4_body": r"""
**Selected AFML Chapter 14 Exercises:**
* **Ex 14.2 & 14.3:** Compute the full 12-metric tear-sheet ($h^+, h^-, h^{[t]}$, 95th-pct DD/TuW, annualised return/SR, IR, PSR, DSR) on dollar bars and on an even/odd-year long-short rule.
* **Ex 14.4–14.6:** Compute non-annualised SR, Gaussian vs. skewed/fat-tailed PSR ($\gamma_3=-2.448, \gamma_4=10.164$), and DSR ($N=100, V=0.5$) for a 5-year daily SR = 2.5 strategy.

**Action loop:** run `notebooks/14x_sharpe_inference.ipynb` → implement `min_trl` and audit `HHI` + `oFDR`.
""",
    },
    {
        "slug": "ch15-strategy-risk",
        "chapter": "15",
        "part": "Part 3 · Backtesting",
        "sections": "§15.1–15.4 · Snippets 15.1–15.5",
        "notebooks": "`15_strategy_risk` 🟡",
        "thesis": "Portfolio volatility does not measure the risk that a strategy fails its Sharpe target; map precision p, bet frequency n, and asymmetric payouts (π+, π−) directly into the probability of strategy failure.",
        "tiles": [("5", "book code snippets"), ("p, n, π±", "strategy risk levers"), ("6", "chapter exercises")],
        "slide2_title": "Symmetric & asymmetric Sharpe equations and failure risk",
        "slide2_body": r"""
* **Symmetric payouts (§15.2, Snippet 15.1):** $n$ IID bets/yr paying $\pm\pi$ with precision $p$ ($\pi$ cancels!):
  $$\theta[p, n] = \frac{2p - 1}{2\sqrt{p(1 - p)}}\sqrt{n}, \qquad p = \frac{1}{2}\!\left(1 + \sqrt{1 - \frac{n}{n + \theta^2}}\right).$$
* **Asymmetric payouts (§15.3, Snippets 15.2–15.4):** outcomes $\pi_+ > \pi_-$ yield
  $$\theta[p, n, \pi_-, \pi_+] = \frac{(\pi_+ - \pi_-)p + \pi_-}{(\pi_+ - \pi_-)\sqrt{p(1-p)}}\sqrt{n},$$
  invertible analytically via quadratic formula for **implied precision** `binHR` and **implied frequency** `binFreq`.
* **Probability of strategy failure (§15.4, Snippet 15.5):** estimate $(\pi_-, \pi_+, n)$ (or 2-Gaussian EF3M mixture), bootstrap/approximate precision density $f[p]$ over $k$-year horizon, solve breakeven $p_{\theta^*}$, and compute $\mathbb{P}[p < p_{\theta^*}] = \int_0^{p_{\theta^*}} f[p]\,dp$.
""",
        "slide3_title": "Asymmetric cliff-edges & CIO vs. CRO risk",
        "slide3_body": r"""
* **Strategy risk $\ne$ portfolio risk (§15.1):** a low-volatility fund can still have a near-certain probability of missing its Sharpe hurdle.
* **Precision, not accuracy (§15.2):** passing on trades pays zero, so too-aggressive filtering shrinks $n$ and depresses $\theta$; conversely, HFT succeeds at $p \approx 0.5^+$ because $n$ is huge.
* **Asymmetric cliff-edge fragility (§15.3):** with $n = 260, \pi_- = -1\%, \pi_+ = +0.5\%$, precision $p = 0.72$ achieves $\theta = 2.0$, $p = 0.70$ drops to $\theta = 1.17$, and **$p = 0.67$ hits $\theta = 0$** — a 3 percentage-point regime slip wipes out all profits!
* **Complement to PSR (Ch. 14):** explicitly separates PM-controlled design knobs $\{\pi_-, \pi_+, n\}$ from market-determined precision $p$.
""",
        "slide4_title": "Exercises & primary study path (Ch. 15)",
        "slide4_body": r"""
**Selected AFML Chapter 15 Exercises:**
* **Ex 15.1 & 15.2:** Diagnose a weekly $p = 0.60, \pm 2\%$ strategy targeting $\theta^* = 2$: compute ceteris-paribus thresholds and 1% sensitivities across $p, n, \pi_+, \pi_-$.
* **Ex 15.3–15.5:** Compare `PSR[1]` against `probFailure` (Snippet 15.5) on a 2-Gaussian mixture return process over 2 years of monthly bets.
* **Ex 15.6:** Infer implied precision ranges directly from Chapter 13 OTR heatmaps.

**Next build:** `notebooks/15_strategy_risk.py` (`implied_precision`, `implied_frequency`, `prob_failure`).
""",
    },
    {
        "slug": "ch16-asset-allocation",
        "chapter": "16",
        "part": "Part 3 · Backtesting",
        "sections": "§16.1–16.8 · App. 16.A · Snippets 16.1–16.5",
        "notebooks": "`16_hrp` 🟡",
        "thesis": "Inverting noisy, correlated covariance matrices triggers Markowitz's curse; Hierarchical Risk Parity (HRP) allocates via tree clustering, quasi-diagonalisation, and recursive bisection — with zero matrix inversion.",
        "tiles": [("3", "HRP stages (16.1–16.3)"), ("+31.3%", "HRP OOS Sharpe vs CLA"), ("5", "chapter exercises")],
        "slide2_title": "Markowitz's curse & the 3-stage HRP algorithm",
        "slide2_body": r"""
* **Markowitz's curse (§16.3):** adding correlated assets spikes covariance condition number $\kappa = |\lambda_{\max}/\lambda_{\min}|$ and explodes inversion errors; estimating non-singular $V$ requires $\ge \frac{1}{2}N(N+1)$ IID obs. A tree replaces $\frac{1}{2}N(N-1)$ edges with $N - 1$.
* **Stage 1 — Tree Clustering (§16.4.1, Snippet 16.1):** metric $d_{i,j} = \sqrt{\tfrac{1}{2}(1 - \rho_{i,j})}$, matrix distance $\tilde d_{i,j} = \sqrt{\sum_n (d_{n,i} - d_{n,j})^2}$, single-linkage clustering.
* **Stage 2 — Quasi-Diagonalisation (§16.4.2, Snippet 16.2):** reorder rows/cols of $V$ along dendrogram leaves so large covariances hug the diagonal (no basis change).
* **Stage 3 — Recursive Bisection (§16.4.3, Snippet 16.3):** split ordered subset $L_i = L_i^{(1)} \cup L_i^{(2)}$, compute bottom-up IVP cluster variances $\tilde V_i^{(j)}$, and rescale weights by $\alpha_i = 1 - \frac{\tilde V_i^{(1)}}{\tilde V_i^{(1)} + \tilde V_i^{(2)}}$.
""",
        "slide3_title": "OOS Monte Carlo proof & post-AFML upgrades",
        "slide3_body": r"""
* **CLA's three failures (§16.2, Table 16.1):** extreme concentration (92.7% in top-5 holdings, 3 zero weights even at modest $\kappa = 150.9$), high turnover, and poor OOS variance.
* **AFML 10,000-run Monte Carlo (§16.6, Snippets 16.4–16.5):**
  * **HRP:** $\sigma^2 = \mathbf{0.0671}$ (lowest variance, works even on singular $V$!)
  * **IVP:** $\sigma^2 = 0.0928$ (`+38.2%` higher variance — ignores correlations during systemic shocks)
  * **CLA:** $\sigma^2 = 0.1157$ (`+72.5%` higher variance — even though min-variance is CLA's own objective!)
* **2019–2025 `quantresearch.org` upgrades:** **NCO** (Nested Clustered Optimization, `skfolio`/`Riskfolio-Lib`) and analytical variance proof (Antonov, Lipton & López de Prado, *Risk* 2025).
""",
        "slide4_title": "Exercises & primary study path (Ch. 16)",
        "slide4_body": r"""
**Selected AFML Chapter 16 Exercises:**
* **Ex 16.1 & 16.2:** Downsample strategy PnL streams to bet frequency and compare HRP, CLA, and IVP weights on a multi-coin Binance perpetual basket.
* **Ex 16.3:** Randomly perturb eigenvalues $\tilde\Lambda_{n,n} = \Lambda_{n,n}\varepsilon_n$ ($\varepsilon_n \sim U[0,1]$) to test allocator weight stability.
* **Ex 16.4 & 16.5:** Extend HRP to dollar-neutral portfolios ($\sum w_n = 0, |w_n| \le 1$) and incorporate expected-return views.

**Next build:** `notebooks/16_hrp.py` (benchmarked against `quantresearch.org/HRP.py.txt` and `skfolio`).
""",
    },
    {
        "slug": "ch17-structural-breaks",
        "chapter": "17",
        "part": "Part 4 · Useful Financial Features",
        "sections": "§17.1–17.4 · Snippets 17.1–17.4 · Table 17.1",
        "notebooks": "`17_structural_breaks` 🟡",
        "thesis": "Regime shifts break static models and offer the richest alpha; detect mean shifts via CUSUM tests and explosive bubbles via backwards-expanding SADF, QADF, CADF, and martingale tests.",
        "tiles": [("O(T³)", "SADF compute wall"), ("4", "book code snippets"), ("5", "chapter exercises")],
        "slide2_title": "CUSUM break tests, Chow DF, SADF & SMT",
        "slide2_body": r"""
* **CUSUM break tests (§17.3):** *Brown–Durbin–Evans* recursive OLS residuals ($\omega_t$); *Chu–Stinchcombe–White* levels test $S_{n,t} = \frac{y_t - y_n}{\hat\sigma_t\sqrt{t-n}}$ vs. $c_\alpha = \sqrt{4.6 + \ln(t-n)}$.
* **Chow-type DF (§17.4.1):** $\Delta y_t = \delta y_{t-1}\mathbf{1}[t \ge \tau^* T] + \varepsilon_t$; unknown break $\text{SDFC} = \sup_{\tau^*} (\hat\delta/\hat\sigma_{\hat\delta})$ (assumes a *single* break lasting to $T$).
* **SADF (§17.4.2, Snippets 17.1–17.4):** fit $\Delta y_t = \alpha + \beta y_{t-1} + \sum_{l=1}^L \gamma_l \Delta y_{t-l} + \varepsilon_t$ on **log-prices** over backwards-expanding windows $t_0 \in [1, t-\tau]$:
  $$\text{SADF}_t = \sup_{t_0 \in [1, t-\tau]} \left\{\frac{\hat\beta_{t_0, t}}{\hat\sigma_{\hat\beta_{t_0, t}}}\right\}, \qquad \text{SMT}_t = \sup_{t_0 \in [1, t-\tau]} \left\{\frac{|\hat\beta_{t_0, t}|}{\hat\sigma_{\hat\beta_{t_0, t}}\,(t - t_0)^\phi}\right\}.$$
  Steady ($\beta < 0$), Unit-root ($\beta = 0$), Explosive ($\beta > 0$). **QADF** ($q$-quantile) & **CADF** (tail mean) tame outlier spikes in $\sup$.
""",
        "slide3_title": "Log-price necessity, outlier spikes & the $O(T^3)$ wall",
        "slide3_body": r"""
* **Raw vs. log prices (§17.4.2.1):** running ADF on raw prices injects heteroskedasticity when return vol is level-invariant; log-prices make scaling shift only the intercept.
* **Single-bubble blindness (§17.4.1):** periodically collapsing bubbles look stationary to single-break Chow DF tests — backwards-expanding SADF catches multiple bubbles in real time.
* **Outlier bias in $\sup$ (§17.4.2.4–5):** one bad timestamp print spikes $\text{SADF}_t$; QADF and CADF measure bulk tail shift vs. isolated outliers.
* **Compute wall (§17.4.2.2, Table 17.1):** $\frac{1}{2}(T-\tau)(T-\tau+1)$ regressions cost **~242 PFLOPs** across 356k E-mini dollar bars → directly motivates Ch. 20 `nestedParts` parallelisation!

> **Repo link (`05_fractional_differentiation`):** DOGEUSDT 2022-10's Twitter-takeover pump is an ideal real-world SADF testbed.
""",
        "slide4_title": "Exercises & primary study path (Ch. 17)",
        "slide4_body": r"""
**Selected AFML Chapter 17 Exercises:**
* **Ex 17.1:** Apply BDE and CSW CUSUM tests to dollar bars (e.g., DOGEUSDT 2022-10 pump).
* **Ex 17.2 & 17.3:** Compute SDFC, SADF, QADF, and CADF on dollar bars and classify Steady / Unit-Root / Explosive bars.
* **Ex 17.4 & 17.5:** Compare `SM-Poly1/2`, `SM-Exp`, and `SM-Power` across $\phi \in \{0.5, 1\}$, and check whether reciprocal prices $\{y_t^{-1}\}$ are needed to flag crashes.

**Next build:** `notebooks/17_structural_breaks.py` (`sadf`, `qadf`, `cadf` on DOGEUSDT 2022-10).
""",
    },
    {
        "slug": "ch18-entropy-features",
        "chapter": "18",
        "part": "Part 4 · Useful Financial Features",
        "sections": "§18.1–18.8 · Snippets 18.1–18.4",
        "notebooks": "`18x_entropy_of_the_tape` ✅ · `18_entropy` 🟡",
        "thesis": "Shannon, plug-in, and Kontoyiannis Lempel–Ziv entropy quantify market efficiency, adverse selection, and portfolio concentration — and reveal that fine-scale tape order disappears within 256 trades.",
        "tiles": [("4", "book code snippets"), ("3", "encoding schemes (§18.5)"), ("31/31", "decay confirmed (18x)")],
        "slide2_title": "Plug-in, Kontoyiannis LZ, encodings & Gaussian benchmark",
        "slide2_body": r"""
* **Plug-in MLE (§18.3, Snippet 18.1):** $\widehat{\mathbb{H}}_w = -\frac{1}{w}\sum_{y\in\mathcal{A}^w}\hat p_w(y)\log_2\hat p_w(y) = 1 - \frac{1}{w}D_{\mathbb{KL}}(\hat p_w \| \operatorname{Unif})$; subtract from 20 shuffles to cancel finite-sample bias and drift (`afml.entropy.predictability`).
* **Kontoyiannis LZ (§18.4, Snippets 18.3–18.4):** using longest prior match $L_i^n$, Doeblin-free reciprocal form:
  $$\tilde H_{n,k} = \frac{1}{k}\sum_{i=1}^k \frac{\log_2 n}{L_i^n}, \qquad \text{optimal window: } N \approx n + (\log_2 n)^2.$$
* **Encodings (§18.5):** *binary* (signs), *quantile* (in-sample uniform codes → higher mean entropy), *sigma* (fixed $\sigma$ bins → lower mean, spikes on rare extremes).
* **Gaussian differential entropy (§18.6):** $H = \frac{1}{2}\ln(2\pi e\sigma^2) \approx 1.42$ nats (note nats vs. discrete bits!). **Meucci concentration (§18.8.3):** $H_{\text{conc}} = 1 - \frac{1}{N}\exp(-\sum_i \theta_i \ln\theta_i)$ on PCA risk shares.
""",
        "slide3_title": "Kontoyiannis caveats & 31-month empirical check (`18x`)",
        "slide3_body": r"""
* **Three Kontoyiannis traps (§18.4):** (1) short strings are non-monotonic; (2) expanding mode needs **even** length $N$; (3) trailing bits can become invisible → reverse string `konto(msg[::-1])`. **Adverse selection (§18.8.4):** high VPIN $|OI_\tau|$ hurts market makers only when order flow is *high-entropy* (unpredictable).

@@SVG_18X@@

**Panel verdict (`18x`):** `ch18-randomness-grows-with-aggregation` @@BADGE_18@@ (`pred_1 − pred_256 = @@DIFF_18X@@` bits/symbol, **31/31 > 0**; 17/31 bid–ask bounce vs. 14/31 sweeps).
""",
        "slide4_title": "Exercises & primary study path (Ch. 18)",
        "slide4_body": r"""
**Selected AFML Chapter 18 Exercises:**
* **Ex 18.1 & 18.2:** Compare plug-in vs. Kontoyiannis ($n=100$) across binary, 10-letter quantile, and $1\sigma$ encodings on dollar bars, plus consecutive sign-agreement blocks.
* **Ex 18.3 & 18.4:** Benchmark 1,000 $\mathcal{N}(0, 1)$ draws vs. AR(1) $y_t = 0.5y_{t-1} + x_t$ in 8 quantiles under plug-in vs. Kontoyiannis ($n=10, 100$).
* **Ex 18.5:** Compute Meucci portfolio entropy across uniform vs. unequal PC risk-share schedules.

**Action loop:** run `notebooks/18x_entropy_of_the_tape.ipynb` → implement `block_entropy` and Kontoyiannis `konto(msg[::-1])`.
""",
    },
    {
        "slug": "ch19-microstructural-features",
        "chapter": "19",
        "part": "Part 4 · Useful Financial Features",
        "sections": "§19.1–19.7 · Snippets 19.1–19.2",
        "notebooks": "`19x_order_flow_memory` ✅ · `19_microstructure` 🟡",
        "thesis": "Three generations of microstructure features — price spreads, strategic impact lambdas (as t-values), and sequential VPIN/order-flow toxicity — decode institutional footprints hidden in the tape.",
        "tiles": [("3", "feature generations"), ("4", "predatory HFT types"), ("30/31", "persistent flow (19x)")],
        "slide2_title": "Three generations of microstructure features",
        "slide2_body": r"""
* **1st Gen — Price sequences (§19.3):** Tick rule (+ 5 transforms: Kalman $\mathbb{E}_t[b_{t+1}]$, breaks, entropy, runs, FFD of $\sum b_t$); **Roll spread** $c = \sqrt{\max(0, -\operatorname{Cov}[\Delta p_t, \Delta p_{t-1}])}$; Parkinson/Beckers High–Low vol; **Corwin–Schultz spread & Becker–Parkinson vol** (Snippets 19.1–19.2, vital in OTC/bond markets).
* **2nd Gen — Strategic trade (§19.4, use regression *t-values*, not raw $\hat\lambda$!):**
  $$\text{Kyle: } \Delta p_t = \lambda(b_t V_t) + \varepsilon_t \;\Big(\lambda = \tfrac{1}{2}\sqrt{\Sigma_0/\sigma_u^2}\Big), \quad \text{Amihud: } |\Delta\ln\tilde p_\tau| \propto \sum p_t V_t, \quad \text{Hasbrouck: } \Delta\ln\tilde p_\tau \propto \sum b_t\sqrt{p_t V_t}.$$
* **3rd Gen — Sequential trade & footprints (§19.5–19.7):** EKOP **PIN**, volume-bar **VPIN** $= \frac{1}{nV}\sum |V_\tau^B - V_\tau^S|$, GUI round sizes, 4 predatory HFT types, TWAP first-5s spikes, and **microstructural info** $\varphi_\tau = F[-L_\tau]$.
""",
        "slide3_title": "Order-splitting persistence & 31-month check (`19x`)",
        "slide3_body": r"""
AFML §19.6.5 (Toth et al. 2011) notes sub-hour order-flow memory comes from **order splitting**, not herding. Testing Muhle-Karbe et al. (2026) ($H_0 \approx 3/4$) on exact Binance aggressor sides:

@@SVG_19X@@

**Panel verdict (`19x`):** `ch19-flow-persistence` @@BADGE_19@@ — dollar flow is persistent (**30/31**), yet whale bursts pull `H0 = @@H0_19@@` (vs. `H0_count = @@H0_CNT_19@@`), flipping $2H_0 - 1.5$ negative (`@@HVOL_PRED_19@@` vs. `@@HVOL_19@@`); volume scaling $H_0 - 0.5$ matches!
""",
        "slide4_title": "Exercises & primary study path (Ch. 19)",
        "slide4_body": r"""
**Selected AFML Chapter 19 Exercises:**
* **Ex 19.1–19.4:** Benchmark tick rule against true aggressor side (`01_data`), fit Roll spread, compare Parkinson/Beckers High–Low vol vs. close-to-close std, and compute Corwin–Schultz spread (`Snippet 19.1`).
* **Ex 19.5–19.8:** Estimate Kyle, Hasbrouck, and Amihud $\lambda$ ($t$-values) on dollar bars, and compute volume-bar VPIN across a volatility event (DOGE Oct 2022 pump).
* **Ex 19.9–19.12:** KS-test order-size shifts and TWAP first-5s minute spikes, and test lag-1 serial correlation of signed volume (`19x`).

**Action loop:** run `notebooks/19x_order_flow_memory.ipynb` → implement `structure_function` and compare `side="true"` vs. `tick_rule`.
""",
    },
    {
        "slug": "ch20-multiprocessing-vectorization",
        "chapter": "20",
        "part": "Part 5 · High-Performance Computing",
        "sections": "§20.1–20.6 · Snippets 20.1–20.14",
        "notebooks": "`scripts/sweep.py` + `src/afml/` ✅",
        "thesis": "Vectorise first in C/NumPy, defeat Python's GIL via multiprocessing over atoms and molecules, balance O(N²) loops with nested triangular partitions, and reduce large outputs on the fly.",
        "tiles": [("14", "book code snippets"), ("3", "parallelism levels"), ("6", "chapter exercises")],
        "slide2_title": "Atoms, molecules, `nestedParts` & streaming reduction",
        "slide2_body": r"""
* **Three parallelism levels (§20.2–20.3):** (1) vectorised C/NumPy array ops (Snippets 20.1–20.2), (2) multi-core `multiprocessing` (defeating Python's GIL, which caps multithreading at 1 core), (3) multi-node HPC (Ch. 22).
* **Atoms & molecules (§20.4):** *atoms* = indivisible tasks; *molecules* = batches dispatched asynchronously via `mpPandasObj` (Snippets 20.7–20.10). Use `linParts` (Snippet 20.5) for equal-cost work.
* **Nested triangular partitions (`nestedParts`, §20.4.2, Snippet 20.6):** for $O(N^2)$ lower-triangular loops (SADF, covariance), equal-work row boundaries solve $\frac{r_m(r_m+1)}{2} - \frac{r_{m-1}(r_{m-1}+1)}{2} = \frac{N(N+1)}{2M}$:
  $$r_m = \frac{-1 + \sqrt{1 + 4\left(r_{m-1}^2 + r_{m-1} + \dfrac{N(N+1)}{M}\right)}}{2}.$$
* **On-the-fly reduction (`processJobsRedux`, Snippets 20.12–20.14):** stream-reduce worker outputs (e.g., out-of-core PCA $P_M = \sum_b Z_b W_{b,M}$) so RAM never overflows.
""",
        "slide3_title": "Stragglers, Heisenbugs & pickle hooks",
        "slide3_body": r"""
* **Straggler imbalance (§20.4.2):** linear row splits on triangular tasks leave early cores idle while the last core runs alone; fix with `nestedParts` and `mpBatches > 1` (smaller molecules, front-loading heavy tasks).
* **Heisenbugs (§20.5 Note 1):** concurrency bugs change behaviour under a debugger → always validate logic with `numThreads = 1` (`processJobs_`, Snippet 20.8) before fanning out.
* **Unpicklable bound methods (§20.5.4, Snippet 20.11):** register custom `copyreg` pickle/unpickle hooks so Python `multiprocessing` can ship class methods.
* **Repo mapping:** `bars.dollar_bars` and `experiments.momentum_tstat` vectorise first with NumPy `cumsum`; 31-month sweeps fan out as symbol-month molecules via `scripts/sweep.py` + `gpu-swarm`.
""",
        "slide4_title": "Exercises & primary study path (Ch. 20)",
        "slide4_body": r"""
**Selected AFML Chapter 20 Exercises:**
* **Ex 20.1 & 20.2:** Benchmark un-vectorised vs. vectorised Cartesian products (`Snippets 20.1–20.2`) with `timeit` and list AFML algorithms that benefit directly.
* **Ex 20.3 & 20.4:** Modify double-barrier search (`Snippet 20.4`) to use two-nested triangular molecules and benchmark speedups.
* **Ex 20.5 & 20.6:** Refactor barrier search with `mpPandasObj` and extend `mpPandasObj` for `upperTriang=True` partitions.

**Repo practice:** vectorise `afml.weights.sequential_bootstrap` (exercise in `04_sample_weights`) and inspect `scripts/sweep.py`.
""",
    },
    {
        "slug": "ch21-brute-force-quantum",
        "chapter": "21",
        "part": "Part 5 · High-Performance Computing",
        "sections": "§21.1–21.6 · Snippets 21.1–21.7",
        "notebooks": "Reference indexed (`book_index.yml`)",
        "thesis": "Multi-horizon portfolio trajectories with non-continuous transaction costs and time-varying forecasts are non-convex and NP-hard — integer enumeration solves small instances and maps directly onto quantum annealers.",
        "tiles": [("7", "book code snippets"), ("|Ω|<sup>H</sup>", "trajectory space size"), ("5", "chapter exercises")],
        "slide2_title": "Dynamic multi-horizon Sharpe & pigeonhole enumeration",
        "slide2_body": r"""
* **Global dynamic trajectory problem (§21.3–21.4):** over $H$ horizons with time-varying $(\mu_h, V_h)$ and non-continuous impact costs $\tau_h[\omega] = \sum_n c_{n,h}\sqrt{|\omega_{n,h} - \omega_{n,h-1}|}$:
  $$\max_{\omega \in \Phi}\; SR[\omega] = \frac{\sum_{h=1}^{H}\big(\omega_h'\mu_h - \tau_h[\omega]\big)}{\sqrt{\sum_{h=1}^{H}\omega_h' V_h \omega_h}}.$$
* **Why convex optimisers fail (§21.2–21.4):** three simultaneous violations — non-IID $(\mu_h, V_h)$, non-continuous path-dependent $\tau_h[\omega]$, and non-convex global Sharpe ratio.
* **Integer discretisation (§21.5, Snippets 21.1–21.3):** ordered allocations $x_1 + \dots + x_N = K$ give $|p_{K,N}| = \binom{K+N-1}{N-1}$ pigeonhole compositions (`pigeonHole`), signed across $\{-1,1\}^N$ into static set $\Omega$, and chained over $H$ horizons into $|\Phi| = |\Omega|^H$ trajectories (`dynOpt`) — zero matrix inversion!
""",
        "slide3_title": "Myopic static trap, NP-hardness & quantum superposition",
        "slide3_body": r"""
* **Static myopic trap (§21.6, Snippets 21.4–21.7):** chaining local static Markowitz optima (`statOpt`) ignores cross-horizon turnover drag and underperforms the global dynamic trajectory (`dynOpt`).
* **Combinatorial explosion (§21.2, §21.5):** $|\Phi| = |\Omega|^H$ scales like the Travelling Salesman Problem — digital computers must inspect trajectories sequentially.
* **Quantum computing connection (§21.1–21.2):** qubits exploit linear superposition to represent combinatorial trajectory spaces simultaneously, motivating **Rosenberg et al. (2016)** solving dynamic trading trajectories on a **quantum annealer** without Garleanu & Pedersen's (2012) IID Gaussian assumptions.
* **Link to Ch. 16:** `rndMatWithRank` (Snippet 21.4) also demonstrates how rank-deficient covariance matrices drive Markowitz's curse.
""",
        "slide4_title": "Exercises & primary study path (Ch. 21)",
        "slide4_body": r"""
**Selected AFML Chapter 21 Exercises:**
* **Ex 21.1:** Prove the ordered composition count $|p_{K,N}| = \binom{K+N-1}{N-1}$ via a pigeonhole / stars-and-bars argument.
* **Ex 21.2:** Generate fixed-rank random matrices (`rank = 1, 5, 10` on $1000 \times 10$) to inspect covariance eigenvalues and connect rank deficiency to Ch. 16.
* **Ex 21.3–21.5:** Benchmark `size=3` vs. `size=4`, estimate the largest problem solvable in 1 year after Ch. 20 parallelisation, and identify the (unrealistic) conditions where static myopic equals global dynamic optimality.
""",
    },
    {
        "slug": "ch22-hpc-forecasting",
        "chapter": "22",
        "part": "Part 5 · High-Performance Computing",
        "sections": "§22.1–22.8 (Wu & Simon, LBNL)",
        "notebooks": "`scripts/sweep.py` (`gpu-swarm`) ✅",
        "thesis": "Guest chapter (LBNL/NERSC): bare-metal HPC software (MPI, HDF5, in-situ ADIOS) cuts Flash Crash VPIN/HHI analysis from hours to seconds and avoids 2–10× cloud virtualisation slowdowns.",
        "tiles": [("234×", "512-core MPI speedup"), ("720×", "C++/HDF5 VPIN speedup"), ("2–10×", "cloud VM slowdown")],
        "slide2_title": "HPC vs. commercial cloud & the MPI / HDF5 / ADIOS triad",
        "slide2_body": r"""
* **Flash Crash catalyst (§22.1–22.2):** SEC/CFTC took **5 months** to analyse ~20 TB from May 6, 2010; DOE/NERSC HPC routinely processes hundreds of TB in minutes.
* **HPC vs. Cloud (§22.3–22.4):** cloud optimises throughput across independent objects with distributed node storage & **virtualised** networking (running coupled scientific codes **2–10× slower**, up to 53×, and costing **1.5–7× more** TCO in Magellan/NAS studies); HPC uses bare-metal InfiniBand + concentrated parallel storage for low-latency coupled streams.
* **Core HPC software triad (§22.5):**
  1. **MPI (§22.5.1):** portable point-to-point & collective inter-node messaging (MPICH).
  2. **HDF5 (§22.5.2):** compressed, indexed multi-dimensional binary arrays (beats ASCII I/O by **21×**).
  3. **In-Situ Processing (§22.5.3):** ADIOS + ICEE analyse/filter streams *in-flight* to bypass slow disk growth (<5%/yr vs. 2×/18 mo CPU).
""",
        "slide3_title": "CIFT financial & scientific benchmarks (§22.6)",
        "slide3_body": r"""
| Case study (§22.6) | Key engineering & empirical result |
|---|---|
| **Flash Crash VPIN & HHI (§22.6.4)** | Serial HDF5 cut ASCII runtime **21×** (3.5 hr → 604 s); 512-core MPI reached **2.58 s** (**234×** speedup); HDF5 indexing added **3.7×** |
| **Global VPIN calibration (§22.6.5)** | 67 mo × 100 futures: C++/HDF5 cut 18 min → **1.5 s** (**720×**); global tuning cut false alarms **20% → 7%** (<1% on rates/index) |
| **Non-uniform FFT on ticks (§22.6.6)** | Irregular natural-gas ticks exposed daily (`366/yr`), weekly (`52/yr`), and **>10× once-per-minute (`527,040/yr`) TWAP spikes** in second 1 |
| **Cross-domain CIFT (§22.6.1–3)** | Supernovae (11 hr), fusion blobs (ms/step), smart-meter peaks (white-box LTAP beat recursive GTB error drift) |
""",
        "slide4_title": "Applied synthesis drills & repo workflow (Ch. 22)",
        "slide4_body": r"""
*(Note: AFML Chapter 22 ends at §22.8 Acknowledgments with no numbered book exercises; practical drills derived from §22.4–22.6:)*
1. **Binary vs. ASCII I/O (§22.5.2, §22.6.4):** Benchmark Parquet/HDF5 against gzipped CSV on `DOGEUSDT 2022-10` (9.7M ticks) and measure read latency and disk footprint.
2. **Non-uniform FFT for TWAP detection (§22.6.6):** Apply a Lomb–Scargle periodogram / NUFFT to irregular Binance trade timestamps and test for once-per-minute (`1/60 Hz`) and 8-hour funding periodicities.
3. **Distributed sweeps in `adv_fin_ml`:** Inspect `scripts/sweep.py` (`gpu-swarm` resumable work queue across free local/Kaggle workers) — the modern lightweight analogue of CIFT's batch orchestration.
""",
    },
]
