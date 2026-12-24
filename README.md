# Non-Maturity Deposit Models (NMD Models)

![Python](https://img.shields.io/badge/Python-3.12%2B-blue?logo=python&style=for-the-badge)
![Pandas](https://img.shields.io/badge/pandas-Data%20Analysis-purple?logo=pandas&style=for-the-badge)
![NumPy](https://img.shields.io/badge/NumPy-Numerical-green?logo=numpy&style=for-the-badge)
![SciPy](https://img.shields.io/badge/SciPy-Scientific%20Computing-blue?logo=scipy&style=for-the-badge)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-blueviolet?style=for-the-badge&logo=Plotly&logoColor=white)
![MIT](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

A complete end-to-end implementation of Non-Maturity Deposit (NMD) Models for IRRBB Measurement, behavioral analysis, and Asset-Liability Management (ALM) — built in Python across 10 sequential Jupyter notebooks.

<p align="center">
<img width="1536" height="1024" alt="สอนการพัฒนาแบบจำลอง Non-Maturity Deposit Models (NMD Models) ตั้งแต่ต้นจนจบ" src="https://github.com/user-attachments/assets/b49ff7f7-1234-484c-867b-2e2ecb2eb126" />
</p>

## Overview
### What is NMD and why does it matter?
**Non-Maturity Deposits (NMD)** are bank deposits with no contractual maturity date e.g., savings accounts, current accounts, and demand deposits. Customers can withdraw at any time, yet in practice most balances remain stable for years. This creates a fundamental challenge for banks:

- **Liquidity risk (ILAAP)**: If customers suddenly withdraw, the bank must have enough liquid assets to pay them.
- **Interest rate risk (IRRBB)**: The bank invests deposits at market rates but pays customers a lower "sticky" deposit rate. When interest rates change, both the value of investments and the cost of funding shift — but not at the same speed.

Under **BCBS 368** (*Interest Rate Risk in the Banking Book*, April 2016), banks are required to model NMD Behavior explicitly, quantify how sensitive their economic value is to interest rate movements, and report this exposure to regulators. This repository implements the complete NMD Modeling framework from raw data to IRRBB Disclosure tables with consideration of ILAAP integrated. 

## Project Structure
The project is built as **10 Sequential Jupyter Notebooks** (Notebook 01 - Notebook 10), each responsible for one modeling layer. Outputs from upstream notebooks flow as inputs into downstream ones via serialized model objects (`.pkl`).

```
Synthetic Data → Behavioral Models → Rate Models → Valuation → Hedging → IRRBB Report
     NB01            NB02–NB03        NB04–NB05    NB06–NB07  NB08–NB09     NB10
```

### What makes this implementation distinctive
- Fully reproducible — Every result can be traced back to Notebook 01's random seed.
- Guided by BCBS 368 — Core deposit caps, repricing buckets, and rate shock scenarios follow the logic of the standard. The EVE in Notebook 06 values the deposit franchise including new business, while the run-off EVE measure under the six rate scenarios is in Notebook 10.
- No OOP — All logic implemented as standalone functions with full docstrings.
- Modular — Each notebook can be modified or extended independently.

```
nmd_model/
├── model/                                        #Trainned model and parameters (pkl.)
│   ├── survival_model.pkl
│   ├── stable_model.pkl
│   ├── threshold_model.pkl
│   ├── runoff_model.pkl
│   ├── yield_curve.pkl
│   ├── dynamics_model.pkl
│   ├── eve_model.pkl
│   ├── floor_model.pkl
│   ├── hedge_model.pkl
│   └── allocation_model.pkl
├── notebooks/
│   ├── 01_data_generation.ipynb
│   ├── 02_survival_decay.ipynb
│   ├── 03_stable_nonstable.ipynb
│   ├── 04_deposit_rate_model.ipynb
│   ├── 05_deposit_decay.ipynb
│   ├── 06_economic_theory.ipynb
│   ├── 07_nmd_floor.ipynb
│   ├── 08_structural_hedge.ipynb
│   ├── 09_wealth_allocation.ipynb
│   └── 10_irrbb_integration.ipynb
├── src/
│   ├── data_generator.py
│   ├── survival_analysis.py
│   ├── stable_nonstable_model.py
│   ├── deposit_rate_model.py
│   ├── deposit_decay_model.py
│   ├── economic_theory.py
│   ├── nmd_floor.py
│   ├── caterpillar.py
│   ├── rate_scenarios.py
│   ├── wealth_allocation.py
│   ├── reporting.py
│   └── plot_function.py
├── images/                                       #Result charts used in README
│   ├── 01_data_generation.png
│   ├── 02_survival_decay.png
│   ├── 03_stable_nonstable.png
│   ├── 04_deposit_rate_model.png
│   ├── 05_runoff_profile.png
│   ├── 05_replicating_portfolio.png
│   ├── 06_economic_theory.png
│   ├── 07_nmd_floor.png
│   ├── 08_structural_hedge.png
│   ├── 09_wealth_allocation.png
│   └── 10_irrbb_integration.png
├── data/          
│   ├── processed
│   └── raw/
│       ├── nmd_data.parquet
│       └── nmd_cohort.parquet
├── requirements.txt
└── README.md
```

### Data Flow Architecture
Each notebook exports key outputs via `pickle` for downstream use. The diagram below shows the complete dependency chain.

```
NB01: Data Generation
  └─► nmd_data.parquet ───────────────────────────────────────► All
  └─► nmd_cohort.parquet ─────────────────────────────────────► NB02, NB05
        │
        ├─► NB02: Survival Decay
        │     └─► survival_model.pkl (hazard by months on book, macro stress) ► NB05
        │
        ├─► NB03: Stable/Non-Stable
        │     └─► stable_model.pkl (stable=85.6%) ─────────────► NB05, NB10
        │
        ├─► NB04: Deposit Rate Model
        │     └─► threshold_model.pkl (β=0.299, g=0.0050, λ⁺=0.174, λ⁻=0.519) ► NB05, NB06
        │
        ├─► NB05: Deposit Decay
        │     └─► core_balance=3,025 MB, WAL=4.18Y (stress 3.43Y) ───────────► NB07, NB08, NB09, NB10
        │     └─► yield_curve.pkl ─────────────────────────────► NB08, NB09
        │
        ├─► NB06: Economic Theory (EVE)
        │     └─► dynamics_model.pkl ──────────────────────────► NB07, NB10
        │     └─► eve_model.pkl (EVE=915 MB, ΔEVE(+200/−200bps)=+196/−259 MB) ► NB10
        │
        ├─► NB07: NMD Floor
        │     └─► floor_model.pkl (cost 0.0 MB, 1.3 MB at −200bps) ► NB10
        │
        ├─► NB08: Structural Hedge
        │     └─► hedge_model.pkl (7Y/7 tranches, net NII=127 MB) ─► NB09, NB10
        │
        └─► NB09: Wealth Allocation
              └─► allocation_model.pkl (60% / 26% / 14%, net NII=171 MB, LCR=100%, NSFR=118%) ► NB10

NB10: IRRBB Integration
  └─► 4 output tables:
        1. Model summary
        2. Change in EVE (six scenarios)
        3. Change in NII (years 1 to 3)
        4. Repricing gap
```

## Project Details
### 1. Synthetic Data Generation
**Purpose:** Generate 150 months of realistic NMD Data capturing the joint dynamics of market rate, deposit rate, deposit balance, macro-economic variables and CDS spread, together with a cohort panel for behavioural runoff analysis. The real NMD Data is proprietary and varies significantly across institutions. Synthetic data allows full reproducibility, and because the true parameters are known, every model in the repository can be checked against them.

**Dataset 1: Aggregate monthly data**

| Variable | Unit | Model |
|---|---|---|
| Market rate `r_t` | Decimal | Medium-term rate (between the 3Y and 5Y points of the curve), AR(1) on levels, long-run mean 5.0% |
| Repo rate | Decimal | AR(1) on levels, long-run mean 2.5%, correlated with `r_t` (0.80) |
| Deposit rate `d_t` | Decimal | Partial adjustment toward `0.30·r_t − 0.005`, λ⁺ = 0.15 (rise), λ⁻ = 0.45 (cut) |
| Balance `D_t` | MB | `Δln D_t = 0.01 − 0.20·(r_t − d_t) − 0.025·1(CDS > 100) + seasonal + ε_t` |
| Unemployment | Decimal | Independent AR(1), long-run mean 4.0% |
| CDS spread | bps | Log AR(1) with one injected stress episode |

**Dataset 2: Cohort panel**

A new cohort opens every month and is tracked as a closed group, so its balance can only run off. The panel is a sample: each cohort opens at 0.4–1.2% of the aggregate balance, so the panel total stays below the aggregate. The monthly runoff hazard depends on account age and on the macro environment:

```
logit h(c, a, t) = logit h0(a) + 30·(repo_t − 2.5%) + 15·(unemp_t − 4.0%) + u_c + v_t + e_ct
h0(a)            = 0.6% + (2.5% − 0.6%)·exp(−(a − 1) / 12)
```

New accounts run off at about 2.5% per month and the hazard settles at 0.6% per month once the cohort is seasoned. `u_c`, `v_t` and `e_ct` are the cohort effect, a common monthly shock and idiosyncratic noise.

**Output:**
- `data/raw/nmd_data.parquet` — 150 rows × 6 columns
- `data/raw/nmd_cohort.parquet` — 149 cohorts, 11,324 cohort-months (`cohort`, `date`, `mob`, `balance`)

<p align="center">
<img width="1988" alt="สอนการพัฒนาแบบจำลอง Non-Maturity Deposit Models (NMD Models) ตั้งแต่ต้นจนจบ" src="images/01_data_generation.png" />
</p>

### 2. Survival Decay Model
**Purpose:** Measure how quickly deposit balances run off as accounts age, and how the runoff profile shifts under macro stress. The aggregate balance series mixes new and seasoned money: young accounts run off fast while seasoned accounts are sticky. Tracking cohorts by months on book separates this age effect from calendar-time (macro) effects.

**Method — Discrete-time hazard model on cohort data:**
1. Monthly runoff rate per cohort: `RR(c, t) = 1 − B(c, t) / B(c, t−1)`
2. Survival triangle: `S(c, a) = B(c, a) / B(c, 0)` by cohort and months on book
3. Empirical hazard by age, weighted by the balance at risk: `h(a) = Σ_c [B(c, a−1) − B(c, a)] / Σ_c B(c, a−1)`
4. Hazard model on the logit scale, weighted by the lagged balance, standard errors clustered by calendar month:
   `logit h(c, a, t) = Σ_k γ_k·1[a ∈ bucket k] + b_repo·(repo_t − mean) + b_unemp·(unemp_t − mean) + ε`
5. Survival curve at average conditions: `S(a) = S(a−1)·(1 − h(a))`, long-run hazard = hazard of the 61+ months bucket
6. Stressed survival curve: repo rate +150 bps and unemployment +2 pp fed through the MEV coefficients

**Why not Cox Regression?**
Cox PH is designed for binary events (closed vs. open). NMD has *partial runoff* that balance declines gradually with no single exit event. Discrete hazard rates of balance capture this continuous erosion.

**Results:**

| Item | Value |
|---|---|
| Hazard at age 1 | 2.18% per month |
| Long-run hazard (61+ months) | 0.56% per month |
| b_repo / b_unemp | 33.0 (t = 11.7) / 14.5 (t = 11.7) |
| Survival at 1Y / 5Y / 10Y (base) | 81.1% / 57.1% / 40.8% |
| Survival at 1Y / 5Y / 10Y (stress) | 63.5% / 29.5% / 14.2% |

**Output:**
- `survival_model.pkl` — fitted hazard model, base and stressed survival curves, long-run hazard

<p align="center">
<img width="1390" alt="สอนการพัฒนาแบบจำลอง Non-Maturity Deposit Models (NMD Models) ตั้งแต่ต้นจนจบ" src="images/02_survival_decay.png" />
</p>

### 3. Stable / Non-Stable Decomposition
**Purpose:** Separate the deposit balance into a stable portion, which is expected to stay through a severe outflow, and a non-stable portion, which may leave. Only the stable portion can be invested long term. Investing volatile balances in long duration assets creates liquidity risk.

**Method — 12-month Volume-at-Risk:**

Monthly log changes of the balance are treated as independent normal draws (geometric Brownian motion). Over a 12-month horizon the worst balance change at 99% confidence is:
```
shock      = exp(12·μ + z₀.₀₁·σ·√12) − 1
stable_pct = 1 + shock
```
- A 12-month horizon matches the one-year view of liquidity and repricing risk and captures outflows that build up over several months, which a one-month view misses.
- The √12 scaling needs monthly changes to be serially uncorrelated (lag-1 autocorrelation = 0.07).
- Backtest: the shock is compared with every observed 12-month balance change.

**Results:**
| Item | Value |
|---|---|
| Monthly volatility (σ) | 1.93% |
| Worst 12-month change (99%) | −14.4% |
| Stable / Non-stable | 85.6% / 14.4% |
| Stable / Non-stable balance (latest) | 4,315.6 / 724.0 MB |
| Worst observed 12-month change | −13.4% (0 breaches in 138 windows) |

**BCBS 368 Regulatory Caps:**
| Segment | Max Core % | Max WAL |
|---|---|---|
| Retail Transactional | 90% | 5.0Y |
| Retail Non-transactional | 70% | 4.5Y |
| Wholesale | 50% | 4.0Y |

**Output:** `stable_model.pkl`

<p align="center">
<img width="1990" alt="สอนการพัฒนาแบบจำลอง Non-Maturity Deposit Models (NMD Models) ตั้งแต่ต้นจนจบ" src="images/03_stable_nonstable.png" />
</p>

### 4. Deposit Rate Model
**Purpose:** Model how deposit rates respond to changes in market rates, both how much is passed through in the long run and how fast. The pass-through speed determines how quickly the bank's funding cost increases when rates rise. Slow pass-through means sticky deposit rates that keep spreads wide for longer, creating implicit duration risk.

**Method — Asymmetric threshold (partial adjustment) model:**
```
d*_t = β·r_t − g                                   (long-run equilibrium)
d_t  = d_{t−1} + λ_t·(d*_t − d_{t−1}) + ε_t
λ_t  = λ⁺ if d*_t > d_{t−1} (bank should raise),  λ⁻ otherwise (bank should cut)
```
All four parameters are estimated together by non-linear least squares. A static regression `d = α + β·r` understates β, because the deposit rate only catches up with the market gradually. The half-life of a gap is `ln 0.5 / ln(1 − λ)` months.

**Results:**
| Parameter | Value | Meaning |
|---|---|---|
| β | 0.299 (t = 13.6) | Long-run pass-through: a 100 bps market move ends up as 29.9 bps on deposits |
| g | 0.0050 (t = 4.7) | Equilibrium bank spread (50 bps) |
| λ⁺ | 0.174 | Rate rise: half-life 3.6 months |
| λ⁻ | 0.519 | Rate cut: half-life 0.9 months |

Banks raise deposit rates slowly but cut them quickly, protecting margins on the way down. The asymmetry is significant (Wald test of λ⁺ = λ⁻: p-value = 0.001). One-step RMSE is 5.1 bps.

**Core balance:** `Core = Stable × (1 − β) = 85.6% × (1 − 0.299) = 60.0%` of the total balance.

**Output:** `threshold_model.pkl`

<p align="center">
<img width="1390" alt="สอนการพัฒนาแบบจำลอง Non-Maturity Deposit Models (NMD Models) ตั้งแต่ต้นจนจบ" src="images/04_deposit_rate_model.png" />
</p>

### 5. Deposit Decay Model
**Purpose:** Build two views of the core deposit, each answering a different question.

| Component | Question | Used for |
|---|---|---|
| Runoff profile | When does the core balance leave the bank? | IRRBB repricing buckets, NMD floor, IRRBB report |
| Static replicating portfolio | Which fixed-maturity tenors reproduce the deposit rate, and at what margin? | Funds transfer pricing and investment of core deposits |

**Core Balance Formula:**
```
Core Balance = Total Balance × stable_pct × (1 − β)
             = 5,039.6 MB × 85.63% × (1 − 0.2991) = 3,024.9 MB  (60.0% of total)
```
- `stable_pct`: Share of balance that stays through a severe 12-month outflow (NB03)
- `(1 − β)`: Repricing stickiness, the share whose rate does not follow the market (NB04)

#### 5.1 Runoff Profile
The portfolio today is a mix of young and seasoned accounts (average age 66 months), so each age group continues along the NB02 hazard curve from its own age. An account that is 60 months old next runs off at the hazard of month 61, not month 1:
```
S(t) = Σₐ Bₐ · Πₖ₌₁..ₜ (1 − h(a + k)) / Σₐ Bₐ
```
- `Bₐ`: balance at age `a` in the latest month of the cohort panel; the core deposit is assumed to have the same age mix as the panel
- `h`: hazard by months on book at average macro conditions
- The balance still on book after 60 months is slotted at 5 years, so the average maturity cannot exceed the 5-year BCBS 368 cap for retail transactional deposits
```
WAL = Σ (t/12)·CF_t + 5 × Residual₆₀
```

The same profile is rebuilt under the NB02 macro stress (repo rate +150 bps, unemployment +2 pp, held for the full horizon):

| Item | Base | Stress |
|---|---|---|
| Survival at 1 year | 92.1% | 83.7% |
| Residual at 5 years (slotted at 5Y) | 69.8% | 45.7% |
| Weighted Average Life | **4.18 years** | **3.43 years** |

Under stress the core balance leaves faster and its average life shortens by about nine months, which matters when long-dated assets are funded with it. The stressed levels lie above the range observed in the sample, so the result extrapolates the estimated sensitivities.

**Limitation:** The WAL depends mainly on the 5-year horizon. The 69.8% of the core balance still on book after 60 months is slotted at 5 years and contributes 3.49 of the 4.18 years (about 83%). A different horizon would change the WAL, and with it the tenor of the structural hedge in NB08.

<p align="center">
<img width="1380" alt="สอนการพัฒนาแบบจำลอง Non-Maturity Deposit Models (NMD Models) ตั้งแต่ต้นจนจบ" src="images/05_runoff_profile.png" />
</p>

#### 5.2 Static Replicating Portfolio
Each tenor is a rolling book: every month the oldest slice matures and is reinvested, so the book earns the average of the yields over its tenor rather than the current market yield.
```
ȳᵢ(t)   = average of the last 12·Tᵢ monthly yields of tenor i
Minimise  std(Ȳ·w − deposit_rate)
s.t.      Σwᵢ = 1,  average tenor ≤ 5Y,  0 ≤ wᵢ ≤ 50%
Margin  = mean(Ȳ·w − deposit_rate)
```
The standard deviation does not depend on a constant, so the margin is computed after optimisation rather than estimated.

| Item | Value |
|---|---|
| Weights | 3M 25.2%, 6M 8.7%, 1Y 16.1%, 5Y 50.0% |
| Average tenor | 2.77 years |
| Margin | 3.28% |
| Tracking error | 0.16% (deposit rate std: 0.16%) |
| Correlation with deposit rate | 0.77 |
| Sample | 91 months (the 5Y book needs 60 months of history) |

The portfolio follows the direction of the deposit rate, but its tracking error is as large as the volatility of the deposit rate itself. A fully invested portfolio passes on more of each market move than the deposit rate does (β ≈ 0.30), so the weights are an indication of the investment tenor, not a precise replication.

<p align="center">
<img width="1380" alt="สอนการพัฒนาแบบจำลอง Non-Maturity Deposit Models (NMD Models) ตั้งแต่ต้นจนจบ" src="images/05_replicating_portfolio.png" />
</p>

**Output:** `runoff_model.pkl` (base and stressed runoff profiles, core balance, balance profile, IRRBB buckets), `yield_curve.pkl`

### 6. Economic Theory
**Purpose:** Measure the present value of the bank's future NMD spread income, and quantify its sensitivity to interest rate shocks.

**Cash Flow Definition:** The bank earns the market rate on the funds and pays the deposit rate to clients. Rates are annual and cash flows monthly, hence the division by 12.
```
CF_t = D_t × (r_t − d_t) / 12
```
**Four jointly simulated drivers (1,000 paths × 60 months), shocks correlated through the Cholesky factor of historical residuals:**
| Driver | Model | Key Feature |
|---|---|---|
| `r_t` | AR(1) on levels | Mean reverts to μ = 4.84% (φ = 0.84); a shock moves both r₀ and μ, a persistent parallel shift |
| `d_t` | Threshold model from NB04 | `d_t = d_{t−1} + λ_t·(β·r_t − g − d_{t−1})`, λ⁺ = 0.174 when rates rise, λ⁻ = 0.519 when they fall |
| `D_t` | Log-linear balance | Falls when opportunity cost (r − d) rises (λ = −0.18, not significant: SE 0.26) or CDS > 100 bps (θ = −1.5%), with Q1 outflow / Q4 inflow seasonality |
| `CDS_t` | Log AR(1) | Always positive, mean reverts |

**EVE Calculation:**
```
EVE = mean(Σ CF_t / (1 + r₀/12)^t) over 1,000 paths
```

**EVE Sensitivity Results:**
| Scenario | EVE (MB) | P5 – P95 (MB) | ΔEVE (MB) |
|---|---|---|---|
| Base | 915 | 787 – 1,051 | — |
| +200bps | 1,111 | 972 – 1,254 | +196 (+21.4%) |
| −200bps | 656 | 540 – 781 | −259 (−28.3%) |

Under a rate shock the market rate moves in full while the deposit rate follows only by the pass-through (β × 200 bps ≈ 60 bps). The spread widens when rates rise and narrows when they fall, so NMD is a natural hedge against rising rates and the bank is exposed to **falling** rates. Part of the gain from higher rates is given back because the wider spread pulls balances out.

**Limitations:**
- The spread assumes that the funds earn the current market rate. Funds locked into fixed-rate assets earn the higher rate only as those assets roll over (see Structural Hedge).
- The volume response to the spread (λ) has a large standard error, because month-to-month noise in the balance is far larger than the effect of the spread. Moving λ by one standard error (with the average growth rate held constant) puts ΔEVE between +89 and +319 MB for +200 bps and between −327 and −179 MB for −200 bps: the direction is robust, the size is indicative.
- EVE covers the whole balance including new business and stops at 60 months.

<p align="center">
<img width="1390" alt="สอนการพัฒนาแบบจำลอง Non-Maturity Deposit Models (NMD Models) ตั้งแต่ต้นจนจบ" src="images/06_economic_theory.png" />
</p>

**Output:** `dynamics_model.pkl`

### 7. NMD Floor
**Purpose:** Value the floor embedded in the client deposit rate. When market rates fall far enough, the bank cannot cut the deposit rate below a minimum, and the difference is an extra funding cost.

**Method — Bachelier floorlets on the NB06 rate process:**
```
Extra cost_t = D_t × max(k − (β·r_t − g), 0) / 12
             = D_t × β × max(K − r_t, 0) / 12,      K = (k + g) / β
```
- `k` = 0.10% is the minimum deposit rate, the same as in NB06. Because the deposit rate follows the market only partly, this corresponds to a market rate of `K` = **2.01%**.
- `r_t` is normal with the mean and standard deviation of the AR(1) process. Mean reversion keeps the uncertainty at about 0.7% instead of growing with time.
- The depositor holds the option, so its value is a **cost to the bank**.

**Results:**
| Market rate shift | Market rate | Cost of the floor | Delta per +1 bp |
|---|---|---|---|
| Current | 4.55% | 0.0 MB | 0.000 MB |
| −100 bps | 3.55% | 0.03 MB | −0.001 MB |
| −200 bps | 2.55% | 1.3 MB | −0.041 MB |
| −300 bps | 1.55% | 13.7 MB | −0.228 MB |

The floor is irrelevant at today's rates, 254 bps above the strike, and becomes expensive quickly once the market rate approaches 2%. The simulated deposit rates in NB06 already respect this minimum, so the cost explains part of that ΔEVE and must not be added to it.

<p align="center">
<img width="1390" alt="สอนการพัฒนาแบบจำลอง Non-Maturity Deposit Models (NMD Models) ตั้งแต่ต้นจนจบ" src="images/07_nmd_floor.png" />
</p>

**Output:** `floor_model.pkl`

### 8. Structural Hedge - Caterpillar
**Purpose:** Invest the core deposit in a rolling set of fixed-rate tranches whose average maturity matches the deposit.

**The problem — maturity drift:** A single 7Y bond shortens every year while the deposit keeps its life. **The caterpillar** splits the core balance into as many equal tranches as the tenor has years; one tranche matures every year and is reinvested at the full tenor, so the average stays constant:
```
average maturity = (T + 1) / 2
choose the longest T with average maturity ≤ WAL of the core deposit
NII = Core × (average yield of the tranches on their investment dates − deposit rate)
```
Assets that outlast the deposit would have to be refinanced at an unknown rate, so the hedge is kept at or below the WAL.

**Selection (WAL = 4.18 years):**
| Tenor / tranches | Average maturity | Gap to WAL | Yield | Net NII |
|---|---|---|---|---|
| 5Y / 5 | 3.0Y | −1.18Y | 4.69% | 119.6 MB |
| 6Y / 6 | 3.5Y | −0.68Y | 4.79% | 122.9 MB |
| **7Y / 7** | **4.0Y** | **−0.18Y** | **4.93%** | **126.9 MB** |
| 8Y / 8 | 4.5Y | +0.32Y | 5.04% | Longer than the deposit |

**Hedge effect (change in economic value of the core deposit):**
| Runoff | Shock | Unhedged | Hedged |
|---|---|---|---|
| Base | +200 bps | +195 MB | +11 MB |
| Base | −200 bps | −214 MB | −11 MB |
| Macro stress | +200 bps | +163 MB | −21 MB |
| Macro stress | −200 bps | −178 MB | +25 MB |

Holding the core deposit in overnight assets leaves the bank exposed to falling rates; the caterpillar removes about 95% of that exposure. Under the macro stress the deposit shortens to 3.43 years and the hedge becomes 0.57 years too long, so the remaining exposure turns towards rising rates.

**NII sensitivity:** One of 7 tranches rolls each year, so a +200 bps shock adds 8.6 MB to annual NII in year 1 and 60.5 MB once all tranches have rolled.

<p align="center">
<img width="1390" alt="สอนการพัฒนาแบบจำลอง Non-Maturity Deposit Models (NMD Models) ตั้งแต่ต้นจนจบ" src="images/08_structural_hedge.png" />
</p>

**Output:** `hedge_model.pkl`

### 9. Wealth Allocation Model
**Purpose:** Decide how to invest the whole deposit balance of 5,040 MB: the highest net interest income that the liquidity, funding and interest rate risk constraints allow.

**Method — Linear programming:**
```
Maximise   Σ xᵢ·yᵢ − D·d
s.t.       Σ xᵢ = D                              (balance sheet)
           x_caterpillar ≤ Core                  (only core funds long assets)
           x_liquidity ≥ 30-day outflow          (LCR ≥ 100%)
           ΔEVE = Δassets − Δdeposit ≥ −2% × D   (every rate scenario)
```

**Optimal allocation:**
| Strategy | Amount | Share | Yield | Net NII |
|---|---|---|---|---|
| Caterpillar 7Y | 3,025 MB | 60.0% | 4.93% | 126.9 MB |
| Floating 6M | 1,322 MB | 26.2% | 3.15% | 32.0 MB |
| Liquidity 3M | 693 MB | 13.7% | 2.44% | 11.8 MB |
| **Total** | **5,040 MB** | **100%** | | **170.8 MB** |

The core balance and the LCR set the solution; the EVE limit is not reached. LCR = 100% (liquid assets are held at the minimum, a bank would keep a buffer) and NSFR = 118% (the caterpillar is treated as loans with an 85% funding requirement).

**What the hedge does to income and risk:**
| Caterpillar as % of core | Net NII | Worst ΔEVE |
|---|---|---|
| 0% | 117 MB | −168 MB (Parallel down) |
| 50% | 144 MB | −81 MB (Parallel down) |
| 100% | 171 MB | −19 MB (Short rate up) |

A larger hedge lowers the risk because it offsets the long life of the core deposit, and raises income because the yield curve slopes upwards.

<p align="center">
<img width="1390" alt="สอนการพัฒนาแบบจำลอง Non-Maturity Deposit Models (NMD Models) ตั้งแต่ต้นจนจบ" src="images/09_wealth_allocation.png" />
</p>

**Output:** `allocation_model.pkl`

### 10. IRRBB Reporting
**Purpose:** Bring all components together into one IRRBB report. Every figure is loaded from the upstream models.

**Change in EVE:** Assets and deposits on book today, run off without new business, under the six scenarios of the IRRBB standard. The standard has no shock sizes for THB; the USD sizes of the original calibration (200 / 300 / 150 bps) are used as an illustration.

| Scenario | Base runoff | Stressed runoff |
|---|---|---|
| Parallel up | −5 MB | −37 MB |
| Parallel down | +5 MB | +41 MB |
| Steepener | +18 MB | +2 MB |
| Flattener | −18 MB | −10 MB |
| Short rate up | −19 MB | −25 MB |
| Short rate down | +19 MB | +25 MB |

The worst loss is 19 MB (0.4% of deposits). If deposits run off as in the macro stress of NB02, the hedge is too long and the worst loss rises to 37 MB when rates rise.

**Change in NII (constant balance sheet):**
| Shock | Year 1 | Year 2 | Year 3 |
|---|---|---|---|
| +200 bps | +13 MB | +20 MB | +28 MB |
| −200 bps | −6 MB | −19 MB | −27 MB |

Falling rates reduce income more every year as the caterpillar tranches roll into lower yields, while the deposit rate has little room to fall.

**Repricing gap:** Non-core deposits reprice overnight and are invested in assets of 3 to 6 months, so the cumulative gap is negative in the first six months. It turns positive afterwards and closes at zero, because assets and deposits have the same total.

**Reference values, not added to ΔEVE:** the franchise value of NB06 (915 MB; +196 / −259 MB for ±200 bps), which includes new business, and the floor cost of NB07 (1.3 MB at −200 bps), which is already part of the franchise value change.

<p align="center">
<img width="1390" alt="สอนการพัฒนาแบบจำลอง Non-Maturity Deposit Models (NMD Models) ตั้งแต่ต้นจนจบ" src="images/10_irrbb_integration.png" />
</p>

## License
MIT · Built for learning purposes
