# Hotel Booking Cancellation: Risk Prediction and Decision Support

[![tests](https://github.com/shuaixia117/Hotel-Cancellation/actions/workflows/tests.yml/badge.svg)](https://github.com/shuaixia117/Hotel-Cancellation/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)

An interpretable model that estimates, **at booking time**, how likely a hotel reservation is to be canceled. It is evaluated out of time on later bookings, and its probabilities feed risk tiers and a transparent, assumption-based rule for deciding which guests to contact.

| | |
|---|---|
| **Data** | 119,390 bookings at two Portuguese hotels, arrivals July 2015 – August 2017 |
| **Primary model** | Logistic regression on booking-time features, selected on a separate validation period |
| **Test set** | 25,109 bookings made January – August 2017 (Non Refund excluded), evaluated once |
| **Discrimination** | ROC-AUC **0.733** (95% CI 0.723–0.743), vs 0.525 for a hotel-level cancellation-rate baseline |
| **Calibration** | 27.3% predicted vs 28.3% observed cancellation rate; calibration slope 1.01 |
| **Ranking** | The 10% highest-risk bookings contain 19.4% of all cancellations (lift 1.94) |
| **Main caveat** | Only final booking records exist, so availability at booking time is a judgment for some features |

**▶ [Interactive decision simulator](https://shuaixia117.github.io/Hotel-Cancellation/simulator/)**: change the retention assumptions and see which bookings are worth contacting.

**Contents:** [Business problem](#1-business-problem) · [Data](#2-data-and-processing) · [Why logistic regression](#3-why-interpretable-logistic-regression) · [Leakage and validation](#4-leakage-control-and-temporal-validation) · [Performance](#5-predictive-performance) · [Risk factors](#6-what-is-associated-with-cancellation-risk) · [Decision support](#7-decision-support) · [Limitations](#8-limitations) · [Reproduction](#reproduction)

## 1. Business Problem

About one in three bookings in this data is canceled. Late cancellations leave rooms empty when it is too late to resell them and make demand hard to plan. A per-booking cancellation risk, available when the booking is made, lets a hotel:

- prioritize which guests to contact,
- plan inventory with expected rather than nominal bookings,
- judge whether a retention action is worth its cost.

The project answers four questions: *Which reservations are most likely to be canceled? How reliable and interpretable are the predicted probabilities? How much does the model add over simple baselines? How can the predictions support decisions?*

## 2. Data and Processing

| | |
|---|---|
| **Source** | [Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) (Kaggle), from Antonio, de Almeida & Nunes (2019), [*Data in Brief* 22, 41–49](https://doi.org/10.1016/j.dib.2018.11.126) |
| **Hotels** | City Hotel, Lisbon (66% of bookings); Resort Hotel, Algarve (34%) |
| **Records** | One row per booking, 32 fields on timing, stay, guests, channel, price, history and outcome ([data dictionary](docs/data_dictionary.md)) |
| **Files** | [`data/hotels_raw.csv`](data/hotels_raw.csv) (119,390 rows) → [`data/hotel_booking_clean.csv`](data/hotel_booking_clean.csv) (118,540 rows) |

- **Cleaning.** Nine documented rules remove 850 rows (0.71%): definition errors (missing children counts, ADR of -6.38 or 5,400), group-block placeholders (10–55 adults, all canceled, ADR 0), 0-night day-use bookings and a few extreme values. The overall cancellation rate moves only from 37.0% to 37.3%. Per-rule counts: [`results/data_cleaning_report.csv`](results/data_cleaning_report.csv); exploration: [`src/explore.py`](src/explore.py) and [figure](figures/00_raw_distributions.png).
- **Non Refund bookings** (12%) cancel 99.4% of the time and are mostly group blocks. They are scored by a rule (their training cancellation rate: 99.0% in the selection window, 99.2% in the final training window), and the logistic model covers all other bookings. A single model with `deposit_type` performed the same on validation. The segmented scheme was chosen because it keeps the interpretable model free of the group-block pattern, and a canceled Non Refund booking keeps its deposit anyway.
- **Duplicates.** 26.9% of rows exactly repeat another row, and without a booking ID they cannot be told apart from identical bookings by different guests. They are kept; removing them is a robustness check.

## 3. Why Interpretable Logistic Regression

The aim is decision support, not only ranking:

- Its probabilities can be checked for calibration and used directly in expected-value calculations.
- Its coefficients show *which* booking characteristics are associated with risk.
- Its structure is easy to audit and to explain to revenue managers.

Gradient boosting on the same booking-time information is reported as a benchmark. It was worse on the validation period (log loss 0.534 vs 0.515) but better on the test period (AUC 0.749 vs 0.733). The logistic model was kept as the primary model on the strength of its validation performance and interpretability, and that choice was not revisited after the test evaluation. The test gap shows that a more flexible model can add some discrimination, and that the ranking of the two models was not stable across periods.

## 4. Leakage Control and Temporal Validation

**Feature availability.** Each field was assessed for whether it is likely known when a booking is made ([audit table](docs/methodology.md#2-feature-availability-audit); evidence in [`results/leakage_evidence.csv`](results/leakage_evidence.csv)).

| Treatment | Fields | Evidence (cleaned data) |
|---|---|---|
| Never used | outcome fields, assigned room, parking spaces | 0% cancellation among the 7,390 bookings with parking: recorded at arrival |
| Extended sensitivity model only | special requests, booking changes, waiting-list days | can change after booking; e.g. 21.8% cancellation with any special request vs 48.0% without |
| Excluded | country | nationality is often confirmed at check-in; unknown country cancels at 12.1% vs 37.4% |

The primary model uses features **judged likely to be available at booking time**. With only final records, some residual leakage risk cannot be ruled out. In results and figures this model is labeled **`Logistic (strict)`**.

**Temporal design.** The booking date is reconstructed as arrival date minus lead time. A model used on date T can only learn from bookings whose outcome was known by T, i.e. bookings that arrived before T, since every cancellation in the data happens on or before arrival.

| Split | Bookings | Used for |
|---|---|---|
| Selection training | arrived before 2016-07-01 | fitting candidate models |
| Validation | booked from 2016-07-01, arrived before 2017-01-01 | every modeling choice |
| Final training | arrived before 2017-01-01 | refitting the chosen models |
| Test | booked from 2017-01-01 | one final evaluation |

![Temporal design](figures/01_temporal_design.png)

**Model selection.**
- A candidate term enters only if it lowers training BIC **and** validation log loss.
- Category levels and the top-10 travel agents are learned on training data only.
- The rule rejected a previous-cancellation flag. It improves in-sample fit strongly (BIC -5,058) but raises validation log loss by 0.008, because its relationship with cancellation reverses over time ([figure](figures/07_prev_cancel_drift.png)).
- **Selected terms:** `log(1 + lead time) × hotel`, market segment, customer type, agent group, prior completed stay, children, meal plan, company ID, distribution channel.

This is an out-of-time evaluation, not a replay of the hotel's historical system state. Details: [`docs/methodology.md`](docs/methodology.md).

## 5. Predictive Performance

**Evaluation population:** bookings made 2017-01-01 to 2017-08-31, excluding Non Refund (n = 25,109; 28.3% canceled). 95% CIs from 500 bootstrap replicates that resample arrival dates.

| Model | ROC-AUC | Average Precision | Log Loss | Brier |
|---|---|---|---|---|
| Overall rate baseline (training rate) | 0.500 | 0.283 | 0.596 | 0.203 |
| Hotel rate baseline (training rate per hotel) | 0.525 (0.515–0.535) | 0.293 | 0.595 | 0.203 |
| **Logistic (strict), primary** | **0.733 (0.723–0.743)** | **0.479 (0.460–0.497)** | **0.526 (0.514–0.538)** | **0.176** |
| Gradient boosting, benchmark | 0.749 (0.738–0.758) | 0.502 | 0.515 | 0.172 |
| Logistic (extended), leakage-risk sensitivity | 0.774 (0.765–0.784) | 0.579 | 0.497 | 0.162 |

![Model comparison](figures/08_model_comparison.png)

- **Against the hotel baseline:** AUC +0.209 (CI 0.198–0.219); log loss 0.069 lower (CI 0.063–0.075).
- **Extended features:** they add 0.041 AUC. Part of that information may only be recorded after booking, so this is an upper bound, not an achievable gain at booking time.
- **Calibration:** mean predicted probability 27.3% vs observed 28.3%; calibration intercept 0.05 and slope 1.01 (ideal: 0 and 1). The two lowest and three highest deciles are slightly under-predicted, most in decile 8 (41.2% predicted vs 46.6% observed). [Figure](figures/10_calibration.png).
- **Ranking (Top-K):**

  | Highest-risk share | Observed cancellation rate | Share of all cancellations | Lift | Hotel baseline lift |
  |---|---|---|---|---|
  | 5% | 55.5% | 9.8% | 1.96 | 1.03 |
  | 10% | 54.7% | 19.4% | 1.94 | 1.06 |
  | 20% | 51.8% | 36.6% | 1.83 | 1.08 |
  | 30% | 50.0% | 53.1% | 1.77 | 1.07 |

- **Subgroups:**
  - AUC is 0.78 at the Resort Hotel and 0.71 at the City Hotel.
  - Discrimination is weakest for Transient-Party customers (0.56), the Groups segment (0.59) and bookings made 0–7 days ahead (0.60).
  - The Resort Hotel is under-predicted (20.3% vs 25.5% observed) and Transient-Party bookings over-predicted (19.4% vs 13.9%).
  - Groups with fewer than 50 cancellations or non-cancellations are flagged as unstable. [Figure](figures/14_subgroup_performance.png).
- **Daily totals:** summing probabilities per arrival date gives MAE 4.4 cancellations per day vs 7.4 for a hotel-rate × booking-count baseline. The baseline already correlates 0.88 with actual totals through booking volume alone, so the error reduction is the relevant comparison. This groups the test bookings after the fact; it is not a forecast made in advance. [Figure](figures/15_daily_cancellations.png).
- **Coverage of the test set:** the source data ends at arrival date 2017-08-31, so test lead times reach at most 241 days (median 38; 4.7% above 180 days), against up to 709 days in final training (median 51; 14.9% above 180 days). Performance on long-lead bookings is not established.

## 6. What Is Associated with Cancellation Risk

Conditional odds ratios (OR) from the primary model, with the other variables held fixed: associations, not causal effects. A coefficient is called robust only if it keeps its sign and moves by at most 0.2 on the log-odds scale when exact duplicates are removed ([`results/dedup_coefficients.csv`](results/dedup_coefficients.csv)).

| Robust finding | Odds ratio |
|---|---|
| Longer lead time → higher odds | 1.39 per unit of log(1 + days), City Hotel |
| Resort vs City Hotel, depending on lead time | 0.38 at 0 days, 0.53 at 30 days, 0.64 at 180 days |
| Earlier completed stay | 0.36 |
| Contract customers (vs Transient) | 0.63 |
| Direct distribution channel (vs TA/TO) | 0.60 |
| Agent 240 (vs no agent) | 2.2 |
| Corporate segment (vs Online TA, given channel and customer type) | 2.3 |
| Children or babies in the party | 1.14 |

**Not robust**, so not read as business insights although predictive in this sample: company ID (OR 0.31), full board (OR 2.7), the Groups segment, Transient-Party customers, and half of the individual agents (6, 7, 8, 9, 28).

![Hotel x lead time](figures/12_hotel_lead_interaction.png)

## 7. Decision Support

**Risk tiers.** Cut points at the 50th and 80th percentiles of predicted risk in the training data, applied unchanged to the test bookings:

| Tier | Share of test bookings | Mean predicted probability | Observed cancellation rate | Share of cancellations |
|---|---|---|---|---|
| Low | 46.7% | 12.8% | 13.0% | 21.4% |
| Medium | 29.5% | 33.3% | 34.0% | 35.4% |
| High | 23.8% | 48.3% | 51.2% | 43.1% |

**Retention economics (ILLUSTRATIVE).** The data contains no retention experiments. The parameters are assumptions, not estimates, and no result below is realized profit. For a booking with predicted cancellation probability *p* and room revenue *V* (ADR × nights), the expected incremental profit of one contact is

> **E[profit] = *p* × *e* × (1 − *r*) × *m* × *V* − *c***

| Assumed parameter | Conservative | Base | Optimistic |
|---|---|---|---|
| *c* — cost per contact (ADR currency units) | 10 | 5 | 3 |
| *e* — share of would-be cancellations prevented | 10% | 20% | 30% |
| *m* — contribution margin as a share of room revenue | 30% | 40% | 50% |
| *r* — probability the room would have been resold anyway | 60% | 40% | 20% |

Expected (ex-ante) values, Base scenario, contacting the 20% of test bookings with the highest predicted risk (5,022 bookings):

| Expected prevented cancellations | Intervention cost | Expected incremental contribution | **Expected net benefit** | Break-even effectiveness |
|---|---|---|---|---|
| 495 | 25,110 | 72,908 | **47,798** | 6.9% |

- **Scenarios:** the same 20% yields -31,993 in the Conservative case (break-even effectiveness 27.6%) and 167,205 in the Optimistic case. The decision depends more on the assumed effectiveness and replacement probability than on the model: at *r* = 80% the Base case is roughly break-even ([sensitivity](results/business_sensitivity.csv)).
- **Ranking by expected value:** with *e*, *r*, *m* and *c* equal for every booking, ranking by *p* × *V* is ranking by expected profit; at 20% coverage it yields 69,897.
- **Decision rule:** *contact a booking if its expected profit is positive.* It maximizes expected net benefit, has no tuning parameter and uses no test outcomes. Under Base assumptions it selects 28.8% of validation bookings and 45.5% of test bookings, with an expected net benefit of 85,749 on the test bookings ([`results/business_policy.csv`](results/business_policy.csv)).
- **Retrospective check:** with the observed test labels in place of *p* (same assumptions), the Base top-20% case gives an outcome-conditioned value of 55,955 vs 12,340 for a random selection of the same size. This confirms the ranking; it does not show that contacts would prevent cancellations.

![Net benefit vs coverage](figures/16_net_benefit_vs_coverage.png)

**Try it yourself:** the [interactive decision simulator](https://shuaixia117.github.io/Hotel-Cancellation/simulator/) recomputes these numbers in the browser for any choice of *c*, *e*, *m* and *r*. It uses the same predicted probabilities and rankings as `src/business.py`; `tests/test_simulator.py` checks that both give identical results.

Not modeled: displacement of other bookings, capacity and overbooking, behavioral changes caused by contacts, revenue kept from deposits. Non Refund bookings are excluded from the simulation. Details: [`docs/methodology.md`](docs/methodology.md#8-business-simulation).

## 8. Limitations

Full list: [`docs/limitations.md`](docs/limitations.md).

- **Scope:** two hotels, 2015–2017; results may not transfer to other hotels or later years.
- **Feature availability:** only final booking records exist and the booking date is reconstructed, so availability at booking time is a judgment for some features; the test set covers lead times up to 241 days.
- **Dependence:** no booking ID; duplicates and group bookings make rows dependent. Some coefficients are not robust, and the bootstrap CIs, which only account for same-day dependence, are likely somewhat narrow.
- **Validation design:** one validation period, with a different season mix from the test period.
- **Interpretation:** coefficients are associations, not causal effects; intervention effects are assumptions, not observations.

## Reproduction

Requires Python 3.11 or newer (CI tests 3.11, 3.12 and 3.13). The data is included in [`data/`](data).

```bash
git clone https://github.com/shuaixia117/Hotel-Cancellation.git
```

```bash
cd Hotel-Cancellation
```

```bash
pip install -r requirements-dev.txt
```

```bash
pip install -e . --no-deps
```

Run the full pipeline. It takes about 1.5 minutes, regenerates every file in `results/` and `figures/`, and works from any directory after installation:

```bash
python -m src.run_pipeline
```

Quicker run with fewer bootstrap replicates:

```bash
python -m src.run_pipeline --n-boot 50
```

Tests and linter:

```bash
pytest
```

```bash
ruff check src tests
```

Print the raw-data checks behind the cleaning and leakage decisions:

```bash
python -m src.explore
```

Business assumptions, split dates, feature sets and the bootstrap size live in [`src/config.py`](src/config.py).

## Repository Structure

```
Hotel-Cancellation/
├── .github/workflows/tests.yml   # CI: lint, unit tests, pipeline smoke test
├── data/                         # raw and cleaned CSV
├── docs/                         # methodology, data dictionary, limitations
│   └── simulator/                # interactive decision simulator (GitHub Pages)
├── figures/                      # all figures (generated)
├── results/                      # all result tables (generated)
├── src/
│   ├── config.py                 # paths, split dates, feature sets, scenarios
│   ├── clean.py                  # cleaning rules and cleaning report
│   ├── explore.py                # raw-data checks, leakage evidence, raw-distribution figure
│   ├── features.py               # derived features, temporal splits, training-only encoder
│   ├── model.py                  # logistic selection, baselines, boosting, interaction effects
│   ├── evaluate.py               # metrics, bootstrap, calibration, Top-K, subgroups, daily totals
│   ├── business.py               # risk tiers, expected-value decisions, scenarios
│   ├── visualize.py              # figures
│   └── run_pipeline.py           # single entry point
├── tests/                        # pytest suite
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```
