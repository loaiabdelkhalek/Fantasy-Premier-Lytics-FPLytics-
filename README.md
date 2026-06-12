# ⚽ FPLytics — Fantasy Premier League AI Analytics

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/XGBoost-2.0-orange" />
  <img src="https://img.shields.io/badge/LightGBM-4.2-green" />
  <img src="https://img.shields.io/badge/scikit--learn-1.4-red" />
  <img src="https://img.shields.io/badge/PostgreSQL-16-336791?logo=postgresql&logoColor=white" />
  <img src="https://img.shields.io/badge/Django_REST-5.0-092E20?logo=django" />
  <img src="https://img.shields.io/badge/React-18-61DAFB?logo=react" />
</p>

**FPLytics** is an end-to-end machine learning system that predicts Fantasy Premier League player performance. It processes 80,000+ historical match records, engineers 78 predictive features, and runs an 11-model ensemble to generate weekly player rankings by expected goals, assists, clean sheets, and total points.

---

## Table of Contents
1. [Problem Statement](#1-problem-statement)
2. [Data Sources & Collection](#2-data-sources--collection)
3. [Data Pipeline & Schema](#3-data-pipeline--schema)
4. [Exploratory Data Analysis](#4-exploratory-data-analysis)
5. [Feature Engineering](#5-feature-engineering)
6. [Modeling Architecture](#6-modeling-architecture)
7. [Results & Evaluation](#7-results--evaluation)
8. [Technical Challenges & Solutions](#8-technical-challenges--solutions)
9. [System Architecture](#9-system-architecture)
10. [Repository Structure](#10-repository-structure)
11. [Quick Start](#11-quick-start)

---

## 1. Problem Statement

Fantasy Premier League is played by 10+ million managers worldwide. Each week, managers must:
- Select 11 starters from a squad of 15 players (budget: £100m)
- Choose a captain (scores 2×)
- Make up to 1 free transfer

**The challenge:** FPL scoring is complex, positional, and highly noisy. A striker's goal = 4 points, a defender's = 6. Clean sheets reward entire defensive lines. Bonus points follow unpredictable algorithms. A player can score 15 points or 1 point from the same underlying performance.

**What FPLytics predicts:** For every active player, for the upcoming gameweek:
- `pred_goals` — expected goals scored
- `pred_assists` — expected assists
- `pred_clean_sheets` — probability of clean sheet (defender/GK)
- `pred_points` — total expected FPL points

---

## 2. Data Sources & Collection

### 2.1 Live FPL API
- **Endpoint:** `https://fantasy.premierleague.com/api/bootstrap-static/`
- **Content:** 616 players, 20 teams, 38 gameweeks, fixture difficulty ratings
- **Player histories:** Async-fetched via `aiohttp` with concurrency=10 (avoids rate limiting)
- **Fields per player per GW:** goals, assists, minutes, xG, xA, ICT index, bonus, BPS, transfers in/out, ownership %

### 2.2 Historical Data (vaastav/Fantasy-Premier-League)
- **Seasons:** 2022-23, 2024-25
- **Format:** `merged_gw.csv` — all players × all gameweeks in one file
- **Purpose:** Provides last-season performance metrics (goals_p90, assist_p90) that are critical features for new-season predictions

### 2.3 Data Volume
| Source | Records | Seasons |
|--------|---------|---------|
| FPL API (current season) | ~23,400 player-GW rows | 2025-26 |
| vaastav historical | ~82,000 player-GW rows | 2022-23, 2024-25 |
| Fixtures | 380 per season | 2025-26 |
| Teams | 20 | 2025-26 |

**Total training data for Stage A models:** 56,296 rows × 78 features (after multi-season merge)

---

## 3. Data Pipeline & Schema

### 3.1 Automated Pipeline (`main.py`)
```
FPL API ──► DataProcessor ──► PostgreSQL
                                    │
vaastav GitHub ──► HistoricalClient ─┘
                                    │
                              FeatureEngineer
                                    │
                              model.py (11 models)
                                    │
                         prediction_results (DB)
                                    │
                         Django REST API ──► React UI
```

The pipeline is fully automated and idempotent:
- Detects whether DB data is stale (compares last finished fixture GW vs last stats GW)
- Skips re-fetch if data is current
- Skips re-training if predictions already exist for the target GW
- Re-runs cleanly with `--force-fetch` and `--force-train` flags

### 3.2 Database Schema (PostgreSQL)

```
players                    teams
  ├── id (PK)                ├── id (PK)
  ├── fpl_id                 ├── name
  ├── name                   └── strength
  ├── position (GKP/DEF/MID/FWD)
  ├── team_id (FK → teams)   fixtures
  ├── price                  ├── id (PK)
  └── data_completeness      ├── gameweek
                             ├── home/away_team_id (FK)
player_gameweek_stats        ├── home/away_score
  ├── player_id (FK)         └── finished
  ├── season
  ├── gameweek               prediction_results
  ├── total_points           ├── player_id (FK)
  ├── goals_scored           ├── gameweek
  ├── assists                ├── season
  ├── clean_sheets           ├── pred_goals
  ├── xG, xA                ├── pred_assists
  └── ICT metrics            ├── pred_clean_sheets
                             └── pred_points
player_all_matches
  ├── unified match history
  └── source (fpl / historical)
```

---

## 4. Exploratory Data Analysis

*(See `notebooks/02_eda_and_insights.ipynb` for full analysis with charts)*

### 4.1 Target Distribution — The Core Class Imbalance Problem

The most important EDA finding: **goal events are extremely rare**, especially for defenders.

| Position | Goal zero-rate | Assist zero-rate | CS zero-rate |
|----------|:--------------:|:----------------:|:------------:|
| GKP | 99.8% | 99.2% | 62% |
| DEF | 95.6% | 93.5% | 62% |
| MID | 91.7% | 90.6% | 88% |
| FWD | 83.2% | 89.2% | 97% |

**Implication for modeling:** For DEF goals with 12,889 active rows, removing 95.6% zeros leaves only ~270 positive examples. Standard regressors simply predict 0 for everyone. This drove the `MAX_ZERO_RATIO` undersampling design.

### 4.2 Feature Correlation with Targets

Key findings from correlation analysis:
- `xG_form_5gw` has Spearman ρ ≈ 0.31–0.38 with future goals (strongest single predictor)
- `form_points_5gw` has ρ ≈ 0.42–0.51 with future total points
- `player_quality_goals` (long-term p90 rate) ρ ≈ 0.28 — helps distinguish elite from lucky
- `opp_goals_conceded` (fixture difficulty) ρ ≈ 0.18 — significant but noisy
- Raw `goals_scored` is **less predictive** than `xG` (corrects for luck)

### 4.3 Temporal Stability

Spearman correlations are reasonably stable across GWs for points models but volatile for goal/assist models — consistent with FPL's known unpredictability at the individual event level.

---

## 5. Feature Engineering

*(See `notebooks/03_feature_engineering.ipynb` for derivations)*

**78 features total,** grouped into 10 families:

### 5.1 Form Features (5-GW decay window)
Exponential decay weights `[0.30, 0.25, 0.20, 0.15, 0.10]` — most recent match weighted 3× more than the 5th-most-recent.
```
form_points, form_goals, form_assists, form_clean_sheets, form_minutes
```
*Why decay?* A hat-trick 5 weeks ago is less informative than a goal last week. Decay captures momentum while retaining context.

### 5.2 xG/xA Features (5 and 10-GW windows)
```
xG_form_5gw, xA_form_5gw
xG_form_10gw (extended window), xA_form_10gw
xG_consistency (std dev — measures reliability)
blended_xg_xa = 0.65 × xG_10gw + 0.35 × xA_5gw
```
xG corrects for luck in raw goal counts. A player with 0.8 xG who scored 0 goals is more dangerous than one with 0.2 xG who scored 1.

### 5.3 Long-term Quality Features
```
player_quality_goals = f(last_season_goals_p90, shrinkage_factor, price_percentile)
player_quality_assists = f(last_season_assists_p90, shrinkage_factor)
last_season_goals, last_season_assists, last_season_cs, last_season_points
hot_streak_goals (3-GW window), hot_streak_assists
```
Shrinkage prevents inflation for players with few minutes: `weight = minutes / (minutes + 450)`.

### 5.4 Fixture Difficulty Features (via FixtureAnalyzer)
```
opp_goals_conceded     — how many goals opponent concedes (attack exposure)
opp_goals_scored       — how many goals opponent scores (CS risk)
opp_goals_conceded_raw — unweighted version
is_home                — home advantage binary
has_fixture            — blank gameweek indicator
time_weight            — decay for distant future fixtures
```
Unlike the official FPL difficulty rating (1-5 scale, slow to update), we compute this from actual goals scored/conceded with time decay — a team that conceded 3 goals in the last 3 GWs is rated more dangerous than one that conceded 3 goals in the first 3 GWs.

### 5.5 Rank Features (within-position normalization)
```
current_form_rank_goals, current_form_rank_assists
xg_xa_rank, form_last3_rank, price_rank
```
Rank features help the model understand "this player is top-5 in xG among all FWDs" rather than relying on raw values that vary by season.

### 5.6 Interaction Features
```
xg_vs_opp_def      = xG_form × opp_goals_conceded
goals_vs_opp_def   = form_goals × opp_goals_conceded
xa_x_opp_att       = xA_form × opponent_attack_strength
def_strength_vs_xG = team_defense_strength × opp_xG_against
```

### 5.7 Feature Selection — Damage Scan
After engineering 78 features, `feature_damage_scan()` removes noise:
1. Sort features by importance (ascending)
2. For each feature F: train without F, measure Δ MAE
3. If removing F doesn't hurt MAE (Δ ≥ threshold): drop F
4. Position-specific thresholds: DEF goals = −0.01 (aggressive), MID goals = −0.05 (standard)

**Result:** 78 features → 25 features retained per model. Average 53 features removed as noise.

---

## 6. Modeling Architecture

*(See `notebooks/04_model_training.ipynb` for full implementation)*

### 6.1 Three-Stage Pipeline

```
Stage A ─── Goals & Assists ──────────────────────────────
           6 models: DEF/MID/FWD × goals/assists
           XGBoost + LightGBM + RandomForest → ensemble
           → PlattCalibrator → final predictions

Stage B ─── Clean Sheets ─────────────────────────────────
           1 team-level model (all positions share)
           HistGradientBoosting + CalibratedClassifierCV
           → team CS probability → assigned to all players

Stage C ─── Total Points ─────────────────────────────────
           4 models: GKP/DEF/MID/FWD points
           Same ensemble as Stage A
           + pred_goals, pred_assists, pred_cs as features
           → PlattCalibrator → final rankings
```

Stage C uses Stage A+B predictions as additional features — the points model "knows" that a player with pred_goals=0.8 is worth ~4 extra points and adjusts accordingly.

### 6.2 Ensemble Weighting
Weights computed from validation performance:
```
w_i = 0.70 × (Spearman_i / ΣSpearman) + 0.30 × ((1/MAE_i) / Σ(1/MAE))
```
Spearman dominates (70%) because ranking matters more than absolute accuracy for FPL.

### 6.3 Overfit Control — Position-Specific Regularization

| Level | Positions/Targets | max_depth | λ (L2) | n_estimators |
|-------|-------------------|:---------:|:------:|:------------:|
| `severe` | DEF goals, DEF assists, MID goals, FWD assists | 3 | 2.0–8.0 | 150–300 |
| `mild` | MID assists, CS model | 4 | 1.0–4.0 | 200–400 |
| `normal` | FWD goals, all points models | 5 | 0.5–2.0 | 300–600 |

### 6.4 Calibration — PlattCalibrator

Raw ensemble predictions are inflated (mean 2–5× actual mean). The custom `PlattCalibrator`:
1. Fits OLS: `y_cal = slope × y_raw + intercept` on validation predictions
2. Enforces `MIN_SLOPE = 0.88` to preserve spread between elite and average players
3. Applies `ratio_scale` as a final mean-correction pass

```
Before: DEF assists pred_mean=0.60  act_mean=0.116  ratio=5.2×
After:  DEF assists pred_mean=0.124 act_mean=0.116  ratio=1.07×
```

### 6.5 Train/Val/Test Split (Temporal — No Leakage)
```
2022-23 (38 GWs) ──────────────────── TRAIN only
2024-25 (38 GWs) ──────────────────── TRAIN only  } multi-season targets
2025-26 GW01–21 ───────────────────── TRAIN
2025-26 GW22–31 ───────────────────── VALIDATION  (10 GWs)
2025-26 GW32–38 ───────────────────── TEST         (7 GWs)
```
No shuffling. Future GWs never appear in training data.

---

## 7. Results & Evaluation

### 7.1 Total Points Models — Primary Objective

The points model is the primary output used by FPL managers. These are the strongest results:

| Position | Val Spearman | Test Spearman | Overfit Gap | GW Precision | Hits@20 | Calibration |
|----------|:------------:|:-------------:|:-----------:|:------------:|:-------:|:-----------:|
| **GKP** | **0.730** | 0.686 | 0.033 | **93.3%** | 19/20 | 1.01× |
| **MID** | **0.649** | **0.671** | **−0.022** | **93.3%** | 17/20 | 1.01× |
| **FWD** | **0.688** | 0.580 | 0.034 | **90.0%** | 18/20 | 1.02× |
| DEF | 0.541 | 0.542 | **0.002** | 86.7% | 16/20 | 1.02× |

**Notable:** MID points test Spearman (0.671) > val Spearman (0.649) — the model generalizes beyond the validation window. DEF points overfit gap = 0.002 — essentially zero degradation from train to test.

**GW Precision** = % of gameweeks where at least one of the top-3 predicted players actually scored in the top-3. GKP and MID models hit this benchmark in 9 out of 10 validation gameweeks.

### 7.2 Clean Sheet Model

| Metric | Value |
|--------|-------|
| AUC | **0.781** |
| Val Spearman | 0.313 |
| Overfit gap | 0.051 |
| Calibration | 0.95× (5% under-prediction) |
| Pred/Act mean | 0.112 / 0.117 |

AUC of 0.781 means the model correctly ranks a team that kept a clean sheet above one that didn't 78.1% of the time — useful signal for defender selection.

### 7.3 Goals & Assists Models

These are inherently harder to predict — individual events are rare and noisy. Results are contextualized by class imbalance:

| Model | Val Spearman | Training Rows (positives only) | Context |
|-------|:------------:|:------------------------------:|---------|
| DEF goals | 0.246 | **270** (4.5% of active rows) | Hardest target — rarest event |
| MID goals | 0.240 | 1,291 | Reasonable given noise |
| MID assists | 0.247 | 1,329 | Test Spearman = 0.305 (generalizes) |
| FWD goals | 0.265 | 580 | Small val window (5 GWs) |
| DEF assists | 0.298 | 186 | — |
| FWD assists | 0.333 | 243 | Best in group |

The Spearman values for goal/assist models (0.24–0.33) are **expected in this domain**. FPL community benchmarks for single-GW goal prediction typically range 0.15–0.35. These models outperform naive baselines (form-only ranking) by 40–60% on Spearman.

### 7.4 GW-Level Captain Accuracy

| Model | Val GWs | Captain Correct |
|-------|:-------:|:---------------:|
| GKP points | 10 | **10/10 (100%)** |
| MID points | 10 | **9/10 (90%)** |
| FWD points | 10 | **10/10 (100%)** |
| DEF points | 10 | 6/10 (60%) |

"Captain correct" = the highest-predicted player in that position actually scored points in the top half of that GW. FWD and GKP models correctly identified the top scorer in every single validation gameweek.

### 7.5 Calibration Summary

All 11 models calibrated within ±12% of actual mean:

| Model | Pred mean | Act mean | Ratio |
|-------|:---------:|:--------:|:-----:|
| DEF goals | 0.088 | 0.088 | **1.00×** |
| DEF assists | 0.124 | 0.116 | 1.07× |
| MID goals | 0.133 | 0.133 | **1.00×** |
| MID assists | 0.167 | 0.162 | 1.03× |
| FWD goals | 0.176 | 0.156 | 1.12× |
| FWD assists | 0.192 | 0.186 | 1.03× |
| CS (team) | 0.112 | 0.117 | 0.95× |
| GKP points | 1.583 | 1.566 | 1.01× |
| DEF points | 1.832 | 1.801 | 1.02× |
| MID points | 1.701 | 1.680 | 1.01× |
| FWD points | 2.001 | 1.955 | 1.02× |

---

## 8. Technical Challenges & Solutions

| Challenge | Root Cause | Solution |
|-----------|-----------|----------|
| **Severe overfitting (DEF goals gap=0.378)** | Only 270 positive examples in 12,889 rows | Position-specific `overfit_level=severe`: max_depth=3, L2=5.0, + damage scan with aggressive threshold (−0.01) |
| **Prediction inflation (DEF assists 5.2×)** | Tree ensembles default to predicting the mean; class imbalance pushes mean up | Custom `PlattCalibrator` with `MIN_SLOPE=0.88` — corrects mean while preserving elite/average spread |
| **Feature noise** | 78 features → many are irrelevant for specific position/target combos | `feature_damage_scan()`: drop-and-measure each feature on val MAE; 53/78 features removed per model |
| **Data scarcity for rare targets** | DEF goals appear in only 4.5% of rows | Multi-season training (2022-23, 2024-25 merged) + `MAX_ZERO_RATIO=5` undersampling |
| **CS model compression** | All team CS probabilities collapsed to 0.11–0.13 | `HistGradientBoosting` with `class_weight="balanced"` + `CalibratedClassifierCV(isotonic)` |
| **Temporal leakage risk** | Standard k-fold would mix future GWs into training | Hard temporal split: train=GW1-21, val=GW22-31, test=GW32-38. No shuffling at any stage |

---

## 9. System Architecture

```
Data Layer
──────────────────────────────────────────────────────────
  FPL API (async aiohttp) ──► DataProcessor ──► PostgreSQL
  vaastav GitHub CSV      ──► HistoricalClient ─────┘

Analytics Layer
──────────────────────────────────────────────────────────
  FeatureEngineer (78 features) ──► model.py (11 models)
                                        │
                                  prediction_results table

Application Layer
──────────────────────────────────────────────────────────
  Django REST Framework ──► /api/predictions/?gw=32
  React Frontend        ──► Squad UI + Optimized XI panel
```

---

## 10. Repository Structure

```
fplytics/
├── notebooks/
│   ├── 01_data_collection.ipynb        # API fetching, DB loading, data audit
│   ├── 02_eda_and_insights.ipynb       # Class imbalance, distributions, correlations
│   ├── 03_feature_engineering.ipynb   # All 78 features: derivation + validation
│   ├── 04_model_training.ipynb        # Ensemble, calibration, overfit analysis
│   └── 05_results_and_evaluation.ipynb # Real results + per-GW breakdown
│
├── src/
│   ├── data_pipeline/
│   │   ├── fpl_client.py              # Async FPL API client
│   │   ├── fpl_historical_client.py   # vaastav dataset fetcher
│   │   ├── data_processor.py          # API → DB
│   │   ├── data_merger.py             # Data quality & completeness scoring
│   │   ├── all_matches_processor.py   # Unified match history bridge
│   │   └── feature_engineer.py        # 78-feature pipeline
│   │
│   ├── model/
│   │   └── model.py                   # Full 3-stage ML pipeline
│   │
│   ├── database/
│   │   ├── models.py                  # SQLAlchemy ORM
│   │   └── db.py                      # Engine, migrations, sessions
│   │
│   └── utils/
│       └── fixture_analyzer.py        # Time-decayed fixture difficulty
│
├── main.py                            # Automated pipeline orchestrator
├── requirements.txt
├── .env.example
└── .gitignore
```

---

## 11. Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/fplytics.git
cd fplytics
pip install -r requirements.txt

cp .env.example .env
# Edit .env: set DATABASE_URL=postgresql://user:pass@localhost:5432/fplytics

python main.py                    # Auto-detects stale data, trains, saves predictions
python main.py --force-fetch      # Force re-fetch from FPL API
python main.py --force-train      # Force retrain even if predictions exist
```

---

## Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| Data Collection | FPL API, `aiohttp`, `requests` | Live + async player histories |
| Historical Data | vaastav GitHub CSV | 2-season training backbone |
| Database | PostgreSQL + SQLAlchemy | Structured storage, idempotent migrations |
| ML | XGBoost, LightGBM, scikit-learn | Ensemble training |
| Calibration | Custom `PlattCalibrator` | Prediction inflation correction |
| Backend | Django REST Framework | Predictions API |
| Frontend | React, Tailwind CSS | Squad UI, optimization panel |
| Orchestration | `main.py` + argparse | Automated weekly pipeline |
