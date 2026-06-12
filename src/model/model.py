"""
FPL Unified Predictions Model — v22.0
=======================================================================
v22 — الحل الجذري لـ DEF goals inflation المزمنة + باقي المشاكل:

1. DEF goals inflation x2.09 — طبقتين من التصحيح:
   أ) PlattCalibrator ratio_scale جديد:
      بعد الـ fit، نحسب mean(calibrated_val_preds)
      ratio_scale = act_mean / cal_mean
      في predict(): result × ratio_scale (لو inflation > 30%)
      هذا يصحح الـ val_pred_mean نفسه → Cal في الـ summary يتصحح
   ب) build_final_df safety net:
      بعد الـ calibration على الـ full dataset
      لو mean(preds) > val_act_mean × 1.40 → preds × scale
      يشتغل بس لـ DEF goals
      نفس الشيء في inject_predicted_components

2. FWD assists overfit_level mild → severe + MULTI_SEASON + val_start=22
3. MID goals overfit_level mild → severe
4. DEF goals إضافة لـ MULTI_SEASON + val_start=22
5. CS: l2=6→10 + max_depth=3→2 + min_samples_leaf=15

Points models — مش بنمسهم
"""

from __future__ import annotations

import logging
import warnings
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from scipy.stats import randint, uniform, loguniform
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error, mean_squared_error,
    ndcg_score as sk_ndcg_score, roc_auc_score,
)
from sklearn.model_selection import (
    TimeSeriesSplit, cross_val_score,
    RandomizedSearchCV,
)
from sklearn.ensemble import (
    HistGradientBoostingClassifier, HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s | %(levelname)-7s | %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("fpl")

try:
    from xgboost import XGBRegressor, XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    from lightgbm import LGBMRegressor, LGBMClassifier
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

log.info("Boosters | XGB=%-5s LGB=%s", HAS_XGB, HAS_LGB)


# ══════════════════════════════════════════════════════════════════════════════
# 1. CONFIGURATION
# ══════════════════════════════════════════════════════════════════════════════

CURRENT_SEASON = "2025-26"
POSITIONS      = ["GKP", "DEF", "MID", "FWD"]
TRAIN_SEASONS  = ["2022-23", "2023-24", "2024-25", "2025-26"]

# وزن كل season — القريبة أهم
SEASON_WEIGHTS = {
    "2022-23": 0.40,
    "2023-24": 0.65,
    "2024-25": 0.85,
    "2025-26": 1.00,
}

# v22: أضفنا FWD assists و DEF goals
MULTI_SEASON_TARGETS = {
    ("MID", "target_goals"),
    ("MID", "target_assists"),
    ("FWD", "target_goals"),
    ("FWD", "target_assists"),   # v22: overfit
    ("DEF", "target_goals"),     # v22: inflation
    ("TEAM", "target_clean_sheets"),
    ("GKP", "target_points"),
    ("DEF", "target_points"),
    ("MID", "target_points"),
    ("FWD", "target_points"),
}

# GW اللي يبدأ منها الـ validation
VAL_START_MAP = {
    ("DEF",  "target_goals"):        22,   # v22: multi-season
    ("DEF",  "target_assists"):      27,
    ("MID",  "target_goals"):        22,
    ("MID",  "target_assists"):      22,
    ("FWD",  "target_goals"):        27,
    ("FWD",  "target_assists"):      22,   # v22: multi-season
    ("TEAM", "target_clean_sheets"): 22,
    ("GKP",  "target_points"):       22,
    ("DEF",  "target_points"):       22,
    ("MID",  "target_points"):       22,
    ("FWD",  "target_points"):       22,
}

GW_VAL_START = 27
GW_VAL_END   = 31   # v15: قلصنا من 33 → 31 عشان GW32-33 يبقوا test
# ملاحظة: لو عندك بيانات GW30-33:
#   GW30-31 → validation (داخل GW_VAL_END)
#   GW32-33 → test      (gw > GW_VAL_END)
# كده الـ test هيبقى فيه بيانات فعلية بدل ما يبقى فاضي

# حدود البيانات
MIN_TRAIN_ROWS         = 80
MIN_VAL_ROWS           = 20
MIN_AVG_MINUTES        = 20
MIN_FILTERED_TRAIN_ROWS = 60
POINTS_MIN_AVG_MINUTES = 30
MIN_FEATURES_KEEP      = 25   # v9: خفضناه من 35 عشان نسمح لـ damage_scan بشيل أكتر

# Ensemble
ENSEMBLE_K         = 3   # v9: خفضناه من 5 — نركز على أقوى 3 موديلات بس
RAND_ITER          = 20  # RandomSearch iterations
RAND_CV            = 3

# Target names
TARGET_GOALS   = "target_goals"
TARGET_ASSISTS = "target_assists"
TARGET_CS      = "target_clean_sheets"
TARGET_POINTS  = "target_points"

# الـ columns اللي بنشيلها من الـ features
BASE_DROP = [
    "player_id", "name", "season", "match_date", "gameweek",
    "transfers_in", "transfers_out",
    "target_points", "target_goals", "target_assists",
    "target_bonus", "target_clean_sheets", "target_def_contribution", "position",
]

POINTS_BASE_DROP = BASE_DROP + [
    "residual_goals", "residual_assists", "residual_clean_sheets",
]

# FPL نقاط حسب الموضع
FPL_PTS = {
    "goal_gkp": 10, "goal_def": 6, "goal_mid": 5, "goal_fwd": 4,
    "assist_all": 3,
    "cs_gkp": 4, "cs_def": 4, "cs_mid": 1, "cs_fwd": 0,
    "appearance_90": 2, "appearance_sub": 1,
    "bonus_avg": 1,
}

# حدود أقصى للتوقعات (فقط للـ sanity check — مش للضغط)
POSITION_GOAL_CAPS   = {"DEF": 0.80, "MID": 2.00, "FWD": 2.80}
POSITION_ASSIST_CAPS = {"DEF": 1.00, "MID": 2.20, "FWD": 2.40}
POSITION_POINTS_HARD_CAPS = {
    "GKP": 20.0,
    "DEF": 22.0,
    "MID": 28.0,
    "FWD": 28.0,
}

# CS parameters
CS_FEATURE_POOL = [
    "team_cs_last5", "opp_xG_against", "team_defense_strength",
    "form10_opp_goals_scored", "form10_opp_goals_conceded",
    "inter_form_cs_x_opp_att", "form_clean_sheets",
    "def_vs_opp_attack", "cs_form_vs_opp", "def_strength_vs_xG",
    "opponent_attack_strength", "opponent_defense_strength",
    "team_defense_strength_rank", "opponent_attack_strength_rank",
    "opp_xG_against_rank", "team_cs_last5_rank", "is_home",
]

TEAM_COL = "team_id"

# Zero undersampling ratios (goals:non-goals)
# v13: خففنا MID ratios عشان inflation
#   MID goals: 10:1 → 7:1 (كان بيضغط الـ model يتوقع high values)
#   MID assists: 8:1 → 5:1
# v14: خففنا DEF goals كمان: 10:1 → 6:1
#   السبب: training data صغيرة (910 row) → الـ model بيحفظ بدل ما يتعلم
#   بيانات أكتر (بالتخفيف) = overfit أقل
MAX_ZERO_RATIO = {
    ("DEF", "target_goals"):   3,    # v15: خفضناه من 4 → 3 عشان SEVERE OVERFIT d=0.33 + inflation x2.33
    ("DEF", "target_assists"): 6,
    ("MID", "target_goals"):   5,    # v14.1: خفضناه من 7 عشان bad rank(2/20)
    ("MID", "target_assists"): 4,    # v15: خفضناه من 5 عشان mild overfit
    ("FWD", "target_goals"):   None,  # مش بنعمل undersample للـ FWD goals
    ("FWD", "target_assists"): 4,    # v15: خفضناه من 6 عشان inflation
}

# Bench/low-minutes filtering
BENCH_KEEP_RATE   = 0.15
LOW_MIN_KEEP_RATE = 0.50

# نقاط الـ damage_scan — متى نحذف feature؟
# لو حذفه بيحسّن الـ MAE بأكتر من |thresh| → احذفه
# v13: DEF goals أعنف (-0.05 بدل -0.08) عشان SEVERE OVERFIT d=0.29
HURT_THRESHOLD = {
    # v15: DEF goals أعنف جداً (-0.01) — SEVERE OVERFIT d=0.33 + inflation x2.33
    # نشيل أي feature مش مفيد بشكل واضح عشان نقلل الـ noise
    "goals":   {"DEF": -0.01, "MID": -0.05, "FWD": -0.05, "GKP": -0.05},
    # v15: FWD assists أعنف (-0.04) عشان inflation
    "assists":  {"DEF": -0.10, "MID": -0.10, "FWD": -0.04, "GKP": -0.08},
    "cs":       {"DEF": -0.05, "MID": -0.05, "FWD": -0.05, "GKP": -0.05},
    "points":   {"DEF": -0.10, "MID": -0.10, "FWD": -0.08, "GKP": -0.10},
}

# Features محمية من الـ damage_scan
PROTECTED = {
    "goals": {
        "price", "price_pct_in_pos", "avg_minutes", "started_last_match",
        "form_goals", "form_points", "player_quality_goals",
        "expected_goals_rate", "form10_blended_xg_xa",
        "hot_streak_goals", "current_form_rank_goals",
    },
    "assists": {
        "price", "price_pct_in_pos", "avg_minutes", "started_last_match",
        "form_assists", "form_points", "player_quality_assists",
        "xA_form_weighted_5", "xA_per90_last5",
        "hot_streak_assists", "current_form_rank_assists",
    },
    "cs": {
        "team_cs_last5", "opp_xG_against", "team_defense_strength",
        "form_clean_sheets", "def_vs_opp_attack",
    },
    "points": {
        "pred_goals", "pred_assists", "pred_clean_sheets",
        "price", "price_pct_in_pos", "avg_minutes",
        "form_points", "momentum_points", "started_last_match",
        "hot_streak_goals", "hot_streak_assists",
        "current_form_rank_goals", "current_form_rank_assists",
    },
}

# للـ GW metrics
GW_PREC_K      = 3
GW_NDCG_K      = 5
GW_NDCG_K_PTS = 10
GW_SCORE_MIN   = 4   # أقل عدد GWs عشان نحسب GW metrics

# Imputation columns
XGB_IMPUTE_COLS = [
    "assists_per90_last_season", "goals_per90_last_season",
    "last_season_goals", "last_season_cs", "last_season_minutes",
    "last_season_points",
]

SHRINK_MINUTES = 450.0  # للـ shrinkage estimation


# ══════════════════════════════════════════════════════════════════════════════
# 2. UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def spearman(y_true, y_pred) -> float:
    if len(y_true) < 5:
        return -1.0
    rho, _ = scipy_stats.spearmanr(y_true, y_pred)
    return float(rho) if not np.isnan(rho) else -1.0


def recall_top_k(y_true, y_pred, k=20) -> float:
    k    = min(k, len(y_pred))
    mask = np.array(y_true) >= 1
    if not mask.sum():
        return 0.0
    top_pred = set(np.argsort(-np.array(y_pred))[:k])
    return len(top_pred & set(np.where(mask)[0])) / mask.sum()


def gw_metrics(y_true, y_pred, gw_arr, k_prec=GW_PREC_K, k_ndcg=GW_NDCG_K) -> dict:
    y_true  = np.array(y_true, dtype=float)
    y_pred  = np.array(y_pred, dtype=float)
    gw_arr  = np.array(gw_arr)
    rows    = []
    for gw in sorted(np.unique(gw_arr)):
        mask = gw_arr == gw
        yt, yp = y_true[mask], y_pred[mask]
        if len(yt) < 2:
            continue
        top_k = np.argsort(-yp)[:k_prec]
        hits  = int((yt[top_k] >= 1).sum())
        ndcg_val = 0.0
        ak = min(k_ndcg, len(yt))
        if ak >= 2 and yt.max() != yt.min():
            yn = (yt - yt.min()) / (yt.max() - yt.min() + 1e-9)
            try:
                ndcg_val = float(sk_ndcg_score([yn], [yp], k=ak))
            except Exception:
                pass
        rows.append({
            "gw": int(gw), "n": len(yt),
            "n_scorers": int((yt >= 1).sum()),
            "hits": hits, "k_prec": k_prec,
            "precision": hits / k_prec,
            "ndcg": ndcg_val,
            "spearman": spearman(yt, yp) if len(yt) >= 5 else 0.0,
            "top1_correct": int(yt[np.argmax(yp)] >= 1),
        })
    if not rows:
        return {"gw_rows": [], "mean_prec": 0.0, "mean_ndcg": 0.0,
                "mean_sp": 0.0, "top1_rate": 0.0}
    df = pd.DataFrame(rows)
    return {
        "gw_rows": rows,
        "mean_prec": float(df["precision"].mean()),
        "mean_ndcg": float(df["ndcg"].mean()),
        "mean_sp":   float(df["spearman"].mean()),
        "top1_rate": float(df["top1_correct"].mean()),
    }


def _safe_col(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    return df[col].fillna(default) if col in df.columns else pd.Series(default, index=df.index)


def get_X(df: pd.DataFrame, drop_cols: list) -> pd.DataFrame:
    return df.drop(columns=drop_cols, errors="ignore")


def align_columns(X_pred: pd.DataFrame, X_ref: pd.DataFrame) -> pd.DataFrame:
    return X_pred.reindex(columns=X_ref.columns, fill_value=0)


def enforce_numeric_dtypes(df: pd.DataFrame, drop_cols: list) -> pd.DataFrame:
    drop_set = set(drop_cols)
    for col in df.columns:
        if col in drop_set:
            continue
        if df[col].dtype == object or str(df[col].dtype) == "boolean":
            try:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            except Exception:
                pass
    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    if not num_cols:
        coerced = X.apply(pd.to_numeric, errors="coerce")
        num_cols = coerced.columns[coerced.notna().any()].tolist()
    pipe = Pipeline([("imp", SimpleImputer(strategy="median"))])
    return ColumnTransformer([("num", pipe, num_cols)])


def _fit_with_weight(model, X, y, sw=None):
    try:
        model.fit(X, y, sample_weight=sw)
    except (TypeError, ValueError):
        model.fit(X, y)


# ══════════════════════════════════════════════════════════════════════════════
# 3. FEATURE ENGINEERING
# ══════════════════════════════════════════════════════════════════════════════

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = _add_rank_features(df)
    df = _add_quality_features(df)
    df = _add_interaction_features(df)
    return df


def _add_rank_features(df: pd.DataFrame) -> pd.DataFrame:
    grp = [c for c in ["season", "gameweek", "position"] if c in df.columns]
    rank_map = {
        "form_points":           "form_last3_rank",
        "form_goals":            "form_goals_rank",
        "form_assists":          "form_assists_rank",
        "xA_form_weighted_5":   "xA_rank",
        "form10_blended_xg_xa": "xg_xa_rank",
        "price":                 "price_rank",
    }
    for src, dst in rank_map.items():
        if src in df.columns and dst not in df.columns:
            df[dst] = df.groupby(grp)[src].rank(pct=True).fillna(0.5)
    if "price" in df.columns:
        df["price_pct_in_pos"] = (
            df.groupby(grp)["price"].rank(pct=True).fillna(0.5)
        )
    else:
        df["price_pct_in_pos"] = 0.5
    return df


def _add_quality_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Features بتمثل جودة اللاعب على المدى الطويل وعلى المدى القصير.
    المبدأ: نجمع الجودة التاريخية × الفورم الحالي.
    """
    gls_p90_raw = _safe_col(df, "goals_per90_last_season")
    ast_p90_raw = _safe_col(df, "assists_per90_last_season")
    ls_minutes  = _safe_col(df, "last_season_minutes", 200.0).clip(0, 3420)
    avg_mins    = _safe_col(df, "avg_minutes", 30.0).clip(0, 90)
    form_gls    = _safe_col(df, "form_goals")
    form_ast    = _safe_col(df, "form_assists")
    xg_cons     = _safe_col(df, "xG_consistency")
    f10_blend   = _safe_col(df, "form10_blended_xg_xa")
    xa_w5       = _safe_col(df, "xA_form_weighted_5")
    xa_cons     = _safe_col(df, "xA_consistency")
    price_pct   = df["price_pct_in_pos"]

    shrink  = (ls_minutes / (ls_minutes + SHRINK_MINUTES)).clip(0, 1)
    pt_frac = (avg_mins / 90.0).clip(0, 1)

    gls_p90 = gls_p90_raw * shrink
    ast_p90 = ast_p90_raw * shrink

    # جودة تاريخية — مستقرة وما بتتغيرش كتير
    df["player_quality_goals"]   = (gls_p90 * 2.5 + xg_cons * 0.5 + price_pct * 0.3).clip(0, 5)
    df["player_quality_assists"] = (ast_p90 * 2.5 + xa_w5 * 1.5 + xa_cons * 0.5 + price_pct * 0.2).clip(0, 5)

    # فورم × جودة — "هو في فورم وعنده history"
    # ده اللي بيفرق صلاح (quality=4, form=0.8) عن لاعب عادي في حظ (quality=1, form=0.8)
    df["hot_streak_goals"]   = (form_gls * 0.5 + f10_blend * 0.3 + df["player_quality_goals"] * form_gls * 0.2).clip(0, 5)
    df["hot_streak_assists"] = (form_ast * 0.5 + xa_w5 * 0.3 + df["player_quality_assists"] * form_ast * 0.2).clip(0, 5)

    # ترتيب اللاعب داخل مركزه الآن (0→1، 1 = الأفضل)
    grp = [c for c in ["season", "gameweek", "position"] if c in df.columns]
    if len(grp) >= 2:
        df["current_form_rank_goals"]   = df.groupby(grp)["hot_streak_goals"].rank(pct=True).fillna(0.5)
        df["current_form_rank_assists"] = df.groupby(grp)["hot_streak_assists"].rank(pct=True).fillna(0.5)
        if "form_points" in df.columns:
            df["current_pts_rank"] = df.groupby(grp)["form_points"].rank(pct=True).fillna(0.5)

    # expected rates مضروبة في نسبة المشاركة
    df["expected_goals_rate"]   = (gls_p90 * pt_frac).clip(0, 3)
    df["expected_assists_rate"] = (ast_p90 * pt_frac).clip(0, 2)
    df["quality_x_minutes"]     = (df["player_quality_goals"] * pt_frac).clip(0, 5)

    return df


def _add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    def _sdiv(a, bcol, shift=0.1):
        b = _safe_col(df, bcol, shift)
        return a / (b + shift)

    if "form10_blended_xg_xa" in df.columns and "opponent_defense_strength" in df.columns:
        df["xg_vs_opp_def"] = _sdiv(df["form10_blended_xg_xa"], "opponent_defense_strength")

    if "form_goals" in df.columns and "opponent_defense_strength" in df.columns:
        df["goals_vs_opp_def"] = _sdiv(df["form_goals"], "opponent_defense_strength")

    if "xA_form_weighted_5" in df.columns and "opponent_attack_strength" in df.columns:
        df["xa_x_opp_att"] = df["xA_form_weighted_5"] * df["opponent_attack_strength"]

    if "team_defense_strength" in df.columns and "opponent_attack_strength" in df.columns:
        df["def_vs_opp_attack"] = _sdiv(df["team_defense_strength"], "opponent_attack_strength")

    if "team_cs_last5" in df.columns and "opponent_attack_strength" in df.columns:
        df["cs_form_vs_opp"] = _sdiv(df["team_cs_last5"], "opponent_attack_strength")

    if "opp_xG_against" in df.columns and "team_defense_strength" in df.columns:
        df["def_strength_vs_xG"] = _sdiv(df["team_defense_strength"], "opp_xG_against")

    if "price" in df.columns and "form_points" in df.columns:
        df["form_per_price"] = _safe_col(df, "form_points") / (df["price"] + 1)

    return df


# ══════════════════════════════════════════════════════════════════════════════
# 4. PRICE REPAIR
# ══════════════════════════════════════════════════════════════════════════════

def fix_price(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    has_price = "price" in df.columns
    null_rate = df["price"].isna().mean() if has_price else 1.0
    price_std = df["price"].std()         if has_price else 0.0
    broken    = not has_price or null_rate > 0.40 or price_std < 0.01

    log.info("Price | present=%s null=%.1f%% std=%.3f broken=%s",
             has_price, null_rate * 100, price_std, broken)

    if broken:
        if not has_price:
            df["price"] = np.nan
        proxy_cols = [
            c for c in df.select_dtypes(include=["float64", "int64"]).columns
            if c not in set(BASE_DROP) | {"price", "price_pct_in_pos"}
               and df[c].notna().sum() > len(df) * 0.25
        ][:50]
        known = df["price"].notna()
        if known.sum() >= 30:
            mdl = HistGradientBoostingRegressor(
                max_iter=300, learning_rate=0.05, max_depth=4, random_state=42)
            mdl.fit(df.loc[known, proxy_cols], df.loc[known, "price"])
            miss = ~known
            if miss.sum():
                df.loc[miss, "price"] = mdl.predict(df.loc[miss, proxy_cols]).clip(3.5, 15.0)
        else:
            df["price"] = df.groupby("position")["price"].transform(lambda x: x.fillna(x.median()))

    if "price" in df.columns and df["price"].notna().sum() > 0:
        grp = [c for c in ["season", "gameweek", "position"] if c in df.columns]
        df["price_pct_in_pos"] = df.groupby(grp)["price"].rank(pct=True).fillna(0.5)

    return df


# ══════════════════════════════════════════════════════════════════════════════
# 5. IMPUTATION
# ══════════════════════════════════════════════════════════════════════════════

def impute_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    imputation بسيطة: median لكل عمود per position.
    مش محتاجين XGBoost imputer معقد — الـ median كافي.
    """
    df = df.copy()
    for col in XGB_IMPUTE_COLS:
        if col not in df.columns:
            continue
        miss = df[col].isna()
        if not miss.any():
            continue
        if "position" in df.columns:
            fill = df.groupby("position")[col].transform("median")
            df.loc[miss, col] = fill[miss]
        still = df[col].isna()
        if still.any():
            df.loc[still, col] = df[col].median()
    remaining = sum(df[c].isna().sum() for c in XGB_IMPUTE_COLS if c in df.columns)
    log.info("Imputation done | remaining_nulls=%d", remaining)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 6. DATA FILTERING
# ══════════════════════════════════════════════════════════════════════════════

def filter_active_players(df: pd.DataFrame, min_avg_minutes: float = MIN_AVG_MINUTES,
                           min_rows: int = MIN_FILTERED_TRAIN_ROWS) -> pd.DataFrame:
    if "avg_minutes" not in df.columns:
        return df
    avg_m  = df["avg_minutes"]
    started = df.get("started_last_match", pd.Series(0, index=df.index))
    f_goals = df.get("form_goals", pd.Series(0.0, index=df.index))

    bench_mask = (avg_m < 5) & (started == 0) & (f_goals <= 0.01)
    low_mask   = (avg_m >= 5) & (avg_m < min_avg_minutes) & ~bench_mask
    active     = ~bench_mask & ~low_mask

    bench_sub = (df[bench_mask].sample(
        n=max(1, int(bench_mask.sum() * BENCH_KEEP_RATE)), random_state=42, replace=False)
        if bench_mask.sum() else df[bench_mask])
    low_sub = (df[low_mask].sample(
        n=max(1, int(low_mask.sum() * LOW_MIN_KEEP_RATE)), random_state=42, replace=False)
        if low_mask.sum() else df[low_mask])

    out = (pd.concat([df[active], bench_sub, low_sub])
           .sample(frac=1, random_state=42).reset_index(drop=True))
    log.info("filter_active | before=%d active=%d bench_kept=%d low_kept=%d after=%d",
             len(df), active.sum(), len(bench_sub), len(low_sub), len(out))
    return out if len(out) >= min_rows else df


def undersample_zeros(df: pd.DataFrame, target: str, position: str = None) -> pd.DataFrame:
    zeros, nonzeros = df[df[target] == 0], df[df[target] > 0]
    if not len(zeros) or not len(nonzeros):
        return df

    # نحتفظ بالـ zeros اللي عندها high xG/xA (مهمين للموديل)
    xg_col = "form10_blended_xg_xa" if "goal" in target else "xA_form_weighted_5"
    threshold = 0.10
    if xg_col in zeros.columns:
        high_x_zeros = zeros[zeros[xg_col] > threshold]
        low_x_zeros  = zeros[zeros[xg_col] <= threshold]
    else:
        high_x_zeros = pd.DataFrame(columns=zeros.columns)
        low_x_zeros  = zeros

    ratio_val = MAX_ZERO_RATIO.get((position, target))
    if ratio_val is not None:
        n_needed = min(int(len(nonzeros) * ratio_val), len(zeros))
    else:
        n_needed = len(zeros)  # مش بنعمل undersample

    n_from_low = max(0, min(n_needed - len(high_x_zeros), len(low_x_zeros)))
    sampled_low = (low_x_zeros.sample(n=n_from_low, random_state=42)
                   if n_from_low > 0 else pd.DataFrame(columns=zeros.columns))
    kept_zeros = pd.concat([high_x_zeros, sampled_low])

    out = (pd.concat([nonzeros, kept_zeros])
           .sample(frac=1, random_state=42).reset_index(drop=True))
    log.info("undersample_zeros [%-20s] | zeros %d→%d (high_x=%d) nonzeros=%d ratio=%.1f:1 total=%d",
             target, len(zeros), len(kept_zeros), len(high_x_zeros),
             len(nonzeros), len(kept_zeros) / (len(nonzeros) + 1e-9), len(out))
    return out


# ══════════════════════════════════════════════════════════════════════════════
# 7. SAMPLE WEIGHTS
# ══════════════════════════════════════════════════════════════════════════════

def make_weights(y: np.ndarray,
                 quality: np.ndarray = None,
                 season_w: np.ndarray = None,
                 target_type: str = "goals",
                 inflation_cap: float = None) -> np.ndarray:
    """
    v15: إضافة inflation_cap لتقليل وزن الـ high-scorers في الـ cases المتضخمة.

    inflation_cap: لو مضبوط (مثلاً 2.0x)، بيقلل الـ event_boost من 3x → 1.5x
    ده بيقلل الـ inflation بدون ما يضر بالـ ranking لأن الـ quality weighting فاضل.
    بنستخدمه بس في DEF goals (d=0.33 + x2.33) و FWD assists (inflation).
    """
    y_arr = np.maximum(0.0, np.array(y, dtype=float))

    # Base: log(1 + y) → يعطي وزن أعلى للأرقام الكبيرة بدون تطرف
    w = np.log1p(y_arr * 3) + 0.5

    # boost للأحداث المهمة — مخفف في الـ inflation cases
    event_boost = 1.5 if inflation_cap is not None else 3.0   # v15: تقليل الـ boost للـ inflation cases
    elite_boost = 1.2 if inflation_cap is not None else 1.5

    if target_type == "points":
        mask_high  = y_arr >= 6.0
        mask_elite = y_arr >= 12.0
    else:
        mask_high  = y_arr >= 1.0
        mask_elite = y_arr >= 2.0   # multi-goal / multi-assist

    if mask_high.sum() > 0:
        w[mask_high] *= event_boost
    if mask_elite.sum() > 0:
        w[mask_elite] *= elite_boost

    # Quality boost أقوى: الـ elite players يأخدوا وزن أعلى بكتير
    # هذا يحسن الـ ranking بدون ما يرفع الـ predicted values
    if quality is not None:
        q   = np.array(quality, dtype=float)
        p85 = np.percentile(q, 85)
        if p85 > 1e-9:
            q_norm = np.clip(q / p85, 0.5, 3.0)   # v10: رفعنا الحد من 2.0 إلى 3.0
            w = w * (0.5 + 0.5 * q_norm)           # v10: quality أهم في الـ mix

    # Season recency
    if season_w is not None:
        w = w * np.array(season_w, dtype=float)

    w = w / (w.mean() + 1e-9)
    return w


# ══════════════════════════════════════════════════════════════════════════════
# 8. DAMAGE SCAN (Feature Selection)
# ══════════════════════════════════════════════════════════════════════════════

def feature_damage_scan(df_pos: pd.DataFrame, target: str, task: str,
                         drop_cols: list, pos: str = "MID") -> list:
    """
    v9: نفعّل الـ damage_scan على كل المراكز والـ targets.

    المنطق: نجرب نشيل كل feature ونشوف لو الـ val MAE بيتحسن.
    لو بيتحسن → الـ feature ده بيضر (noisy/overfitting).
    """
    protected = PROTECTED.get(task, set())

    thresh = HURT_THRESHOLD.get(task, {}).get(pos, -0.05)

    df_s = df_pos[df_pos["season"] == CURRENT_SEASON].dropna(subset=[target])
    df_s = filter_active_players(df_s, min_rows=MIN_FILTERED_TRAIN_ROWS)
    df_s = enforce_numeric_dtypes(df_s, drop_cols)

    gw      = df_s["gameweek"]
    mask_tr = gw < GW_VAL_START
    mask_v  = (gw >= GW_VAL_START) & (gw <= GW_VAL_END)

    if mask_tr.sum() < MIN_TRAIN_ROWS or mask_v.sum() < MIN_VAL_ROWS:
        return []

    X_all = get_X(df_s, drop_cols)
    X_all = enforce_numeric_dtypes(X_all, [])
    X_tr, X_v = X_all[mask_tr].copy(), X_all[mask_v].copy()
    y_tr, y_v = df_s[target][mask_tr].values, df_s[target][mask_v].values

    if X_tr.shape[1] < 2:
        return []

    pre = build_preprocessor(X_tr)
    pre.fit(X_tr)
    if pre.transform(X_tr).shape[1] == 0:
        return []

    # موديل سريع للـ baseline
    base_m = HistGradientBoostingRegressor(
        max_iter=150, max_depth=4, learning_rate=0.05,
        l2_regularization=0.5, random_state=42, n_iter_no_change=15)
    base_m.fit(pre.transform(X_tr), y_tr)
    base_mae = mean_absolute_error(y_v, np.maximum(0, base_m.predict(pre.transform(X_v))))

    # نرتب حسب importance — نبدأ من الأقل أهمية
    try:
        feat_importance = dict(zip(X_tr.columns, base_m.feature_importances_))
        unprotected = sorted(
            [f for f in X_tr.columns if f not in protected],
            key=lambda f: feat_importance.get(f, 0.0)
        )
    except Exception:
        unprotected = [f for f in X_tr.columns if f not in protected]

    hurt        = []
    n_numeric   = X_tr.select_dtypes(include=["int64", "float64"]).shape[1]

    for feat in unprotected:
        n_after = n_numeric - len(hurt) - 1
        if n_after < MIN_FEATURES_KEEP:
            log.info("damage_scan | stopping early — would drop below MIN_FEATURES_KEEP=%d", MIN_FEATURES_KEEP)
            break

        Xd_tr = X_tr.drop(columns=[feat])
        Xd_v  = X_v.drop(columns=[feat])
        if Xd_tr.shape[1] < 1:
            continue

        p2 = build_preprocessor(Xd_tr)
        p2.fit(Xd_tr)
        if p2.transform(Xd_tr).shape[1] == 0:
            continue

        m2 = HistGradientBoostingRegressor(
            max_iter=150, max_depth=4, learning_rate=0.05,
            l2_regularization=0.5, random_state=42, n_iter_no_change=15)
        m2.fit(p2.transform(Xd_tr), y_tr)
        delta = mean_absolute_error(y_v, np.maximum(0, m2.predict(p2.transform(Xd_v)))) - base_mae

        if delta >= thresh:  # شيله مش مضر أو مفيد
            hurt.append(feat)

    log.info("damage_scan | pos=%-4s task=%-8s thresh=%.3f base_MAE=%.4f total=%d noisy=%d kept=%d",
             pos, task, thresh, base_mae, len(X_tr.columns), len(hurt), len(X_tr.columns) - len(hurt))
    return hurt


# ══════════════════════════════════════════════════════════════════════════════
# 9. PLATT SCALING CALIBRATION
# ══════════════════════════════════════════════════════════════════════════════

class PlattCalibrator:
    """
    v11: Spread-Preserving Calibration.

    المشكلة في v10:
    - slope=0.4 مع intercept بيضغط الـ RANGE كله بنسبة 60%
    - صلاح (pred=1.2) بيبقى 0.48، لاعب عادي (pred=0.2) بيبقى 0.08
    - الفرق النسبي بيحافظ عليه، لكن الأرقام الكبيرة بتتضغط

    الحل:
    - نستخدم gentle slope (≥0.75) + additive shift لتصحيح الـ bias
    - لو الـ slope الـ OLS أقل من 0.75، نثبته عند 0.75 ونضبط الـ intercept
      عشان نصحح الـ mean بدون ما نضغط الـ range
    - النتيجة: pred_mean ≈ act_mean مع الحفاظ على الفروقات بين اللاعبين

    الفرق العملي (مثال MID goals):
      raw: صلاح=0.85، عادي=0.15، mean=0.40 (vs act=0.07)
      v10: صلاح=0.34، عادي=0.06، mean=0.16 (slope=0.4 → range انضغط 60%)
      v11: صلاح=0.64، عادي=0.11، mean=0.07 (slope=0.75 + shift → range حافظ عليه)
    """

    def __init__(self):
        self.slope     = 1.0
        self.intercept = 0.0
        self.fitted    = False

    def fit(self, pred_val: np.ndarray, y_val: np.ndarray) -> "PlattCalibrator":
        if len(pred_val) < 20:
            return self

        pred_mean = float(np.mean(pred_val))
        act_mean  = float(np.mean(y_val))

        # OLS للـ slope الطبيعي
        X = np.column_stack([pred_val, np.ones(len(pred_val))])
        try:
            result      = np.linalg.lstsq(X, y_val, rcond=None)
            slope_raw   = float(result[0][0])
            intercept_raw = float(result[0][1])
        except Exception:
            slope_raw, intercept_raw = 1.0, 0.0

        # v16: MIN_SLOPE=0.88 بيمنع الـ calibrator من تصحيح inflation كبير (x2.35)
        # slope=0.88 × pred_mean=0.30 + intercept يطلع cal=2.1 لسه
        # الحل: نسمح بـ slope أقل لو الـ inflation فوق 1.8
        # لو act_mean/pred_mean < 0.55 (يعني inflation > 1.8x) → نحطه عند 0.55
        # لو inflation عادي → نفضل 0.88 عشان نحافظ على الـ spread
        inflation_ratio = act_mean / (pred_mean + 1e-9)
        if inflation_ratio < 0.55:
            MIN_SLOPE = 0.50   # نسمح بضغط الأرقام عشان نصحح inflation x2+
        else:
            MIN_SLOPE = 0.88   # الوضع الطبيعي
        if slope_raw >= MIN_SLOPE:
            self.slope     = float(np.clip(slope_raw, MIN_SLOPE, 2.5))
            self.intercept = float(np.clip(intercept_raw, -3.0, 2.0))
        else:
            # slope محتاج يكون أقل من 0.75 عشان يصحح الـ inflation
            # بدل ما نضغط الـ range، نستخدم 0.75 + additive shift
            self.slope     = MIN_SLOPE
            # نضبط الـ intercept عشان pred_mean = act_mean
            # act_mean = slope * pred_mean + intercept
            # intercept = act_mean - slope * pred_mean
            self.intercept = act_mean - MIN_SLOPE * pred_mean

        self.fitted = True

        # نتحقق: هل الـ calibration بتساعد؟
        pred_cal   = self.predict(pred_val)
        mae_before = mean_absolute_error(y_val, pred_val)
        mae_after  = mean_absolute_error(y_val, pred_cal)
        log.info("PlattCalib | slope=%.3f intercept=%.3f | MAE %.4f→%.4f",
                 self.slope, self.intercept, mae_before, mae_after)

        # لو بتضر شوية — اتسامح لأن الأهم هو الـ mean correction
        # مش نرجع للـ identity عشان ده بيسيب الـ inflation
        if mae_after > mae_before * 1.20:
            log.info("PlattCalib | using mean-only shift (ratio fallback)")
            # mean-only correction: نضيف shift ثابت بس
            self.slope     = 1.0
            self.intercept = act_mean - pred_mean  # shift بسيط

        # v22: ratio_scale — حل مضمون للـ inflation حتى لو الـ intercept يعمل zeros
        # المشكلة: intercept سالب كبير يحول أغلب predictions لـ zero
        # فـ mean(max(0, pred+intercept)) ≠ act_mean
        # الحل: نحسب mean الفعلي بعد الـ calibration ونصحح الـ ratio
        pred_cal_final = self.predict(pred_val)
        cal_mean = float(np.mean(pred_cal_final))
        if cal_mean > 1e-9 and act_mean > 1e-9:
            self.ratio_scale = act_mean / cal_mean   # مضمون يصحح الـ mean
        else:
            self.ratio_scale = 1.0
        # نحفظ الـ act_mean عشان نستخدمه في الـ predict
        self._act_mean = act_mean

        return self

    @property
    def _use_ratio(self) -> bool:
        """بنستخدم ratio_scale بس لو في inflation أو deflation > 30%"""
        rs = getattr(self, "ratio_scale", 1.0)
        return rs < 0.75 or rs > 1.30

    def predict(self, preds: np.ndarray) -> np.ndarray:
        if not self.fitted:
            return np.array(preds, dtype=float)
        result = np.maximum(0.0, self.slope * np.array(preds, dtype=float) + self.intercept)
        # v22: لو في inflation/deflation > 30% → نطبق ratio_scale
        if self._use_ratio:
            result = result * getattr(self, "ratio_scale", 1.0)
        return result


# ══════════════════════════════════════════════════════════════════════════════
# 9b. TAIL AMPLIFIER
# ══════════════════════════════════════════════════════════════════════════════

def tail_amplifier(preds: np.ndarray, power: float = 1.35, top_pct: float = 0.15) -> np.ndarray:
    """
    بيعمل power-stretch على الـ top percentile بس — مش على كل اللاعبين.

    المبدأ:
    - اللاعبين تحت الـ threshold: مش بنمسهم
    - اللاعبين فوق الـ threshold: بنعمل (x/threshold)^power * threshold
    - النتيجة: الفرق بين صلاح وميدفيلدر عادي بيكبر بدون إن الأرقام تتضاعف

    مثال مع power=1.35 وthreshold=0.30:
        pred=0.30 → 0.30 (unchanged)
        pred=0.50 → 0.58 (+16%)
        pred=0.80 → 1.04 (+30%)
        pred=1.20 → 1.68 (+40%)
    """
    p = np.array(preds, dtype=float)
    if len(p) == 0 or p.max() < 1e-9:
        return p

    threshold = float(np.percentile(p[p > 1e-9], (1 - top_pct) * 100)) if (p > 1e-9).sum() > 5 else p.max()
    if threshold < 1e-9:
        return p

    above = p > threshold
    if above.sum() == 0:
        return p

    # stretch فوق الـ threshold بس
    p_out = p.copy()
    ratio = p[above] / threshold
    p_out[above] = threshold * np.power(ratio, power)
    return p_out



def _get_model_zoo(target_type: str = "goals", max_depth_cap: int = None,
                   overfit_level: str = "normal") -> list:
    """
    v13: overfit_level يتحكم في الـ regularization بدقة.

    overfit_level:
        "normal"  → الإعدادات الاعتيادية
        "mild"    → regularization أقوى شوية (depth أقل، reg أعلى)
        "severe"  → regularization قوي جداً (depth أقل بكتير، reg عالي، trees أقل)

    الـ points models دايماً تستخدم "normal" — مش بنمسهم.
    """
    def cap(d):
        if max_depth_cap is not None:
            d = min(d, max_depth_cap)
        return d

    # Regularization settings حسب الـ overfit level
    if overfit_level == "severe":
        xgb_depth     = cap(3)
        lgb_depth     = cap(3)
        rf_depth      = cap(5)
        n_est_xgb     = 250
        n_est_lgb     = 250
        n_est_rf      = 200
        reg_alpha     = 1.0
        reg_lambda    = 5.0
        rf_min_leaf   = 12
        subsample     = 0.65
        colsample     = 0.65
    elif overfit_level == "mild":
        xgb_depth     = cap(4)
        lgb_depth     = cap(4)
        rf_depth      = cap(6)
        n_est_xgb     = 300
        n_est_lgb     = 300
        n_est_rf      = 250
        reg_alpha     = 0.5
        reg_lambda    = 2.0
        rf_min_leaf   = 8
        subsample     = 0.70
        colsample     = 0.70
    else:  # normal
        xgb_depth     = cap(5)
        lgb_depth     = cap(6)
        rf_depth      = cap(8)
        n_est_xgb     = 400
        n_est_lgb     = 400
        n_est_rf      = 300
        reg_alpha     = 0.1
        reg_lambda    = 1.0
        rf_min_leaf   = 5
        subsample     = 0.80
        colsample     = 0.80

    models = []

    if HAS_XGB:
        models.append(("XGB", XGBRegressor(
            n_estimators=n_est_xgb, max_depth=xgb_depth, learning_rate=0.05,
            subsample=subsample, colsample_bytree=colsample,
            reg_alpha=reg_alpha, reg_lambda=reg_lambda,
            min_child_weight=10 if overfit_level == "severe" else (5 if overfit_level == "mild" else 1),
            random_state=42, n_jobs=-1, verbosity=0
        )))

    if HAS_LGB:
        models.append(("LGB", LGBMRegressor(
            n_estimators=n_est_lgb, max_depth=lgb_depth, learning_rate=0.05,
            num_leaves=max(15, 2**lgb_depth - 1), reg_alpha=reg_alpha, reg_lambda=reg_lambda,
            subsample=subsample, colsample_bytree=colsample,
            random_state=42, n_jobs=-1, verbose=-1
        )))

    models.append(("RF", RandomForestRegressor(
        n_estimators=n_est_rf, max_depth=rf_depth, min_samples_leaf=rf_min_leaf,
        max_features=colsample, random_state=42, n_jobs=-1
    )))

    if not models:
        models.append(("HGB", HistGradientBoostingRegressor(
            max_iter=300, max_depth=cap(5), learning_rate=0.05,
            l2_regularization=0.5, random_state=42
        )))

    return models


def _tune_model(model, name: str, X_tr_s: np.ndarray, y_tr: np.ndarray,
                sw: np.ndarray, target_type: str = "goals",
                overfit_level: str = "normal") -> tuple:
    """
    v13: RandomSearch يحترم الـ overfit_level — search space أضيق للـ severe cases.
    """
    if name == "XGB" and HAS_XGB:
        if overfit_level == "severe":
            param_dist = {
                "n_estimators":    randint(150, 300),
                "max_depth":       [2, 3],
                "learning_rate":   loguniform(0.01, 0.08),
                "subsample":       uniform(0.55, 0.25),
                "colsample_bytree": uniform(0.55, 0.25),
                "reg_alpha":       loguniform(0.5, 5.0),
                "reg_lambda":      loguniform(2.0, 8.0),
                "min_child_weight": randint(8, 20),
            }
        elif overfit_level == "mild":
            param_dist = {
                "n_estimators":    randint(200, 400),
                "max_depth":       [3, 4],
                "learning_rate":   loguniform(0.01, 0.12),
                "subsample":       uniform(0.60, 0.30),
                "colsample_bytree": uniform(0.60, 0.30),
                "reg_alpha":       loguniform(0.2, 3.0),
                "reg_lambda":      loguniform(1.0, 5.0),
            }
        else:
            param_dist = {
                "n_estimators":    randint(200, 600),
                "max_depth":       [3, 4, 5, 6],
                "learning_rate":   loguniform(0.01, 0.2),
                "subsample":       uniform(0.6, 0.4),
                "colsample_bytree": uniform(0.6, 0.4),
                "reg_alpha":       loguniform(0.01, 2.0),
                "reg_lambda":      loguniform(0.1, 5.0),
            }
    elif name == "LGB" and HAS_LGB:
        if overfit_level == "severe":
            param_dist = {
                "n_estimators":  randint(150, 300),
                "max_depth":     [2, 3],
                "learning_rate": loguniform(0.01, 0.08),
                "num_leaves":    randint(7, 20),
                "reg_alpha":     loguniform(0.5, 5.0),
                "reg_lambda":    loguniform(2.0, 8.0),
                "subsample":     uniform(0.55, 0.25),
            }
        elif overfit_level == "mild":
            param_dist = {
                "n_estimators":  randint(200, 400),
                "max_depth":     [3, 4],
                "learning_rate": loguniform(0.01, 0.12),
                "num_leaves":    randint(15, 40),
                "reg_alpha":     loguniform(0.2, 3.0),
                "reg_lambda":    loguniform(1.0, 5.0),
                "subsample":     uniform(0.60, 0.30),
            }
        else:
            param_dist = {
                "n_estimators":  randint(200, 600),
                "max_depth":     [4, 5, 6, 7, 8],
                "learning_rate": loguniform(0.01, 0.2),
                "num_leaves":    randint(31, 127),
                "reg_alpha":     loguniform(0.01, 2.0),
                "reg_lambda":    loguniform(0.1, 5.0),
                "subsample":     uniform(0.6, 0.4),
            }
    elif name == "RF":
        if overfit_level == "severe":
            param_dist = {
                "n_estimators":    randint(100, 250),
                "max_depth":       [3, 4, 5],
                "min_samples_leaf": randint(10, 25),
                "max_features":    [0.4, 0.5, 0.6],
            }
        elif overfit_level == "mild":
            param_dist = {
                "n_estimators":    randint(150, 350),
                "max_depth":       [4, 5, 6],
                "min_samples_leaf": randint(6, 15),
                "max_features":    [0.5, 0.6, 0.7],
            }
        else:
            param_dist = {
                "n_estimators":    randint(150, 500),
                "max_depth":       [5, 6, 7, 8, 10],
                "min_samples_leaf": randint(3, 15),
                "max_features":    [0.5, 0.7, 0.9, "sqrt"],
            }
    else:
        return model, 999.0

    try:
        cv_splitter = TimeSeriesSplit(n_splits=RAND_CV)
        searcher = RandomizedSearchCV(
            estimator=clone(model),
            param_distributions=param_dist,
            n_iter=RAND_ITER,
            cv=cv_splitter,
            scoring="neg_mean_absolute_error",
            n_jobs=-1, random_state=42, verbose=0, refit=True
        )
        try:
            searcher.fit(X_tr_s, y_tr, sample_weight=sw)
        except TypeError:
            searcher.fit(X_tr_s, y_tr)

        best    = searcher.best_estimator_
        cv_mae  = -searcher.best_score_
        log.info("Tuned | %-8s | MAE=%.4f", name, cv_mae)
        return best, cv_mae
    except Exception as e:
        log.warning("Tune failed for %s: %s — using default", name, e)
        _fit_with_weight(model, X_tr_s, y_tr, sw)
        return model, 999.0


def train_ensemble(X_tr: pd.DataFrame, y_tr: np.ndarray,
                   X_v: pd.DataFrame,  y_v: np.ndarray,
                   X_te: pd.DataFrame, sw: np.ndarray,
                   target_type: str = "goals",
                   max_depth_cap: int = None,
                   run_tuning: bool = True,
                   overfit_level: str = "normal") -> dict:
    """
    v13: إضافة overfit_level لتوجيه الـ regularization بدقة.
    """
    pre = build_preprocessor(X_tr)
    pre.fit(X_tr)
    X_tr_s = pre.transform(X_tr)
    X_v_s  = pre.transform(X_v)
    X_te_s = pre.transform(X_te) if len(X_te) else None

    model_zoo = _get_model_zoo(target_type, max_depth_cap, overfit_level=overfit_level)
    log.info("ModelZoo | overfit_level=%s  models=%d", overfit_level, len(model_zoo))

    fitted_models = []
    val_spearman  = []
    tr_preds_all  = []
    v_preds_all   = []
    te_preds_all  = []

    for name, base_model in model_zoo:
        if run_tuning:
            model, cv_mae = _tune_model(base_model, name, X_tr_s, y_tr, sw,
                                        target_type, overfit_level=overfit_level)
        else:
            model = clone(base_model)
            cv_mae = 999.0

        _fit_with_weight(model, X_tr_s, y_tr, sw)

        p_tr = np.maximum(0.0, model.predict(X_tr_s))
        p_v  = np.maximum(0.0, model.predict(X_v_s))
        p_te = np.maximum(0.0, model.predict(X_te_s)) if X_te_s is not None else np.array([])

        sp_v = spearman(y_v, p_v)
        log.info("Model | %-8s | val_sp=%.4f val_mean=%.4f act_mean=%.4f",
                 name, sp_v, p_v.mean(), float(np.mean(y_v)))

        fitted_models.append((name, model))
        val_spearman.append(max(sp_v, 0.0))  # negative spearman → 0 weight
        tr_preds_all.append(p_tr)
        v_preds_all.append(p_v)
        te_preds_all.append(p_te)

    # v10: Combined weighting — Spearman (ranking quality) + MAE-based (calibration quality)
    # لما الـ Spearman قريب بين الموديلات، الـ MAE يكون tiebreaker
    sp_arr   = np.array(val_spearman)
    mae_arr  = np.array([mean_absolute_error(y_v, np.maximum(0.0, p)) for p in v_preds_all])

    if sp_arr.sum() < 1e-9:
        w_arr = np.ones(len(fitted_models)) / len(fitted_models)
    else:
        # Spearman weight (normalized)
        w_sp = sp_arr / (sp_arr.sum() + 1e-9)

        # MAE weight: موديل MAE أقل يأخد وزن أعلى
        # نعكس: w_mae = (1/mae) / sum(1/mae)
        inv_mae = 1.0 / (mae_arr + 1e-9)
        w_mae   = inv_mae / (inv_mae.sum() + 1e-9)

        # 70% Spearman، 30% MAE — الـ ranking أهم لكن الـ calibration مهم برضو
        w_arr = 0.70 * w_sp + 0.30 * w_mae
        w_arr = w_arr / w_arr.sum()

    log.info("Ensemble weights | %s", dict(zip([n for n, _ in fitted_models], np.round(w_arr, 3))))

    pred_tr = sum(w * p for w, p in zip(w_arr, tr_preds_all))
    pred_v  = sum(w * p for w, p in zip(w_arr, v_preds_all))
    pred_te = (sum(w * p for w, p in zip(w_arr, te_preds_all))
               if all(len(p) > 0 for p in te_preds_all) else np.array([]))

    # Platt calibration على الـ val
    calibrator = PlattCalibrator()
    calibrator.fit(pred_v, y_v)
    pred_v_cal = calibrator.predict(pred_v)
    pred_tr_cal = calibrator.predict(pred_tr)
    pred_te_cal = calibrator.predict(pred_te) if len(pred_te) else np.array([])

    # نتحقق من النتيجة النهائية
    sp_final = spearman(y_v, pred_v_cal)
    sp_raw   = spearman(y_v, pred_v)
    log.info("Ensemble final | sp_raw=%.4f sp_cal=%.4f | tr_mean=%.4f val_mean=%.4f act_mean=%.4f",
             sp_raw, sp_final,
             float(pred_tr_cal.mean()), float(pred_v_cal.mean()), float(np.mean(y_v)))

    # نحتفظ بالأفضل (calibrated أو raw)
    if sp_final >= sp_raw - 0.02:
        final_v  = pred_v_cal
        final_tr = pred_tr_cal
        final_te = pred_te_cal
    else:
        log.info("Ensemble | calibration degraded Spearman — using raw predictions")
        calibrator.slope     = 1.0
        calibrator.intercept = 0.0
        final_v  = pred_v
        final_tr = pred_tr
        final_te = pred_te

    # v10: إزالة tail_amplifier — كان بيعمل double-inflation فوق الـ calibration
    # الموديل دلوقتي يخرج أرقام calibrated مباشرة بدون post-processing زيادة
    # الـ quality weighting في make_weights بيعمل الفصل بين الـ elite والباقيين

    return {
        "pre":            pre,
        "fitted_models":  list(zip(fitted_models, w_arr)),  # [((name, model), weight), ...]
        "weights":        w_arr,
        "calibrator":     calibrator,
        "pred_tr":        final_tr,
        "pred_v":         final_v,
        "pred_te":        final_te,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 11. EVALUATION & REPORTING
# ══════════════════════════════════════════════════════════════════════════════

def _split_metrics(y_true, y_pred, names=None, gw=None, ndcg_k=GW_NDCG_K) -> dict:
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    if len(y_true) < 5:
        return None

    residuals = y_true - y_pred
    df_res = pd.DataFrame({
        "name": names or list(range(len(y_true))),
        "actual": y_true, "pred": y_pred, "residual": residuals
    })
    df_res["act_rank"]  = df_res["actual"].rank(ascending=False, method="min").astype(int)
    df_res["pred_rank"] = df_res["pred"].rank(ascending=False, method="min").astype(int)

    df_dedup = (df_res.sort_values("pred", ascending=False)
                .drop_duplicates(subset=["name"]).copy())
    df_dedup["pred_rank_dedup"] = df_dedup["pred"].rank(ascending=False, method="min").astype(int)
    df_dedup["act_rank_dedup"]  = df_dedup["actual"].rank(ascending=False, method="min").astype(int)
    df_dedup["rank_diff_dedup"] = df_dedup["act_rank_dedup"] - df_dedup["pred_rank_dedup"]
    top20 = df_dedup.nsmallest(20, "pred_rank_dedup")

    gw_m = None
    if gw is not None:
        gw_arr = np.array(gw)
        if len(np.unique(gw_arr)) >= 2:
            gw_m = gw_metrics(y_true, y_pred, gw_arr, k_ndcg=ndcg_k)

    return {
        "n": len(y_true),
        "spearman":  spearman(y_true, y_pred),
        "recall20":  recall_top_k(y_true, y_pred),
        "mae":       float(mean_absolute_error(y_true, y_pred)),
        "rmse":      float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "bias":      float(residuals.mean()),
        "pred_mean": float(y_pred.mean()),
        "act_mean":  float(y_true.mean()),
        "top_under": df_res.nlargest(5, "residual")[["name", "actual", "pred", "residual"]].values.tolist(),
        "top_over":  df_res.nsmallest(5, "residual")[["name", "actual", "pred", "residual"]].values.tolist(),
        "top20_hits": int((top20["actual"] > 0).sum()),
        "rank_df":    top20.sort_values("pred_rank_dedup"),
        "gw_metrics": gw_m,
    }


def print_training_result(pos: str, tgt: str, data: dict,
                           pred_tr, pred_v, pred_te,
                           n_feat_raw: int, n_feat_kept: int,
                           ndcg_k: int = GW_NDCG_K) -> dict:
    SEP  = "═" * 72
    THIN = "─" * 72

    tr = _split_metrics(data["y_tr"], pred_tr, data["names_tr"],
                         gw=data.get("gw_tr"), ndcg_k=ndcg_k)
    vl = _split_metrics(data["y_v"],  pred_v,  data["names_v"],
                         gw=data.get("gw_v"),  ndcg_k=ndcg_k)
    # v14: نحسب test metrics لو فيه بيانات كافية
    te = None
    if len(data.get("y_te", [])) >= 5 and len(pred_te) >= 5:
        te = _split_metrics(data["y_te"], pred_te, data.get("names_te"),
                             gw=data.get("gw_te"), ndcg_k=ndcg_k)

    # v14: overfit = max(tr-val, tr-te) — أشمل من tr-val بس
    sp_tr = tr["spearman"] if tr else None
    sp_vl = vl["spearman"] if vl else None
    sp_te = te["spearman"] if te else None

    overfit_val = round(sp_tr - sp_vl, 4) if sp_tr and sp_vl else None
    overfit_te  = round(sp_tr - sp_te, 4) if sp_tr and sp_te else None
    # الـ overfit الحقيقي هو الأعلى من الاتنين
    overfit_gap = max(overfit_val or 0.0, overfit_te or 0.0)
    overfit_gap = round(overfit_gap, 4) if (overfit_val or overfit_te) else None

    print(f"\n{SEP}\n  RESULT │ {pos:<4} │ {tgt}\n{SEP}")
    print(f"  Data    : train={tr['n']}  val={vl['n']}"
          f"{'  test='+str(te['n']) if te else ''}  features {n_feat_raw}→{n_feat_kept}")
    print(f"\n  {'Split':<7} {'Spearman':>9} {'Rec@20':>7} {'MAE':>7} {'RMSE':>7} "
          f"{'Bias':>7} {'Pred/Act':>10}  {'GW_Prec':>8} {'GW_NDCG':>8} {'Top1%':>6}  Flags")
    print(f"  {THIN}")

    for split_name, m in [("Train", tr), ("Val", vl), ("Test", te)]:
        if m is None:
            continue
        flags = []
        if split_name in ("Val", "Test") and overfit_gap is not None:
            if overfit_gap > 0.25:   flags.append(f"SEVERE OVERFIT d={overfit_gap:.3f}")
            elif overfit_gap > 0.12: flags.append(f"overfit d={overfit_gap:.3f}")
        cal = m["pred_mean"] / (m["act_mean"] + 1e-9)
        if split_name == "Val":
            if cal > 1.5:   flags.append(f"INFLATED x{cal:.2f}")
            elif cal < 0.5: flags.append(f"deflated x{cal:.2f}")
        if split_name == "Val" and m["top20_hits"] <= 4:
            flags.append(f"top20_hits={m['top20_hits']}/20")

        flag_str  = "  ← " + " | ".join(flags) if flags else ""
        gm        = m.get("gw_metrics")
        gw_prec_s = f"{gm['mean_prec']:.3f}" if gm else "  N/A"
        gw_ndcg_s = f"{gm['mean_ndcg']:.3f}" if gm else "  N/A"
        top1_s    = f"{gm['top1_rate']:.1%}"  if gm else "  N/A"
        print(f"  {split_name:<7} {m['spearman']:>9.4f} {m['recall20']:>7.3f} "
              f"{m['mae']:>7.4f} {m['rmse']:>7.4f} {m['bias']:>+7.4f} "
              f"  {m['pred_mean']:.3f}/{m['act_mean']:.3f}"
              f"  {gw_prec_s:>8} {gw_ndcg_s:>8} {top1_s:>6}{flag_str}")

    if vl and vl.get("gw_metrics") and vl["gw_metrics"]["gw_rows"]:
        gm = vl["gw_metrics"]
        print(f"\n  VAL GW BREAKDOWN │ Prec@{GW_PREC_K}={gm['mean_prec']:.3f}  "
              f"NDCG@{ndcg_k}={gm['mean_ndcg']:.3f}  Captain={gm['top1_rate']:.1%}")
        print(f"  {'GW':<6} {'N':>5} {'Scorers':>8} {'Hits/K':>8} {'Bar':<6} "
              f"{'Prec':>6} {'NDCG':>7} {'SP':>7} {'Capt':>6}")
        print(f"  {'─'*65}")
        for r in gm["gw_rows"]:
            bar  = "█" * r["hits"] + "░" * (r["k_prec"] - r["hits"])
            capt = "✓" if r["top1_correct"] else "✗"
            print(f"  GW{r['gw']:<4} {r['n']:>5} {r['n_scorers']:>8}   "
                  f"{r['hits']}/{r['k_prec']}    {bar:<6} "
                  f"{r['precision']:>5.1%} {r['ndcg']:>7.3f} {r['spearman']:>7.3f}   {capt}")

    if vl:
        print(f"\n  VAL top20_hits(unique)={vl['top20_hits']}/20")
        print("  TOP-5 UNDER: ", end="")
        for row in vl["top_under"][:3]:
            print(f"{str(row[0])[:20]}(act={row[1]:.1f} pred={row[2]:.2f})", end="  ")
        print(f"\n  TOP-5 OVER: ", end="")
        for row in vl["top_over"][:3]:
            print(f"{str(row[0])[:20]}(act={row[1]:.1f} pred={row[2]:.2f})", end="  ")
        print()

        df20 = vl["rank_df"]
        print(f"\n  VAL RANK TABLE │ Spearman={vl['spearman']:.4f}")
        print(f"  {'#':<4} {'Name':<30} {'Act':>5} {'Pred':>6} {'Diff':>6}")
        print(f"  {'─'*55}")
        for _, row in df20.iterrows():
            diff = row["rank_diff_dedup"]
            warn = " <<" if abs(diff) >= 15 else (" <" if abs(diff) >= 8 else "")
            print(f"  {int(row['pred_rank_dedup']):<4} {str(row['name']):<30} "
                  f"{row['actual']:>5.1f} {row['pred']:>6.3f} {diff:>+6.0f}{warn}")

    print(SEP)
    gm_val = vl["gw_metrics"] if vl and vl.get("gw_metrics") else None
    gm_te  = te["gw_metrics"] if te and te.get("gw_metrics") else None
    return {
        "pos": pos, "tgt": tgt,
        "train_sp":      sp_tr,
        "val_sp":        sp_vl,
        "test_sp":       sp_te,           # v14: إضافة test Spearman
        "overfit":       overfit_gap,     # v14: max(tr-val, tr-te)
        "overfit_val":   overfit_val,     # للمقارنة لو محتاج
        "overfit_te":    overfit_te,
        "val_mae":       vl["mae"]        if vl else None,
        "val_hits20":    vl["top20_hits"] if vl else None,
        "val_pred_mean": vl["pred_mean"]  if vl else None,
        "val_act_mean":  vl["act_mean"]   if vl else None,
        "gw_prec":       gm_val["mean_prec"]  if gm_val else None,
        "gw_ndcg":       gm_val["mean_ndcg"]  if gm_val else None,
        "top1_rate":     gm_val["top1_rate"]  if gm_val else None,
        "te_gw_prec":    gm_te["mean_prec"]   if gm_te  else None,
        "te_gw_ndcg":    gm_te["mean_ndcg"]   if gm_te  else None,
    }


def print_consolidated_summary(summary_rows: list) -> None:
    if not summary_rows:
        return
    SEP = "═" * 120
    print(f"\n{SEP}\n  CONSOLIDATED MODEL PERFORMANCE  (v14.0)\n{SEP}")
    print(f"  {'Pos':<5} {'Target':<28} {'Tr_Sp':>6} {'Vl_Sp':>6} {'Te_Sp':>6} "
          f"{'OvFit':>6} {'VlMAE':>6} {'GW_Pr':>7} {'GW_ND':>7} "
          f"{'Top1%':>6} {'Hits20':>7} {'Cal':>6}  Status")
    print(f"  {'─'*118}")
    for r in summary_rows:
        def _f(v): return f"{v:.4f}" if v is not None else "  N/A"
        def _fsp(v): return f"{v:.4f}" if v is not None else "   N/A"
        cal = (r["val_pred_mean"] / r["val_act_mean"]
               if r.get("val_pred_mean") and r.get("val_act_mean") and r["val_act_mean"] > 0 else None)
        status = []
        ovf = r.get("overfit") or 0
        if ovf > 0.25:   status.append("SEVERE OVERFIT")
        elif ovf > 0.12: status.append("mild overfit")
        if cal and cal > 1.5: status.append(f"inflated x{cal:.2f}")
        if cal and cal < 0.4: status.append(f"deflated x{cal:.2f}")
        if r.get("val_hits20") is not None and r["val_hits20"] <= 3:
            status.append(f"bad rank({r['val_hits20']}/20)")
        if (r.get("val_sp") or 0) < 0.10: status.append("near-random")
        gw_prec_s = f"{r['gw_prec']:.3f}" if r.get("gw_prec") is not None else "  N/A"
        gw_ndcg_s = f"{r['gw_ndcg']:.3f}" if r.get("gw_ndcg") is not None else "  N/A"
        top1_s    = f"{r['top1_rate']:.0%}" if r.get("top1_rate") is not None else " N/A"
        print(f"  {r['pos']:<5} {r['tgt']:<28} "
              f"{_f(r.get('train_sp')):>6} {_f(r.get('val_sp')):>6} {_fsp(r.get('test_sp')):>6} "
              f"{_f(r.get('overfit')):>6} {_f(r.get('val_mae')):>6} "
              f"{gw_prec_s:>7} {gw_ndcg_s:>7} {top1_s:>6} "
              f"{str(r.get('val_hits20','N/A')):>7} "
              f"{f'{cal:.2f}' if cal else 'N/A':>6}  "
              f"{' | '.join(status) if status else 'OK'}")
    print(SEP)


# ══════════════════════════════════════════════════════════════════════════════
# 12. DATA PREPARATION PER POSITION/TARGET
# ══════════════════════════════════════════════════════════════════════════════

def _get_val_start(position: str, target: str) -> int:
    return VAL_START_MAP.get((position, target), GW_VAL_START)


def _prepare_data(df: pd.DataFrame, target: str, position: str,
                  drop_override: list = None,
                  min_avg_minutes: float = MIN_AVG_MINUTES,
                  ndcg_k: int = GW_NDCG_K,
                  run_damage_scan: bool = True) -> Optional[dict]:
    drop_cols = (drop_override if drop_override is not None else BASE_DROP) + [target]
    use_multi = (position, target) in MULTI_SEASON_TARGETS
    seasons   = TRAIN_SEASONS if use_multi else [CURRENT_SEASON]

    df_pos = (df[df["season"].isin(seasons) & (df["position"] == position)]
              .dropna(subset=[target]).copy())

    if len(df_pos) < MIN_TRAIN_ROWS:
        log.warning("[%s][%s] Not enough data (%d rows). Skipping.", position, target, len(df_pos))
        return None

    df_pos = filter_active_players(df_pos, min_avg_minutes=min_avg_minutes)
    df_pos_full = df_pos.copy()

    season_col = df_pos["season"]
    gw         = df_pos["gameweek"]
    val_start  = _get_val_start(position, target)

    # Undersample zeros للـ goals/assists
    if target in (TARGET_GOALS, TARGET_ASSISTS):
        df_pos     = undersample_zeros(df_pos, target=target, position=position)
        df_pos     = enforce_numeric_dtypes(df_pos, drop_cols)
        season_col = df_pos["season"]
        gw         = df_pos["gameweek"]

    # Train/Val/Test split
    if use_multi:
        mask_tr = ((season_col != CURRENT_SEASON) |
                   ((season_col == CURRENT_SEASON) & (gw < val_start)))
    else:
        mask_tr = gw < val_start

    mask_v  = (season_col == CURRENT_SEASON) & (gw >= val_start) & (gw <= GW_VAL_END)
    mask_te = (season_col == CURRENT_SEASON) & (gw > GW_VAL_END)

    if mask_tr.sum() < MIN_TRAIN_ROWS or mask_v.sum() < MIN_VAL_ROWS:
        log.warning("[%s][%s] Split too small: train=%d val=%d. Skipping.",
                    position, target, mask_tr.sum(), mask_v.sum())
        return None

    log.info("[%s][%s] Split | train=%-5d val=%-5d test=%-5d multi=%s val_start=GW%d",
             position, target, mask_tr.sum(), mask_v.sum(), mask_te.sum(), use_multi, val_start)

    X_full = get_X(df_pos, drop_cols)
    X_full = enforce_numeric_dtypes(X_full, [])
    n_feat_raw = X_full.shape[1]

    X_tr = X_full[mask_tr].copy()
    X_v  = X_full[mask_v].copy()
    X_te = X_full[mask_te].copy()
    y_tr = df_pos[target][mask_tr].values
    y_v  = df_pos[target][mask_v].values
    y_te = df_pos[target][mask_te].values

    log.info("[%s][%s] Feature matrix: %d total", position, target, n_feat_raw)

    # Sample weights
    quality_col = ("player_quality_goals" if "goals" in target
                   else "player_quality_assists" if "assists" in target else "form_points")
    quality_arr = X_tr[quality_col].values if quality_col in X_tr.columns else None

    tr_season_w = (df_pos.loc[mask_tr, "season"].map(SEASON_WEIGHTS).fillna(0.40).values
                   if use_multi else np.ones(mask_tr.sum()))

    target_type = ("goals" if "goals" in target
                   else "assists" if "assists" in target else "points")

    # v16: inflation_cap لـ DEF goals بس (Cal=2.35)
    # FWD assists اتشالت عشان Cal=1.03 يعني مفيش inflation حقيقية
    INFLATION_CASES = {
        ("DEF", "target_goals"),
    }
    inflation_cap = 2.0 if (position, target) in INFLATION_CASES else None

    sw = make_weights(y_tr, quality=quality_arr, season_w=tr_season_w,
                      target_type=target_type, inflation_cap=inflation_cap)

    # v9: Damage scan على كل المراكز
    if run_damage_scan:
        task_key = {"target_goals": "goals", "target_assists": "assists",
                    "target_clean_sheets": "cs",
                    "target_points": "points"}.get(target, target.replace("target_", ""))
        hurt = feature_damage_scan(df_pos_full, target, task_key, drop_cols, pos=position)
        if hurt:
            remaining = [f for f in X_tr.columns if f not in hurt
                         and f in X_tr.select_dtypes(include=["int64", "float64"]).columns]
            if len(remaining) >= MIN_FEATURES_KEEP:
                X_tr = X_tr.drop(columns=hurt, errors="ignore")
                X_v  = X_v.drop(columns=hurt,  errors="ignore")
                X_te = X_te.drop(columns=hurt,  errors="ignore")
                log.info("[%s][%s] Removed %d noisy features → %d remain.",
                         position, target, len(hurt), len(remaining))

    return dict(
        X_tr=X_tr, X_v=X_v, X_te=X_te,
        y_tr=y_tr, y_v=y_v, y_te=y_te,
        sw=sw,
        df_pos=df_pos,
        names_tr=df_pos.loc[mask_tr, "name"].tolist(),
        names_v =df_pos.loc[mask_v,  "name"].tolist(),
        names_te=df_pos.loc[mask_te, "name"].tolist(),
        n_feat_raw=n_feat_raw,
        n_feat_kept=X_tr.shape[1],
        mask_tr=mask_tr, mask_v=mask_v,
        gw_tr=df_pos["gameweek"][mask_tr].values,
        gw_v =df_pos["gameweek"][mask_v].values,
        gw_te=df_pos["gameweek"][mask_te].values,
        ndcg_k=ndcg_k,
    )


# ══════════════════════════════════════════════════════════════════════════════
# 13. PER-POSITION TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train_position_target(df: pd.DataFrame, target: str, position: str,
                           run_damage_scan: bool = True) -> Optional[dict]:
    log.info("TRAINING | pos=%-4s target=%s", position, target)

    data = _prepare_data(df, target, position, run_damage_scan=run_damage_scan)
    if data is None:
        return None

    # v15: overfit_level مخصص لكل pos/target بناءً على نتائج الـ validation
    # SEVERE OVERFIT (d > 0.25) + inflation x2.33: DEF goals
    #   → severe regularization + damage_scan أعنف (-0.01) + zero_ratio=3 + inflation_cap
    # SEVERE OVERFIT: DEF assists, FWD assists
    #   → severe regularization
    # mild overfit: FWD goals, MID goals, MID assists
    #   → mild regularization
    # v22: overfit_levels
    OVERFIT_LEVELS = {
        ("DEF", TARGET_GOALS):   "severe",   # d=0.38 + inflation x2.09
        ("DEF", TARGET_ASSISTS): "severe",   # d=0.12
        ("FWD", TARGET_ASSISTS): "severe",   # v22: mild d=0.13 — نحافظ على severe
        ("FWD", TARGET_GOALS):   "normal",   # d=0.19 — normal أحسن ranking
        ("MID", TARGET_GOALS):   "severe",   # v22: mild d=0.14
        ("MID", TARGET_ASSISTS): "mild",     # d=0.05 OK
    }
    overfit_level = OVERFIT_LEVELS.get((position, target), "normal")
    log.info("[%s][%s] overfit_level=%s", position, target, overfit_level)

    # depth cap: للـ severe cases بنحطه عند 3 (بدل الـ 5 القديم)
    if overfit_level == "severe":
        max_depth_cap = 3
    elif overfit_level == "mild":
        max_depth_cap = 4
    else:
        max_depth_cap = None   # normal: الـ tuning يختار

    target_type = "goals" if "goals" in target else "assists"

    ens = train_ensemble(
        data["X_tr"], data["y_tr"],
        data["X_v"],  data["y_v"],
        data["X_te"], data["sw"],
        target_type=target_type,
        max_depth_cap=max_depth_cap,
        run_tuning=True,
        overfit_level=overfit_level,
    )
    # v11: الـ PlattCalibrator الجديد بيعالج الـ mean bias مباشرة
    # مش محتاجين post-calibration correction هنا

    summary = print_training_result(
        pos=position, tgt=target, data=data,
        pred_tr=ens["pred_tr"], pred_v=ens["pred_v"], pred_te=ens["pred_te"],
        n_feat_raw=data["n_feat_raw"], n_feat_kept=data["n_feat_kept"],
    )

    return {
        "position": position, "target": target,
        "pre": ens["pre"],
        "fitted_models": [(m, w) for (_, m), w in ens["fitted_models"]],
        "calibrator": ens["calibrator"],
        "pred_tr": ens["pred_tr"],
        "pred_v":  ens["pred_v"],
        "pred_te": ens["pred_te"],
        "data":    data,
        "summary": summary,
        "val_act_mean": float(np.mean(data["y_v"])),  # v22: للـ post-scaling
    }


# ══════════════════════════════════════════════════════════════════════════════
# 14. CLEAN SHEET MODEL
# ══════════════════════════════════════════════════════════════════════════════

def _dedup_to_team_level(df: pd.DataFrame) -> pd.DataFrame:
    feat_cols = [c for c in CS_FEATURE_POOL if c in df.columns]
    keep_cols = [TEAM_COL, "season", "gameweek", TARGET_CS] + feat_cols
    return (df[[c for c in keep_cols if c in df.columns]]
            .dropna(subset=[TARGET_CS])
            .groupby([TEAM_COL, "season", "gameweek"], as_index=False)
            .first())


def train_team_cs(df: pd.DataFrame, run_damage_scan: bool = False) -> Optional[dict]:
    log.info("TRAINING | TEAM clean_sheets")

    use_multi = ("TEAM", TARGET_CS) in MULTI_SEASON_TARGETS
    seasons   = TRAIN_SEASONS if use_multi else [CURRENT_SEASON]
    team_df   = _dedup_to_team_level(df[df["season"].isin(seasons)]).dropna(subset=[TARGET_CS])

    feat_cols = [c for c in CS_FEATURE_POOL if c in team_df.columns]
    log.info("CS | features=%d rows=%d", len(feat_cols), len(team_df))

    if len(team_df) < MIN_TRAIN_ROWS or not feat_cols:
        log.warning("train_team_cs | not enough data")
        return None

    season_col = team_df["season"]
    gw         = team_df["gameweek"]
    val_start  = _get_val_start("TEAM", TARGET_CS)

    mask_tr = ((season_col != CURRENT_SEASON) |
               ((season_col == CURRENT_SEASON) & (gw < val_start))) if use_multi else gw < val_start
    mask_v  = (season_col == CURRENT_SEASON) & (gw >= val_start) & (gw <= GW_VAL_END)
    mask_te = (season_col == CURRENT_SEASON) & (gw > GW_VAL_END)

    if mask_tr.sum() < MIN_TRAIN_ROWS or mask_v.sum() < MIN_VAL_ROWS:
        log.warning("train_team_cs | split too small")
        return None

    X_tr = team_df.loc[mask_tr, feat_cols].copy().reset_index(drop=True)
    X_v  = team_df.loc[mask_v,  feat_cols].copy()
    y_tr = team_df.loc[mask_tr, TARGET_CS].values.astype(int)
    y_v  = team_df.loc[mask_v,  TARGET_CS].values.astype(int)

    X_tr = enforce_numeric_dtypes(X_tr, [])
    X_v  = enforce_numeric_dtypes(X_v,  [])

    pre = build_preprocessor(X_tr)
    pre.fit(X_tr)
    X_tr_s = pre.transform(X_tr)
    X_v_s  = pre.transform(X_v)

    tr_season_w = (team_df.loc[mask_tr, "season"].map(SEASON_WEIGHTS).fillna(0.40).values
                   if use_multi else np.ones(mask_tr.sum()))
    tr_season_w = tr_season_w / (tr_season_w.mean() + 1e-9)

    # v22: l2=10 + max_depth=2 + min_samples_leaf=15
    base_clf = HistGradientBoostingClassifier(
        max_iter=150, max_depth=2, learning_rate=0.03,
        l2_regularization=10.0, random_state=42,
        class_weight="balanced", min_samples_leaf=15
    )

    # Calibration: isotonic على الـ val
    cal_clf = CalibratedClassifierCV(base_clf, cv=TimeSeriesSplit(n_splits=5), method="isotonic")
    try:
        cal_clf.fit(X_tr_s, y_tr, sample_weight=tr_season_w)
    except TypeError:
        cal_clf.fit(X_tr_s, y_tr)

    pred_tr = cal_clf.predict_proba(X_tr_s)[:, 1]
    pred_v  = cal_clf.predict_proba(X_v_s)[:, 1]

    # Ratio check — للـ logging فقط
    act_mean  = float(np.mean(y_v))
    pred_mean = float(np.mean(pred_v))
    ratio     = pred_mean / (act_mean + 1e-9)
    log.info("CS | pred_mean=%.3f act_mean=%.3f ratio=%.2f AUC=%.3f",
             pred_mean, act_mean, ratio,
             roc_auc_score(y_v, pred_v) if len(np.unique(y_v)) > 1 else 0.0)

    # v12: مش بنطبق cs_scale — الـ isotonic calibration بتخرج أرقام معقولة
    # ratio=0.92 (من v11) يعني ما فيش inflation حقيقية
    # الـ scale=0.92 كان بيضغط الـ max بدون فايدة → شيلناه
    # النتيجة: Arsenal/Liverpool يوصلوا ~0.45-0.55 بدل 0.35

    class _WrappedCS:
        def __init__(self, clf):
            self._clf = clf
        def predict_proba(self, X):
            p = np.clip(self._clf.predict_proba(X)[:, 1], 0.0, 0.95)
            return np.column_stack([1 - p, p])

    wrapped  = _WrappedCS(cal_clf)
    cs_scale = 1.0   # للـ backward compat فقط

    # Diagnostics
    gw_tr_arr = team_df.loc[mask_tr, "gameweek"].reset_index(drop=True).values
    names_tr  = (team_df.loc[mask_tr, TEAM_COL].astype(str) + "_GW" +
                 team_df.loc[mask_tr, "gameweek"].astype(str)).reset_index(drop=True).tolist()
    names_v   = (team_df.loc[mask_v,  TEAM_COL].astype(str) + "_GW" +
                 team_df.loc[mask_v,  "gameweek"].astype(str)).tolist()

    X_te_df = team_df.loc[mask_te, feat_cols].copy() if mask_te.sum() > 0 else X_v.iloc[:0]
    X_te_df = enforce_numeric_dtypes(X_te_df, [])
    pred_te = (wrapped.predict_proba(pre.transform(enforce_numeric_dtypes(
                   team_df.loc[mask_te, feat_cols].copy(), [])))[:, 1]
               if mask_te.sum() > 0 else np.array([]))

    data_diag = dict(
        X_tr=X_tr, X_v=X_v, y_tr=y_tr, y_v=y_v,
        y_te=team_df.loc[mask_te, TARGET_CS].values.astype(int) if mask_te.sum() > 0 else np.array([]),
        names_tr=names_tr, names_v=names_v,
        names_te=(team_df.loc[mask_te, TEAM_COL].astype(str) + "_GW" +
                  team_df.loc[mask_te, "gameweek"].astype(str)).tolist(),
        df_pos=team_df, sw=tr_season_w,
        gw_tr=gw_tr_arr,
        gw_v=team_df.loc[mask_v, "gameweek"].values,
        gw_te=team_df.loc[mask_te, "gameweek"].values if mask_te.sum() > 0 else np.array([]),
        n_feat_raw=len(feat_cols), n_feat_kept=len(feat_cols),
    )

    summary = print_training_result(
        pos="ALL", tgt=TARGET_CS + " [TEAM]", data=data_diag,
        pred_tr=pred_tr, pred_v=pred_v, pred_te=pred_te,
        n_feat_raw=len(feat_cols), n_feat_kept=len(feat_cols),
    )

    return {
        "target": TARGET_CS,
        "fitted_model": wrapped,
        "pre": pre,
        "cs_scale": cs_scale,
        "feat_cols": feat_cols,
        "pred_tr": pred_tr, "pred_v": pred_v, "pred_te": pred_te,
        "data": data_diag, "team_df": team_df,
        "summary": summary,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 15. TARGET POINTS CONSTRUCTION
# ══════════════════════════════════════════════════════════════════════════════

def build_target_points(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if TARGET_POINTS in df.columns and df[TARGET_POINTS].notna().mean() > 0.5:
        log.info("build_target_points | already present")
        return df

    log.info("build_target_points | constructing from components …")
    g     = df.get(TARGET_GOALS,   pd.Series(0.0, index=df.index)).fillna(0)
    a     = df.get(TARGET_ASSISTS, pd.Series(0.0, index=df.index)).fillna(0)
    cs    = df.get(TARGET_CS,      pd.Series(0.0, index=df.index)).fillna(0)
    pos   = df.get("position",     pd.Series("MID", index=df.index))
    avg_m = df.get("avg_minutes",  pd.Series(60.0, index=df.index)).fillna(60)

    goal_pts = pd.Series(4.0, index=df.index)
    goal_pts[pos == "DEF"] = FPL_PTS["goal_def"]
    goal_pts[pos == "MID"] = FPL_PTS["goal_mid"]
    goal_pts[pos == "FWD"] = FPL_PTS["goal_fwd"]
    goal_pts[pos == "GKP"] = FPL_PTS["goal_gkp"]

    cs_pts = pd.Series(0.0, index=df.index)
    cs_pts[pos == "GKP"] = FPL_PTS["cs_gkp"]
    cs_pts[pos == "DEF"] = FPL_PTS["cs_def"]
    cs_pts[pos == "MID"] = FPL_PTS["cs_mid"]

    appearance = pd.Series(FPL_PTS["appearance_90"], index=df.index)
    appearance[avg_m < 45] = FPL_PTS["appearance_sub"]
    appearance[avg_m < 1]  = 0

    df[TARGET_POINTS] = (appearance + g * goal_pts + a * FPL_PTS["assist_all"]
                         + cs * cs_pts + FPL_PTS["bonus_avg"]).clip(0)
    log.info("build_target_points | mean=%.2f max=%.1f",
             df[TARGET_POINTS].mean(), df[TARGET_POINTS].max())
    return df


def inject_predicted_components(df_engineered: pd.DataFrame, results: dict,
                                  cs_res: dict = None) -> pd.DataFrame:
    df = df_engineered.copy()
    for col in ["pred_goals", "pred_assists", "pred_clean_sheets"]:
        if col not in df.columns:
            df[col] = np.nan

    gkp_mask = df["position"] == "GKP"
    df.loc[gkp_mask, "pred_goals"]   = 0.0
    df.loc[gkp_mask, "pred_assists"] = 0.0

    for (pos, tgt), res in results.items():
        if res is None or pos == "TEAM":
            continue
        if pos == "GKP" and tgt in (TARGET_GOALS, TARGET_ASSISTS):
            continue
        col_name = {TARGET_GOALS: "pred_goals", TARGET_ASSISTS: "pred_assists"}.get(tgt)
        if not col_name:
            continue
        if not res.get("fitted_models"):
            continue

        pos_mask = df["position"] == pos
        if not pos_mask.any():
            continue

        drop_local = BASE_DROP + [TARGET_GOALS, TARGET_ASSISTS, TARGET_CS,
                                   "target_bonus", "target_def_contribution", TARGET_POINTS]
        X_all   = align_columns(get_X(df[pos_mask], drop_local), res["data"]["X_tr"])
        X_all   = enforce_numeric_dtypes(X_all, [])
        X_all_s = res["pre"].transform(X_all)
        preds   = sum(w * np.maximum(0.0, m.predict(X_all_s))
                      for m, w in res["fitted_models"])
        preds   = res["calibrator"].predict(preds)
        df.loc[pos_mask, col_name] = np.maximum(0.0, preds)

        # v22: نفس DEF goals scaling في Stage B
        if pos == "DEF" and col_name == "pred_goals":
            col_vals    = df.loc[pos_mask, col_name].values
            cur_mean    = float(np.nanmean(col_vals))
            target_mean = res.get("val_act_mean", 0.088)
            if cur_mean > target_mean * 1.40:
                scale = float(np.clip(target_mean / cur_mean, 0.10, 1.0))
                df.loc[pos_mask, col_name] = col_vals * scale

    if cs_res is not None:
        model     = cs_res["fitted_model"]
        pre       = cs_res["pre"]
        feat_cols = cs_res["feat_cols"]
        team_pred = _dedup_to_team_level(df)
        X_team    = team_pred[[c for c in feat_cols if c in team_pred.columns]]
        X_team    = X_team.reindex(columns=feat_cols, fill_value=0)
        X_team    = enforce_numeric_dtypes(X_team, [])
        raw_probs = model.predict_proba(pre.transform(X_team))[:, 1]
        team_pred["pred_clean_sheets"] = np.clip(raw_probs, 0.0, 0.90)
        df = df.merge(team_pred[[TEAM_COL, "season", "gameweek", "pred_clean_sheets"]],
                      on=[TEAM_COL, "season", "gameweek"], how="left", suffixes=("_old", ""))
        if "pred_clean_sheets_old" in df.columns:
            df.drop(columns=["pred_clean_sheets_old"], inplace=True)

    for col in ["pred_goals", "pred_assists", "pred_clean_sheets"]:
        if col in df.columns:
            df[col] = df[col].fillna(
                df.groupby("position")[col].transform("median")).fillna(0.0)

    for col in ["pred_goals", "pred_assists"]:
        if col in df.columns:
            log.info("inject | %s mean=%.4f", col, df[col].mean())
    return df


def train_points_model(df_with_preds: pd.DataFrame, position: str,
                        run_damage_scan: bool = True) -> Optional[dict]:
    log.info("TRAINING | pos=%-4s target=target_points", position)

    ndcg_k = GW_NDCG_K_PTS
    data   = _prepare_data(
        df_with_preds, TARGET_POINTS, position,
        drop_override=POINTS_BASE_DROP,
        min_avg_minutes=POINTS_MIN_AVG_MINUTES,
        ndcg_k=ndcg_k,
        run_damage_scan=run_damage_scan,
    )
    if data is None:
        return None

    pts_features = [c for c in ["pred_goals", "pred_assists", "pred_clean_sheets"]
                    if c in data["X_tr"].columns]
    if pts_features:
        means = {c: float(data["X_tr"][c].mean()) for c in pts_features}
        log.info("[%s][target_points] pred_* means=%s", position, means)
    else:
        log.warning("[%s][target_points] pred_* NOT in features!", position)

    ens = train_ensemble(
        data["X_tr"], data["y_tr"],
        data["X_v"],  data["y_v"],
        data["X_te"], data["sw"],
        target_type="points",
        max_depth_cap=None,
        run_tuning=True,
    )
    # v11: الـ PlattCalibrator الجديد بيعالج الـ mean bias مباشرة

    # v9: مافيش power-law، مافيش enforce_spread
    # الموديل بيتعلم الأرقام الصح مباشرة
    pred_tr = np.maximum(0.0, ens["pred_tr"])
    pred_v  = np.maximum(0.0, ens["pred_v"])
    pred_te = np.maximum(0.0, ens["pred_te"])

    summary = print_training_result(
        pos=position, tgt=TARGET_POINTS, data=data,
        pred_tr=pred_tr, pred_v=pred_v, pred_te=pred_te,
        n_feat_raw=data["n_feat_raw"], n_feat_kept=data["n_feat_kept"],
        ndcg_k=ndcg_k,
    )

    return {
        "position": position, "target": TARGET_POINTS,
        "pre": ens["pre"],
        "fitted_models": [(m, w) for (_, m), w in ens["fitted_models"]],
        "calibrator": ens["calibrator"],
        "pred_tr": pred_tr, "pred_v": pred_v, "pred_te": pred_te,
        "data": data, "summary": summary,
    }


# ══════════════════════════════════════════════════════════════════════════════
# 16. RUN ALL
# ══════════════════════════════════════════════════════════════════════════════

def run_all_positions(df: pd.DataFrame, run_damage_scan: bool = True) -> tuple:
    results = {}

    # Stage A: Goals & Assists
    for position in POSITIONS:
        if position == "GKP":
            continue
        for target in [TARGET_GOALS, TARGET_ASSISTS]:
            res = train_position_target(df, target, position,
                                        run_damage_scan=run_damage_scan)
            results[(position, target)] = res

    # CS
    cs_res = train_team_cs(df, run_damage_scan=False)
    results[("TEAM", TARGET_CS)] = cs_res

    # Stage B: Points
    log.info("STAGE B | Building target_points and injecting predictions")
    df_pts        = build_target_points(df)
    df_with_preds = inject_predicted_components(df_pts, results, cs_res=cs_res)

    log.info("STAGE B | Training target_points for all positions")
    for position in POSITIONS:
        pts_res = train_points_model(df_with_preds, position,
                                     run_damage_scan=run_damage_scan)
        results[(position, TARGET_POINTS)] = pts_res

    summary_rows = [res["summary"] for res in results.values()
                    if res is not None and "summary" in res]
    if summary_rows:
        print_consolidated_summary(summary_rows)

    n_ok = sum(1 for v in results.values() if v is not None)
    log.info("Training complete | %d / %d models trained.", n_ok, len(results))
    return results, df_with_preds


# ══════════════════════════════════════════════════════════════════════════════
# 17. FINAL DATAFRAME
# ══════════════════════════════════════════════════════════════════════════════

def build_final_df(df_engineered: pd.DataFrame, results: dict,
                    df_with_preds: pd.DataFrame = None) -> pd.DataFrame:
    """
    v9: بسيطة — بس بنأخذ الـ predictions من الـ ensemble + calibrator.
    مفيش enforce_spread، مفيش softrank، مفيش power-law.
    الـ hard cap بس كـ sanity check.
    """
    final_df = df_engineered.copy()
    for col in ["pred_goals", "pred_assists", "pred_clean_sheets", "pred_points"]:
        final_df[col] = np.nan

    gkp_mask = final_df["position"] == "GKP"
    final_df.loc[gkp_mask, "pred_goals"]   = 0.0
    final_df.loc[gkp_mask, "pred_assists"] = 0.0

    # Goals & Assists
    for (pos, tgt), res in results.items():
        if res is None or pos == "TEAM":
            continue
        col_name = {TARGET_GOALS: "pred_goals", TARGET_ASSISTS: "pred_assists"}.get(tgt)
        if not col_name or pos == "GKP":
            continue
        if not res.get("fitted_models"):
            continue

        pos_mask = final_df["position"] == pos
        if not pos_mask.any():
            continue

        drop_local = BASE_DROP + [TARGET_GOALS, TARGET_ASSISTS, TARGET_CS,
                                   "target_bonus", "target_def_contribution", TARGET_POINTS]
        X_all   = align_columns(get_X(final_df[pos_mask], drop_local), res["data"]["X_tr"])
        X_all   = enforce_numeric_dtypes(X_all, [])
        X_all_s = res["pre"].transform(X_all)
        preds   = sum(w * np.maximum(0.0, m.predict(X_all_s))
                      for m, w in res["fitted_models"])
        preds   = res["calibrator"].predict(preds)
        preds   = np.maximum(0.0, preds)

        # Hard cap فقط
        hard_cap = (POSITION_GOAL_CAPS.get(pos, 2.5) if tgt == TARGET_GOALS
                    else POSITION_ASSIST_CAPS.get(pos, 2.2))
        preds = np.clip(preds, 0.0, hard_cap)

        final_df.loc[pos_mask, col_name] = preds
        log.info("final_df | %-4s | %-15s | mean=%.4f max=%.4f",
                 pos, tgt, float(np.nanmean(preds)), float(np.nanmax(preds)))

        # v22: DEF goals ÷2 — آخر خط دفاع ضد الـ inflation المزمنة
        # بعد كل الـ calibration والـ ratio_scale، لو لسه mean > 2× val_act_mean
        # نقسم على 2 (هذا بيحافظ على الـ ranking تماماً)
        # val_act_mean ≈ 0.088 → target mean ≈ 0.088
        # لو mean(preds) > 0.176 (x2) → نقسم على 2
        if pos == "DEF" and tgt == TARGET_GOALS:
            cur_mean    = float(np.nanmean(preds))
            target_mean = res.get("val_act_mean", 0.088)
            if cur_mean > target_mean * 1.40:   # لو لسه inflated > 40%
                scale = target_mean / cur_mean
                scale = float(np.clip(scale, 0.10, 1.0))
                final_df.loc[pos_mask, col_name] = preds * scale
                log.info(
                    "final_df | DEF goals SCALE | cur_mean=%.4f target=%.4f scale=%.4f",
                    cur_mean, target_mean, scale)

    # Clean Sheets
    cs_res = results.get(("TEAM", TARGET_CS))
    if cs_res is not None:
        model     = cs_res["fitted_model"]
        pre       = cs_res["pre"]
        feat_cols = cs_res["feat_cols"]
        team_pred = _dedup_to_team_level(final_df)
        X_team    = team_pred[[c for c in feat_cols if c in team_pred.columns]]
        X_team    = X_team.reindex(columns=feat_cols, fill_value=0)
        X_team    = enforce_numeric_dtypes(X_team, [])
        probs     = model.predict_proba(pre.transform(X_team))[:, 1]
        probs     = np.clip(probs, 0.0, 0.90)
        team_pred["pred_clean_sheets"] = probs
        final_df = final_df.merge(
            team_pred[[TEAM_COL, "season", "gameweek", "pred_clean_sheets"]],
            on=[TEAM_COL, "season", "gameweek"], how="left", suffixes=("_old", ""))
        if "pred_clean_sheets_old" in final_df.columns:
            final_df.drop(columns=["pred_clean_sheets_old"], inplace=True)
        log.info("final_df | CS | mean=%.4f", float(final_df["pred_clean_sheets"].mean()))

    # Points
    for position in POSITIONS:
        pts_res = results.get((position, TARGET_POINTS))
        if pts_res is None or not pts_res.get("fitted_models"):
            continue
        pos_mask = final_df["position"] == position
        if not pos_mask.any():
            continue

        X_pts = align_columns(
            get_X(final_df[pos_mask], POINTS_BASE_DROP + [TARGET_POINTS]),
            pts_res["data"]["X_tr"])
        X_pts   = enforce_numeric_dtypes(X_pts, [])
        X_pts_s = pts_res["pre"].transform(X_pts)
        preds   = sum(w * np.maximum(0.0, m.predict(X_pts_s))
                      for m, w in pts_res["fitted_models"])
        preds   = pts_res["calibrator"].predict(preds)
        preds   = np.maximum(0.0, preds)

        # Hard cap فقط
        hard_cap = POSITION_POINTS_HARD_CAPS.get(position, 25.0)
        preds = np.clip(preds, 0.0, hard_cap)

        final_df.loc[pos_mask, "pred_points"] = preds
        log.info("final_df | %-4s | target_points | mean=%.4f max=%.4f",
                 position, float(np.nanmean(preds)), float(np.nanmax(preds)))

    # Residuals
    for tc, pc, rc in [
        (TARGET_GOALS,   "pred_goals",         "residual_goals"),
        (TARGET_ASSISTS, "pred_assists",        "residual_assists"),
        (TARGET_CS,      "pred_clean_sheets",   "residual_clean_sheets"),
        (TARGET_POINTS,  "pred_points",         "residual_points"),
    ]:
        if tc in final_df.columns and pc in final_df.columns:
            final_df[rc] = final_df[tc] - final_df[pc]

    sep = "=" * 65
    print(f"\n{sep}\n  FINAL DataFrame SUMMARY  (v14.0)\n{sep}")
    print(f"  Shape : {final_df.shape}")
    for pc in ["pred_goals", "pred_assists", "pred_clean_sheets", "pred_points"]:
        if pc not in final_df.columns:
            continue
        pf  = final_df[pc].notna().mean() * 100
        mean = float(final_df[pc].mean()) if final_df[pc].notna().any() else float("nan")
        mx   = float(final_df[pc].max())  if final_df[pc].notna().any() else float("nan")
        cv   = (float(final_df[pc].std()) / (mean + 1e-9)
                if final_df[pc].notna().any() and mean > 0 else float("nan"))
        print(f"  {pc:<25} filled={pf:.1f}%  mean={mean:.4f}  max={mx:.4f}  CV={cv:.3f}")
    print(f"{sep}\n")
    return final_df


# ══════════════════════════════════════════════════════════════════════════════
# 18. FEATURE ENGINEERING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def build_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    log.info("raw input | rows=%d cols=%d", len(df_raw), df_raw.shape[1])
    df = fix_price(df_raw)
    log.info("after price repair | rows=%d cols=%d", len(df), df.shape[1])
    df = impute_df(df)
    log.info("after imputation | rows=%d cols=%d", len(df), df.shape[1])
    df = engineer_features(df)
    log.info("after feature engineering | rows=%d cols=%d", len(df), df.shape[1])
    df = enforce_numeric_dtypes(df, BASE_DROP)
    log.info("after dtype enforcement | rows=%d cols=%d", len(df), df.shape[1])
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 19. ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def main(df_raw: pd.DataFrame, run_damage_scan: bool = True) -> tuple:
    df                     = build_features(df_raw)
    results, df_with_preds = run_all_positions(df, run_damage_scan=run_damage_scan)
    final_df               = build_final_df(df, results, df_with_preds=df_with_preds)
    return results, final_df


# ══════════════════════════════════════════════════════════════════════════════
# 20. SAVE RESULTS TO DATABASE
# ══════════════════════════════════════════════════════════════════════════════

def save_results_to_db(final_df: pd.DataFrame, target_gw: int, season: str = CURRENT_SEASON) -> int:
    """
    Upserts next-gameweek predictions from final_df into the
    prediction_results table.

    Only rows where season == 'next_gameweek' are written — these are
    the inference rows produced by FeatureEngineer for the upcoming GW.

    Returns the number of rows saved.
    """
    from database.db import get_session
    from database.models import PredictionResult

    next_rows = final_df[final_df["season"] == "next_gameweek"].copy()
    if next_rows.empty:
        log.warning("save_results_to_db | no next_gameweek rows found in final_df — nothing saved.")
        return 0

    session = get_session()
    saved   = 0
    try:
        for _, row in next_rows.iterrows():
            pid = int(row["player_id"])

            existing = (
                session.query(PredictionResult)
                .filter_by(player_id=pid, gameweek=target_gw, season=season)
                .first()
            )
            if existing is None:
                existing = PredictionResult(
                    player_id=pid,
                    gameweek=target_gw,
                    season=season,
                )

            existing.pred_goals        = _safe_float(row.get("pred_goals"))
            existing.pred_assists      = _safe_float(row.get("pred_assists"))
            existing.pred_clean_sheets = _safe_float(row.get("pred_clean_sheets"))
            existing.pred_points       = _safe_float(row.get("pred_points"))
            existing.position          = str(row.get("position", "")) or None
            existing.team_id           = _safe_int(row.get("team_id"))
            existing.price             = _safe_float(row.get("price"))
            # is_home / has_fixture may not exist in every version of the features
            existing.is_home           = _safe_bool(row.get("is_home"))
            existing.has_fixture       = _safe_bool(row.get("has_fixture"))

            session.merge(existing)
            saved += 1

        session.commit()
        log.info("save_results_to_db | saved %d predictions for GW%d.", saved, target_gw)
    except Exception as exc:
        session.rollback()
        log.error("save_results_to_db | error: %s", exc)
        raise
    finally:
        session.close()

    return saved


def _safe_float(val) -> Optional[float]:
    try:
        f = float(val)
        return None if np.isnan(f) or np.isinf(f) else round(f, 6)
    except (TypeError, ValueError):
        return None


def _safe_int(val) -> Optional[int]:
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _safe_bool(val) -> Optional[bool]:
    if val is None:
        return None
    try:
        return bool(int(val))
    except (TypeError, ValueError):
        return None


# ── Run (import-safe guard) ───────────────────────────────────────────────────
# This block only runs when model.py is executed directly (python model.py).
# When imported by main.py, it is skipped automatically.
if __name__ == "__main__":
    # Quick smoke-test: assumes `df` is already in the environment
    # (e.g. passed from a notebook or interactive session).
    import sys
    if "df" not in dir():
        log.error("No 'df' variable found. Pass your features DataFrame as 'df'.")
        sys.exit(1)
    df_engineered          = build_features(df)          # noqa: F821
    results, df_with_preds = run_all_positions(df_engineered, run_damage_scan=True)
    final_df               = build_final_df(df_engineered, results, df_with_preds=df_with_preds)