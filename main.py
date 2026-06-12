"""
main.py — FPLytics Auto Pipeline
==================================

الـ pipeline بيعمل الآتي تلقائياً:

  1. يتحقق من آخر جولة مكتملة في الـ DB.
  2. لو في جولة جديدة مكملتش بياناتها بعد — يسحب الداتا من FPL API.
  3. يبني الـ features.
  4. يدرب الـ models.
  5. يحفظ توقعات الجولة الجاية في جدول prediction_results.

يُشغَّل بأمر:  python main.py
"""

import sys
import pandas as pd
from loguru import logger

from database.db import init_db, migrate_db, get_session
from database.models import PlayerGameweekStats, Fixture, PredictionResult

from data_pipeline.data_processor import DataProcessor
from data_pipeline.data_merger import PlayerDataMerger
from data_pipeline.all_matches_processor import FPLAllMatchesProcessor
from data_pipeline.feature_engineer import FeatureEngineer

from model import main as run_model, save_results_to_db

CURRENT_SEASON = "2025-26"


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _get_db_last_finished_gw(session) -> int:
    """أعلى GW مكتمل (finished=True) في جدول الـ fixtures."""
    row = (
        session.query(Fixture.gameweek)
        .filter(Fixture.finished == True)
        .order_by(Fixture.gameweek.desc())
        .first()
    )
    return row[0] if row else 0


def _get_db_next_gw(session) -> int | None:
    """أدنى GW غير مكتمل — ده هو الجولة الجاية."""
    row = (
        session.query(Fixture.gameweek)
        .filter(Fixture.finished == False)
        .order_by(Fixture.gameweek.asc())
        .first()
    )
    return row[0] if row else None


def _get_db_stats_max_gw(session) -> int:
    """أعلى GW موجود في PlayerGameweekStats للموسم الحالي."""
    row = (
        session.query(PlayerGameweekStats.gameweek)
        .filter(PlayerGameweekStats.season == CURRENT_SEASON)
        .order_by(PlayerGameweekStats.gameweek.desc())
        .first()
    )
    return row[0] if row else 0


def _prediction_exists(session, target_gw: int) -> bool:
    """هل عندنا predictions محفوظة لهذه الجولة؟"""
    count = (
        session.query(PredictionResult)
        .filter(
            PredictionResult.gameweek == target_gw,
            PredictionResult.season == CURRENT_SEASON,
        )
        .count()
    )
    return count > 0


def _data_is_stale(last_finished_gw: int, stats_max_gw: int) -> bool:
    """
    الداتا ناقصة لو آخر جولة مكتملة في الـ fixtures أعلى من
    آخر جولة محفوظة في الـ stats.
    """
    return last_finished_gw > stats_max_gw


# ─── Pipeline Steps ───────────────────────────────────────────────────────────

def step_fetch_data():
    """يسحب كل الداتا من FPL API ويحفظها في الـ DB."""
    logger.info("=== [STEP 1] Fetching fresh data from FPL API ===")
    processor = DataProcessor()
    processor.run_full_pipeline()

    logger.info("=== [STEP 1b] Fetching historical GW data ===")
    processor.run_historical_pipeline()

    logger.info("=== [STEP 1c] Updating player completeness ===")
    PlayerDataMerger().update_all_players_completeness()

    logger.info("=== [STEP 1d] FPL → PlayerAllMatches bridge ===")
    FPLAllMatchesProcessor().run_all()
    logger.success("Data fetch complete.")


def step_build_features() -> pd.DataFrame:
    """يبني feature set كامل ويرجع الـ DataFrame."""
    logger.info("=== [STEP 2] Building feature set ===")
    engineer    = FeatureEngineer()
    features_df = engineer.build_full_feature_set()
    engineer.validate(features_df)

    final_cols = engineer.get_final_feature_columns()
    missing    = [c for c in final_cols if c not in features_df.columns]
    if missing:
        logger.warning(f"Missing {len(missing)} feature cols: {missing[:5]}")
    else:
        logger.success(f"All {len(final_cols)} feature columns present!")

    logger.info(f"Feature set shape: {features_df.shape}")
    logger.info(f"Players: {features_df['player_id'].nunique()}")
    logger.info(f"Seasons: {sorted(features_df['season'].unique())}")
    return features_df


def step_train_and_predict(features_df: pd.DataFrame, target_gw: int) -> pd.DataFrame:
    """يدرب الـ models ويرجع الـ final_df مع الـ predictions."""
    logger.info(f"=== [STEP 3] Training models + predicting GW{target_gw} ===")
    _results, final_df = run_model(features_df, run_damage_scan=True)
    logger.success("Training complete.")
    return final_df


def step_save_predictions(final_df: pd.DataFrame, target_gw: int):
    """يحفظ predictions الجولة الجاية في الـ DB."""
    logger.info(f"=== [STEP 4] Saving predictions for GW{target_gw} ===")
    n = save_results_to_db(final_df, target_gw=target_gw, season=CURRENT_SEASON)
    if n > 0:
        logger.success(f"Saved {n} player predictions for GW{target_gw}.")
    else:
        logger.warning("No predictions were saved — check next_gameweek rows in final_df.")


# ─── Main ─────────────────────────────────────────────────────────────────────

def run_pipeline(force_fetch: bool = False, force_train: bool = False):
    """
    Auto pipeline:
      - force_fetch=True  → يسحب الداتا حتى لو الـ DB محدث
      - force_train=True  → يدرب حتى لو في predictions موجودة
    """
    logger.info("FPLytics Auto Pipeline starting...")

    # ── DB init ──────────────────────────────────────────────────────────────
    init_db()
    migrate_db()

    session = get_session()
    try:
        last_finished_gw = _get_db_last_finished_gw(session)
        stats_max_gw     = _get_db_stats_max_gw(session)
        target_gw        = _get_db_next_gw(session)
        already_predicted = target_gw is not None and _prediction_exists(session, target_gw)
    finally:
        session.close()

    logger.info(
        f"DB status | last_finished_gw={last_finished_gw} | "
        f"stats_max_gw={stats_max_gw} | next_gw={target_gw} | "
        f"already_predicted={already_predicted}"
    )

    # ── Decide whether to fetch ───────────────────────────────────────────────
    need_fetch = force_fetch or _data_is_stale(last_finished_gw, stats_max_gw)

    if need_fetch:
        logger.info("Data is stale or force_fetch=True — fetching fresh data...")
        step_fetch_data()

        # Re-read DB state after fetch
        session = get_session()
        try:
            last_finished_gw  = _get_db_last_finished_gw(session)
            stats_max_gw      = _get_db_stats_max_gw(session)
            target_gw         = _get_db_next_gw(session)
            already_predicted = target_gw is not None and _prediction_exists(session, target_gw)
        finally:
            session.close()

        logger.info(
            f"Post-fetch | last_finished_gw={last_finished_gw} | "
            f"stats_max_gw={stats_max_gw} | next_gw={target_gw}"
        )
    else:
        logger.info("DB data is up-to-date — skipping fetch.")

    # ── Guard: no upcoming GW ────────────────────────────────────────────────
    if target_gw is None:
        logger.warning("No upcoming gameweek found in fixtures. Nothing to predict.")
        logger.info("Tip: run step_fetch_data() manually then retry.")
        return

    # ── Decide whether to train ───────────────────────────────────────────────
    if already_predicted and not force_train:
        logger.success(
            f"Predictions for GW{target_gw} already exist in DB. "
            "Use force_train=True to retrain."
        )
        return

    # ── Feature engineering ───────────────────────────────────────────────────
    features_df = step_build_features()

    if features_df.empty:
        logger.error("Feature set is empty — aborting. Check DB data.")
        sys.exit(1)

    # ── Training & prediction ─────────────────────────────────────────────────
    final_df = step_train_and_predict(features_df, target_gw)

    # ── Save ──────────────────────────────────────────────────────────────────
    step_save_predictions(final_df, target_gw)

    logger.success(f"Pipeline complete! GW{target_gw} predictions saved to DB.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="FPLytics Auto Pipeline")
    parser.add_argument(
        "--force-fetch",
        action="store_true",
        help="Force re-fetch data from FPL API even if DB is up-to-date",
    )
    parser.add_argument(
        "--force-train",
        action="store_true",
        help="Force re-train and overwrite existing predictions",
    )
    args = parser.parse_args()

    run_pipeline(force_fetch=args.force_fetch, force_train=args.force_train)