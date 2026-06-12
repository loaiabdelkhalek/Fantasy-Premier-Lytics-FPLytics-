from __future__ import annotations

import warnings
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from loguru import logger
from sqlalchemy import func
from sqlalchemy.exc import OperationalError

from database.db import get_session
from database.models import (
    Fixture,
    Player,
    PlayerAllMatches,
    PlayerGameweekStats,
    Team,
)

warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)


# ─── Constants ────────────────────────────────────────────────────────────────

CURRENT_SEASON = "2025-26"

# Maps each training season → which season's stats are the "prior season" baseline.
# If the mapped season is not in the DB, the row gets NaN baseline (safe — no leakage).
BASELINE_SEASON_MAP: Dict[str, str] = {
    "2021-22":       "2020-21",
    "2022-23":       "2021-22",   # no 2021-22 data in DB → NaN
    "2023-24":       "2022-23",   # data present if user adds 2022-23 to SEASONS ✓
    "2024-25":       "2023-24",   # data present if user adds 2023-24 to SEASONS
    "2025-26":       "2024-25",   # primary — 2024-25 is in DB ✓
    "next_gameweek": "2024-25",   # same as current season
}

FORM_DECAY_WEIGHTS = [0.30, 0.25, 0.20, 0.15, 0.10]
FORM_WINDOW        = len(FORM_DECAY_WEIGHTS)

MOMENTUM_SHORT = 3
MOMENTUM_LONG  = 7

STARTER_MIN_THRESHOLD = 60
LOW_SAMPLE_THRESHOLD  = 3

POSITION_AVG = {
    "points":           {"GKP": 4.2, "DEF": 4.5, "MID": 5.1, "FWD": 4.8},
    "goals":            {"GKP": 0.0, "DEF": 0.1, "MID": 0.2, "FWD": 0.4},
    "assists":          {"GKP": 0.0, "DEF": 0.1, "MID": 0.2, "FWD": 0.2},
    "bonus":            {"GKP": 0.3, "DEF": 0.4, "MID": 0.5, "FWD": 0.5},
    "clean_sheets":     {"GKP": 0.4, "DEF": 0.4, "MID": 0.1, "FWD": 0.0},
    "def_contribution": {"GKP": 0.5, "DEF": 0.5, "MID": 0.1, "FWD": 0.0},
    "minutes":          {"GKP": 75.0,"DEF": 72.0,"MID": 68.0,"FWD": 65.0},
}

FORM_STATS = [
    "goals", "assists", "points",
    "clean_sheets", "def_contribution", "minutes",
]

# xG / xA weighted form — weights: most-recent match = 5, oldest = 1
XG_FORM_WEIGHTS = [5, 4, 3, 2, 1]   # index 0 = most recent match
XG_FORM_WINDOW  = len(XG_FORM_WEIGHTS)

# Extended 10-match form weights — most-recent match = 10, decreasing fast then tapering
# [10, 8, 6, 5, 4, 3, 2, 1.5, 1, 0.5]  → total = 41.0
EXTENDED_FORM_WEIGHTS: list[float] = [10, 8, 6, 5, 4, 3, 2, 1.5, 1, 0.5]
EXTENDED_FORM_WINDOW: int          = len(EXTENDED_FORM_WEIGHTS)   # 10

# FPL creativity threshold used as a "big chance created" proxy.
# A creativity score > this in a single match is treated as producing a big chance.
BIG_CHANCE_CREATIVITY_THRESHOLD = 30.0

# NaN-filled baseline dict returned when no prior-season data is available.
_EMPTY_BASELINE = {k: np.nan for k in [
    "last_season_points","last_season_goals",
    "last_season_bonus","last_season_minutes","last_season_cs",
    "goals_per90_last_season","assists_per90_last_season",
    "points_per90_last_season","bonus_per90_last_season",
]}

_DEFAULT_TEAM_STRENGTH = {
    "team_attack_strength": 1.3, "team_defense_strength": 1.3,
}


# ─── Pure helpers ─────────────────────────────────────────────────────────────

def _decay_weighted_sum(values: list, weights: list) -> float:
    n = min(len(values), len(weights))
    if n == 0:
        return 0.0
    v, w = values[:n], weights[:n]
    total = sum(w)
    return sum(vi * wi for vi, wi in zip(v, w)) / total if total else 0.0


def _linear_slope(values: list) -> float:
    if len(values) < 2:
        return 0.0
    x = np.arange(len(values), dtype=float)
    y = np.array(values, dtype=float)
    mask = ~np.isnan(y)
    if mask.sum() < 2:
        return 0.0
    return float(np.polyfit(x[mask], y[mask], 1)[0])


def _pos_fallback(stat: str, pos: str) -> float:
    return POSITION_AVG.get(stat, {}).get(pos, 0.0)



# ─── FeatureEngineer ──────────────────────────────────────────────────────────

class FeatureEngineer:

    # ────────────────────── Data Loading ──────────────────────────────────────

    def _load_players(self) -> pd.DataFrame:
        session = get_session()
        try:
            rows = session.query(
                Player.id, Player.name, Player.position,
                Player.team_id, Player.price,
                Player.selected_by_pct, Player.status,
                Player.data_completeness,
            ).filter(Player.fpl_id.isnot(None)).all()
            return pd.DataFrame(rows, columns=[
                "player_id","name","position","team_id",
                "price","selected_by_pct","status","data_completeness",
            ])
        finally:
            session.close()

    def _load_fpl_matches(self) -> pd.DataFrame:
        """
        BUG 2 FIX: try/except instead of hasattr for xg/xa columns.
        """
        session = get_session()
        base_cols = [
            PlayerAllMatches.player_id, PlayerAllMatches.match_date,
            PlayerAllMatches.season,    PlayerAllMatches.gameweek,
            PlayerAllMatches.was_home,  PlayerAllMatches.opponent_id,
            PlayerAllMatches.minutes,   PlayerAllMatches.goals_scored,
            PlayerAllMatches.assists,   PlayerAllMatches.clean_sheets,
            PlayerAllMatches.goals_conceded, PlayerAllMatches.saves,
            PlayerAllMatches.def_contribution, PlayerAllMatches.total_points,
            PlayerAllMatches.bonus,     PlayerAllMatches.ict_index,
        ]
        base_names = [
            "player_id","match_date","season","gameweek","was_home","opponent_id",
            "minutes","goals","assists","clean_sheets","goals_conceded","saves",
            "def_contribution","points","bonus","ict_index",
        ]
        try:
            try:
                rows = (
                    session.query(*(base_cols + [PlayerAllMatches.xg, PlayerAllMatches.xa]))
                    .filter(PlayerAllMatches.source == "fpl")
                    .all()
                )
                df = pd.DataFrame(rows, columns=base_names + ["xg", "xa"])
                logger.debug("xg/xa columns loaded ✓")
            except (OperationalError, AttributeError) as e:
                session.rollback()
                logger.warning(
                    f"xg/xa not in DB ({type(e).__name__}). "
                    "Run migrate_db() then FPLAllMatchesProcessor. Falling back to 0.0."
                )
                rows = (
                    session.query(*base_cols)
                    .filter(PlayerAllMatches.source == "fpl")
                    .all()
                )
                df = pd.DataFrame(rows, columns=base_names)
                df["xg"] = 0.0
                df["xa"] = 0.0

            df["match_date"] = pd.to_datetime(df["match_date"])
            df = df.sort_values(["player_id","match_date"]).reset_index(drop=True)
            return df
        finally:
            session.close()

    def _load_all_baselines(self) -> Dict[str, pd.DataFrame]:
        """
        BUG 3 FIX: load aggregated stats for EVERY season in PlayerGameweekStats.
        Returns {season → DataFrame indexed by player_id}.
        _build_row uses BASELINE_SEASON_MAP to pick the right season.
        """
        session = get_session()
        try:
            rows = session.query(
                PlayerGameweekStats.season,
                PlayerGameweekStats.player_id,
                func.sum(PlayerGameweekStats.total_points).label("pts"),
                func.sum(PlayerGameweekStats.goals_scored).label("goals"),
                func.sum(PlayerGameweekStats.assists).label("assists"),
                func.sum(PlayerGameweekStats.bonus).label("bonus"),
                func.sum(PlayerGameweekStats.minutes).label("minutes"),
                func.sum(PlayerGameweekStats.clean_sheets).label("cs"),
            ).group_by(
                PlayerGameweekStats.season,
                PlayerGameweekStats.player_id,
            ).all()
        finally:
            session.close()

        if not rows:
            return {}

        raw = pd.DataFrame(rows, columns=[
            "season","player_id","pts","goals","assists","bonus","minutes","cs",
        ])

        all_baselines: Dict[str, pd.DataFrame] = {}
        for season, grp in raw.groupby("season"):
            g = grp.copy()
            safe_min = g["minutes"].replace(0, np.nan)
            g["goals_per90"]   = (g["goals"]   / safe_min * 90).round(4)
            g["assists_per90"] = (g["assists"]  / safe_min * 90).round(4)
            g["points_per90"]  = (g["pts"]      / safe_min * 90).round(4)
            g["bonus_per90"]   = (g["bonus"]    / safe_min * 90).round(4)
            g = g.rename(columns={
                "pts":    "last_season_points",
                "goals":  "last_season_goals",
                "assists":"last_season_assists",
                "bonus":  "last_season_bonus",
                "minutes":"last_season_minutes",
                "cs":     "last_season_cs",
                "goals_per90":   "goals_per90_last_season",
                "assists_per90": "assists_per90_last_season",
                "points_per90":  "points_per90_last_season",
                "bonus_per90":   "bonus_per90_last_season",
            }).drop(columns=["season"]).set_index("player_id")
            all_baselines[season] = g

        logger.info(f"Baselines available for seasons: {sorted(all_baselines.keys())}")
        return all_baselines

    def _get_baseline_for_row(
        self, pid: int, row_season: str, all_baselines: Dict[str, pd.DataFrame]
    ) -> dict:
        """
        Season-aware baseline lookup with nearest-available fallback.

        Priority:
          1. BASELINE_SEASON_MAP exact prior season (e.g. 2025-26 → 2024-25).
          2. If that season is not in DB, fall back to the most-recent season
             in all_baselines that is still OLDER than row_season.
             Example: 2024-25 wants 2023-24 → not in DB → uses 2022-23 ✓
          3. If nothing is available, return NaN baseline (no leakage).
        """
        bl_season = BASELINE_SEASON_MAP.get(row_season)
        if not bl_season:
            return _EMPTY_BASELINE.copy()

        bl_df = all_baselines.get(bl_season)

        # ── Fallback: use nearest available older season ───────────────────
        if bl_df is None:
            available_prior = sorted(
                s for s in all_baselines
                if s < row_season and s != row_season
            )
            if available_prior:
                bl_season = available_prior[-1]   # most-recent that is still prior
                bl_df = all_baselines.get(bl_season)

        if bl_df is None or pid not in bl_df.index:
            return _EMPTY_BASELINE.copy()
        bl = bl_df.loc[pid]
        return {k: bl.get(k, np.nan) for k in _EMPTY_BASELINE}

    def _load_gw_price_lookup(self) -> Dict[tuple, float]:
        """
        BUG 4 FIX: returns {(player_id, season, gameweek): price}
        from PlayerGameweekStats.value (price stored by FPL API per GW).
        """
        session = get_session()
        try:
            rows = session.query(
                PlayerGameweekStats.player_id,
                PlayerGameweekStats.season,
                PlayerGameweekStats.gameweek,
                PlayerGameweekStats.value,
            ).filter(
                PlayerGameweekStats.value.isnot(None),
                PlayerGameweekStats.value > 0,
            ).all()
            return {(r.player_id, r.season, r.gameweek): float(r.value) for r in rows}
        finally:
            session.close()

    def _load_gw_selected_pct_lookup(self) -> Dict[tuple, float]:
        """
        Returns {(player_id, season, gameweek): selected_by_pct} from
        PlayerGameweekStats.selected_by_pct (stored per-GW by FPL API
        and vaastav CSV).

        Falls back to an empty dict if the column doesn't exist yet
        (migrate_db() not yet run).  The caller then uses the static
        Player.selected_by_pct as a graceful degradation.
        """
        session = get_session()
        try:
            try:
                rows = session.query(
                    PlayerGameweekStats.player_id,
                    PlayerGameweekStats.season,
                    PlayerGameweekStats.gameweek,
                    PlayerGameweekStats.selected_by_pct,
                ).filter(
                    PlayerGameweekStats.selected_by_pct.isnot(None),
                    PlayerGameweekStats.selected_by_pct > 0,
                ).all()
                return {
                    (r.player_id, r.season, r.gameweek): float(r.selected_by_pct)
                    for r in rows
                }
            except Exception:
                session.rollback()
                logger.warning(
                    "selected_by_pct column missing from PlayerGameweekStats — "
                    "run migrate_db(). Falling back to static Player.selected_by_pct."
                )
                return {}
        finally:
            session.close()

    def _load_gw_transfers_lookup(self) -> Dict[tuple, tuple]:
        """
        Returns raw per-GW transfer data: {(player_id, season, gameweek): (transfers_in, transfers_out)}.

        BUG FIX (3 issues fixed here):
        ─────────────────────────────
        1. OLD CODE computed form INSIDE this function, then stored (form, 0.0).
           That means transfers_out was ALWAYS 0 in every downstream calculation.
           FIX: return raw (transfers_in, transfers_out); form is computed in
           _precompute_transfer_ownership_form where it belongs.

        2. OLD CODE did double-averaging: _load computed form → _form_for
           averaged those already-averaged values again → wrong math.
           FIX: raw values here, single weighted avg in _form_for.

        3. OLD FILTER only guarded transfers_in.isnot(None), so rows where
           transfers_in=NULL but transfers_out has data were silently dropped.
           FIX: keep any row where at least one field is not NULL.
        """
        from sqlalchemy import or_
        session = get_session()
        try:
            rows = session.query(
                PlayerGameweekStats.player_id,
                PlayerGameweekStats.season,
                PlayerGameweekStats.gameweek,
                PlayerGameweekStats.transfers_in,
                PlayerGameweekStats.transfers_out,
            ).filter(
                or_(
                    PlayerGameweekStats.transfers_in.isnot(None),
                    PlayerGameweekStats.transfers_out.isnot(None),
                )
            ).all()

            result = {
                (r.player_id, r.season, r.gameweek): (
                    float(r.transfers_in  or 0),
                    float(r.transfers_out or 0),
                )
                for r in rows
            }
            logger.info(f"Transfers lookup loaded: {len(result)} GW rows.")
            return result

        finally:
            session.close()

    def _load_creativity_threat(self) -> Dict[tuple, tuple]:
        """
        Returns {(player_id, season, gameweek): (creativity, threat)}
        from PlayerGameweekStats.

        Used to augment matches_df with creativity/threat columns before
        calling _build_advanced_form_features().
        creativity → proxy for key passes / chances created
        threat     → proxy for shots on target
        """
        session = get_session()
        try:
            rows = session.query(
                PlayerGameweekStats.player_id,
                PlayerGameweekStats.season,
                PlayerGameweekStats.gameweek,
                PlayerGameweekStats.creativity,
                PlayerGameweekStats.threat,
            ).all()
            return {
                (r.player_id, r.season, r.gameweek): (
                    float(r.creativity or 0.0),
                    float(r.threat     or 0.0),
                )
                for r in rows
            }
        finally:
            session.close()

    def _load_team_goals_lookup(self) -> Dict[tuple, int]:
        """
        Returns {(opponent_team_id, was_home: bool, match_date): team_goals_against_opponent}

        Allows us to compute 'how many goals did the OPPONENT concede' for
        each past match — i.e. how many goals did the player's own team score.

        Key construction (from Fixture):
          (away_team_id, True,  date) → home_score   (home team scored N vs away)
          (home_team_id, False, date) → away_score   (away team scored N vs home)
        """
        session = get_session()
        try:
            fixtures = (
                session.query(Fixture)
                .filter(Fixture.finished == True, Fixture.home_score.isnot(None))
                .all()
            )
            result: Dict[tuple, int] = {}
            for f in fixtures:
                if not f.kickoff_time:
                    continue
                kt = f.kickoff_time
                if hasattr(kt, "tzinfo") and kt.tzinfo is not None:
                    kt = kt.replace(tzinfo=None)
                mdate = kt.date()
                # home team scored f.home_score against away opponent
                result[(f.away_team_id, True,  mdate)] = int(f.home_score or 0)
                # away team scored f.away_score against home opponent
                result[(f.home_team_id, False, mdate)] = int(f.away_score or 0)
            logger.info(f"Team-goals lookup: {len(result)} entries loaded.")
            return result
        finally:
            session.close()

    @staticmethod
    def _compute_debut_seasons(matches_df: pd.DataFrame) -> Dict[int, str]:
        """
        FIX: is_new_player should stay 1 for the entire debut season, not just
        when past_matches is empty.

        Returns {player_id: earliest_season_with_data}.
        Any row where row.season == debut_seasons[player_id] gets is_new_player=1.
        """
        if matches_df.empty:
            return {}
        return (
            matches_df.groupby("player_id")["season"]
            .min()
            .to_dict()
        )

    def _load_fixtures(self) -> pd.DataFrame:
        session = get_session()
        try:
            rows = session.query(
                Fixture.id, Fixture.gameweek,
                Fixture.home_team_id, Fixture.away_team_id,
                Fixture.home_score, Fixture.away_score,
                Fixture.finished,
                Fixture.home_team_difficulty, Fixture.away_team_difficulty,
                Fixture.kickoff_time,
            ).all()
            df = pd.DataFrame(rows, columns=[
                "fixture_id","gameweek","home_team_id","away_team_id",
                "home_score","away_score","finished",
                "home_difficulty","away_difficulty","kickoff_time",
            ])
            df["kickoff_time"] = pd.to_datetime(df["kickoff_time"], errors="coerce", utc=False)
            # Strip timezone so comparisons with match_date (naïve) work cleanly.
            if df["kickoff_time"].dt.tz is not None:
                df["kickoff_time"] = df["kickoff_time"].dt.tz_localize(None)
            return df
        finally:
            session.close()

    # ────────────────────── Team Strength ─────────────────────────────────────

    def _compute_team_strength(self, finished_df: pd.DataFrame) -> Dict[int, dict]:
        """Raw computation from a pre-filtered finished-fixtures DataFrame."""
        if finished_df.empty:
            return {}
        all_teams = set(finished_df["home_team_id"]) | set(finished_df["away_team_id"])
        result: Dict[int, dict] = {}
        for team_id in all_teams:
            home = finished_df[finished_df["home_team_id"] == team_id].sort_values("gameweek")
            away = finished_df[finished_df["away_team_id"] == team_id].sort_values("gameweek")
            all_games = pd.concat([
                home.assign(scored=home["home_score"], conceded=home["away_score"]),
                away.assign(scored=away["away_score"], conceded=away["home_score"]),
            ]).sort_values("gameweek")
            sc_rev = all_games["scored"].fillna(0).tolist()[::-1]
            cn_rev = all_games["conceded"].fillna(0).tolist()[::-1]
            atk = _decay_weighted_sum(sc_rev, FORM_DECAY_WEIGHTS)
            dfn = _decay_weighted_sum(cn_rev, FORM_DECAY_WEIGHTS)
            result[team_id] = {
                "team_attack_strength":  round(atk, 4),
                "team_defense_strength": round(dfn, 4),
            }
        return result

    def _build_team_strength_map(
        self, fixtures_df: pd.DataFrame, before_dt=None
    ) -> Dict[int, dict]:
        """
        BUG 5 FIX: `before_dt` excludes fixtures that hadn't happened yet.
        Pass None to use all finished fixtures (for next_gw inference).
        """
        finished = fixtures_df[
            fixtures_df["finished"] & fixtures_df["home_score"].notna()
        ].copy()
        if before_dt is not None:
            mask = fixtures_df["kickoff_time"].notna() & (fixtures_df["kickoff_time"] < pd.Timestamp(before_dt))
            finished = finished[mask[finished.index]]
        return self._compute_team_strength(finished)

    def _build_team_strength_cache(
        self, fixtures_df: pd.DataFrame, match_dates: list
    ) -> Dict[pd.Timestamp, Dict[int, dict]]:
        """
        BUG 5 FIX: precompute one team_strength_map per unique match_date.
        Each map uses only fixtures that kicked off BEFORE that date.
        Progress logging added — this step is the main silent bottleneck.
        """
        sorted_dates = sorted(set(match_dates))
        total        = len(sorted_dates)
        logger.info(f"Building team strength cache for {total} unique match dates...")
        cache: Dict[pd.Timestamp, Dict[int, dict]] = {}
        for i, dt in enumerate(sorted_dates):
            if (i + 1) % 50 == 0 or (i + 1) == total:
                logger.info(f"  Team strength cache: {i+1}/{total} dates done...")
            cache[dt] = self._build_team_strength_map(fixtures_df, before_dt=dt)
        logger.info(f"Team strength cache built: {len(cache)} date checkpoints.")
        return cache

    def _build_team_cs_lookup(
        self, matches_df: pd.DataFrame, players_df: pd.DataFrame
    ) -> Dict[tuple, int]:
        """
        Returns {(team_id, match_date): clean_sheet (0 or 1)}.
        Built by taking the max clean_sheet value across all players on the same
        team in the same match — if any player recorded a CS it was a team CS.
        """
        if matches_df.empty:
            return {}
        pid_to_tid = players_df.set_index("player_id")["team_id"].to_dict()
        m = matches_df.copy()
        m["_team_id"] = m["player_id"].map(pid_to_tid)
        m = m.dropna(subset=["_team_id", "match_date"])
        m["_date"] = pd.to_datetime(m["match_date"]).dt.date
        team_cs = (
            m.groupby(["_team_id", "_date"])["clean_sheets"]
            .max()
            .reset_index()
        )
        return {
            (int(r["_team_id"]), r["_date"]): int(r["clean_sheets"] or 0)
            for _, r in team_cs.iterrows()
        }

    def _build_team_xg_lookup(
        self, matches_df: pd.DataFrame, players_df: pd.DataFrame
    ) -> Dict[tuple, float]:
        """
        Returns {(team_id, match_date): total_team_xG}
        computed by summing player-level xg for all players on the same team
        in the same match.  Used for opp_xG_against (opponent attack threat).
        """
        if matches_df.empty or "xg" not in matches_df.columns:
            return {}
        pid_to_tid = players_df.set_index("player_id")["team_id"].to_dict()
        m = matches_df.copy()
        m["_team_id"] = m["player_id"].map(pid_to_tid)
        m = m.dropna(subset=["_team_id", "match_date"])
        m["_date"] = pd.to_datetime(m["match_date"]).dt.date
        team_xg = (
            m.groupby(["_team_id", "_date"])["xg"]
            .sum()
            .reset_index()
        )
        return {
            (int(r["_team_id"]), r["_date"]): float(r["xg"])
            for _, r in team_xg.iterrows()
        }

    @staticmethod
    def _build_availability_features(
        player_row: pd.Series, is_historical: bool = True
    ) -> dict:
        """
        chance_of_playing (0–100): estimated probability of appearing in the next match.
        is_available (0/1): 1 if player is not injured/suspended/absent.

        For historical rows the player actually played → always 100 / 1 (no leakage).
        For next_gameweek rows we use the current Player.status field:
          'a'       → 100%, available
          'd'       → 50%, doubtful
          'i'/'s'   →   0%, injured / suspended
          'n'       →   0%, not in squad
          otherwise → 75%, assume fit (unknown status)
        """
        if is_historical:
            return {"chance_of_playing": 100.0, "is_available": 1}
        status = str(player_row.get("status") or "a").lower().strip()
        if status in ("a", ""):
            return {"chance_of_playing": 100.0, "is_available": 1}
        elif status == "d":
            return {"chance_of_playing": 50.0,  "is_available": 0}
        elif status in ("i", "s", "n"):
            return {"chance_of_playing": 0.0,   "is_available": 0}
        else:
            return {"chance_of_playing": 75.0,  "is_available": 1}

    @staticmethod
    def _compute_days_since_last_start(
        past_matches: pd.DataFrame, current_date
    ) -> float:
        """
        Number of days between the most-recent match where the player started
        (minutes >= STARTER_MIN_THRESHOLD) and current_date.
        Returns -1.0 if the player has no start in past_matches (debut / no data).
        """
        if past_matches.empty or current_date is None:
            return -1.0
        starts = past_matches[past_matches["minutes"] >= STARTER_MIN_THRESHOLD]
        if starts.empty:
            return -1.0
        last_start = pd.to_datetime(starts["match_date"].max())
        current_dt = pd.to_datetime(current_date)
        diff = (current_dt - last_start).days
        return float(diff) if diff >= 0 else -1.0

    # ────────────────────── Feature Builders ──────────────────────────────────

    def _build_form_features(self, matches: pd.DataFrame, pos: str) -> dict:
        feats = {}
        for stat in FORM_STATS:
            if stat not in matches.columns:
                feats[f"form_{stat}"] = _pos_fallback(stat, pos)
                continue
            vals = matches[stat].tolist()[::-1]
            feats[f"form_{stat}"] = round(_decay_weighted_sum(vals, FORM_DECAY_WEIGHTS), 4)
        return feats

    def _build_momentum_features(self, matches: pd.DataFrame) -> dict:
        feats = {}
        for stat in ["points", "goals", "assists"]:
            if stat not in matches.columns:
                feats[f"momentum_{stat}"] = 0.0
                continue
            vals  = matches[stat].tolist()[::-1]
            short = vals[:MOMENTUM_SHORT]
            long_ = vals[:MOMENTUM_LONG]
            feats[f"momentum_{stat}"] = round(float(
                (np.nanmean(short) if short else 0.0) -
                (np.nanmean(long_) if long_ else 0.0)
            ), 4)
        return feats

    def _build_status_features(
        self, player_row: pd.Series, matches: pd.DataFrame,
        is_debut_season: bool = False,
    ) -> dict:
        n = len(matches)
        if n == 0:
            return {
                "avg_minutes": 0.0,
                "started_last_match": 0,
                "sub_on_rate": 0.0,
            }
        mins = matches["minutes"].tolist()
        subs = sum(1 for m in mins if 0 < m < STARTER_MIN_THRESHOLD)
        return {
            "avg_minutes":         round(float(np.mean(mins)), 2),
            "started_last_match":  int(mins[-1] >= STARTER_MIN_THRESHOLD),
            "sub_on_rate":         round(subs / n, 4),
        }

    def _build_opponent_strength(
        self, opp_id: Optional[int], is_home: bool,
        strength_map: Dict[int, dict], fdr: int,
    ) -> dict:
        base = {
            "opponent_defense_strength": 1.3,
            "opponent_attack_strength":  1.3,
            "fixture_difficulty": fdr or 3,
            "is_home": int(is_home),
        }
        if opp_id is None or opp_id not in strength_map:
            return base
        opp = strength_map[opp_id]
        return {
            "opponent_defense_strength": opp["team_defense_strength"],
            "opponent_attack_strength":  opp["team_attack_strength"],
            "fixture_difficulty": fdr or 3,
            "is_home": int(is_home),
        }

    def _build_h2h_features(self, matches: pd.DataFrame, opp_id: Optional[int]) -> dict:
        out = {"h2h_points_form": 0.0}
        if opp_id is None or matches.empty:
            return out
        h2h = matches[matches["opponent_id"] == opp_id].sort_values("match_date")
        if h2h.empty:
            return out
        vals = h2h["points"].tolist()[::-1] if "points" in h2h.columns else []
        out["h2h_points_form"] = round(_decay_weighted_sum(vals, FORM_DECAY_WEIGHTS), 4)
        return out


    def _precompute_transfer_ownership_form(
        self,
        matches_df:       "pd.DataFrame",
        transfers_lookup: "Dict[tuple, tuple]",
        sel_pct_lookup:   "Dict[tuple, float]",
        players_df:       "pd.DataFrame",
    ) -> "tuple[Dict[tuple, dict], Dict[int, dict]]":
        """
        Precomputes decay-weighted form for transfers_in, transfers_out, selected_by_pct.
        Runs ONCE before the main feature-building loop → O(N × FORM_WINDOW) total.

        Design
        ──────
        • current GW is always EXCLUDED → zero data leakage.
        • Weights = FORM_DECAY_WEIGHTS [0.30, 0.25, 0.20, 0.15, 0.10];
          most-recent GW gets the highest weight.
        • selected_by_pct falls back to the static Player snapshot when no
          per-GW ownership rows exist (e.g. new / promoted player).

        Returns
        ───────
        historical_form : {(player_id, season, gameweek): form_dict}
            For every row in matches_df — used by _build_row (O(1) lookup).
        latest_form     : {player_id: form_dict}
            Based on each player's last FORM_WINDOW GWs — used by
            _build_next_gw_rows where there is no "current" GW yet.
        """
        static_sel: dict = (
            players_df.set_index("player_id")["selected_by_pct"].to_dict()
        )
        historical_form: Dict[tuple, dict] = {}
        latest_form:     Dict[int,   dict] = {}

        def _weighted_avg(vals: list) -> float:
            """Decay-weighted mean; None entries are skipped."""
            pairs = [
                (v, FORM_DECAY_WEIGHTS[k])
                for k, v in enumerate(vals[:FORM_WINDOW])
                if v is not None
            ]
            if not pairs:
                return 0.0
            total_w = sum(w for _, w in pairs)
            return sum(v * w for v, w in pairs) / total_w if total_w else 0.0

        def _form_for(pid: int, past_seasons: list, past_gws: list, default_sel: float) -> dict:
            """
            Compute decay-weighted form from the last FORM_WINDOW prior GWs.

            BUG FIX: transfers_lookup now holds RAW (transfers_in, transfers_out)
            per GW.  The OLD code stored (combined_form, 0.0), so:
              • transfers_out was always 0 in every output row.
              • the weighted avg was applied a SECOND time to already-averaged values.
            Both errors are eliminated by keeping raw values in the lookup and
            computing the single decay-weighted average here.
            """
            tin_vals:  list = []
            tout_vals: list = []
            sel_vals:  list = []
            # Iterate in reverse so index-0 = most-recent → aligned with FORM_DECAY_WEIGHTS
            for j in range(len(past_seasons) - 1, -1, -1):
                key = (pid, past_seasons[j], past_gws[j])
                # Raw (transfers_in, transfers_out) from the corrected lookup
                tin, tout = transfers_lookup.get(key, (0.0, 0.0))
                tin_vals.append(float(tin))
                tout_vals.append(float(tout))
                raw_sel = sel_pct_lookup.get(key)
                sel_vals.append(float(raw_sel) if raw_sel is not None else None)

            sel_form = _weighted_avg(sel_vals) or default_sel
            return {
                "transfers_in":    round(_weighted_avg(tin_vals),  2),
                "transfers_out":   round(_weighted_avg(tout_vals), 2),
                "selected_by_pct": round(sel_form, 4),
            }

        empty_default = {"transfers_in": 0.0, "transfers_out": 0.0, "selected_by_pct": 0.0}

        all_pids   = matches_df["player_id"].unique()
        total_pids = len(all_pids)
        logger.info(f"Precomputing transfer/ownership form for {total_pids} players...")

        for idx, (pid, p_matches) in enumerate(matches_df.groupby("player_id")):
            if (idx + 1) % 200 == 0:
                logger.info(f"  Transfer form: {idx+1}/{total_pids} players done...")

            p_sorted  = p_matches.sort_values("match_date")
            seasons   = p_sorted["season"].tolist()
            gameweeks = p_sorted["gameweek"].tolist()
            n         = len(seasons)
            def_sel   = float(static_sel.get(pid) or 0.0)

            for i in range(n):
                start = max(0, i - FORM_WINDOW)
                historical_form[(pid, seasons[i], gameweeks[i])] = _form_for(
                    pid, seasons[start:i], gameweeks[start:i], def_sel
                )

            # Latest form → for next_gw inference (past = last FORM_WINDOW GWs)
            latest_form[pid] = _form_for(
                pid,
                seasons[max(0, n - FORM_WINDOW): n],
                gameweeks[max(0, n - FORM_WINDOW): n],
                def_sel,
            ) if n > 0 else {**empty_default, "selected_by_pct": def_sel}

        logger.info(
            f"Transfer/ownership form precomputed: "
            f"{len(historical_form)} historical keys, {len(latest_form)} players."
        )
        return historical_form, latest_form

    def _build_consistency_features(self, matches: pd.DataFrame) -> dict:
        if len(matches) < 2:
            return {"form_stability_index": 0.5, "consistency_score": 0.5, "volatility_score": 0.0}
        pts  = matches["points"].fillna(0).tolist()[-FORM_WINDOW:]
        var  = float(np.var(pts))
        std  = float(np.std(pts))
        mean = float(np.mean(pts))
        return {
            "form_stability_index": round(1.0 / (1.0 + var), 4),
            "consistency_score":    round(max(0.0, min(1.0, 1.0 - (std/mean) if mean > 0 else 0.0)), 4),
            "volatility_score":     round(std, 4),
        }

    def _build_quality_features(self, matches: pd.DataFrame, completeness: float) -> dict:
        # data_completeness / low_sample_flag / no_data_flag removed as weak features.
        return {}

    def _build_xg_form_features(self, matches: pd.DataFrame) -> dict:
        """
        Weighted xG / xA form from the last 5 matches using official FPL xg/xa data.
        Weights (most-recent first): [5, 4, 3, 2, 1] — normalized to sum = 15.
        """
        empty = {
            "xA_form_weighted_5": 0.0,
            "xA_per90_last5": 0.0,
            "xG_consistency": 0.0,     "xA_consistency": 0.0,
        }
        if matches.empty or "xg" not in matches.columns:
            return empty
        recent  = matches.sort_values("match_date").tail(XG_FORM_WINDOW).reset_index(drop=True)
        n       = len(recent)
        xg_vals = recent["xg"].fillna(0.0).tolist()[::-1]
        xa_vals = recent["xa"].fillna(0.0).tolist()[::-1]
        min_vals= recent["minutes"].fillna(0.0).tolist()[::-1]
        weights = XG_FORM_WEIGHTS[:n]
        total_w = sum(weights)
        def _wav(vals):
            return sum(v*w for v,w in zip(vals, weights)) / total_w if total_w else 0.0
        total_mins = sum(min_vals)
        return {
            "xA_form_weighted_5": round(_wav(xa_vals), 4),
            "xA_per90_last5":     round(sum(xa_vals)/total_mins*90 if total_mins>0 else 0.0, 4),
            "xG_consistency":     round(float(np.std(xg_vals)) if n>=2 else 0.0, 4),
            "xA_consistency":     round(float(np.std(xa_vals)) if n>=2 else 0.0, 4),
        }

    def _build_advanced_form_features(
        self,
        matches: pd.DataFrame,
        team_goals_lookup: Dict[tuple, int],
        team_id: Optional[int] = None,
        team_cs_lookup: Optional[Dict] = None,
        team_xg_lookup: Optional[Dict] = None,
    ) -> dict:
        """
        Compute form features over the last EXTENDED_FORM_WINDOW (10) matches.

        Weight scheme (most-recent match first):
          [10, 8, 6, 5, 4, 3, 2, 1.5, 1, 0.5]  — total = 41.0

        Data sources per feature
        ─────────────────────────
        feature                     source column
        form10_blended_xg_xa        xg + xa       (PlayerAllMatches)
        form10_shots_on_target      threat / 10   (PlayerGameweekStats proxy, normalized)
        form10_conversion_rate      goals / threat (season total ratio, %)
        form10_chance_created       creativity / 10 (FPL creativity, normalized)
        form10_saves_per_game       saves         (PlayerAllMatches)
        form10_opp_goals_scored     goals_conceded (= goals opponent scored in that match)
        form10_opp_goals_conceded   team_goals_lookup (goals player's team scored = opp conceded)
        form10_minutes_trend        linear slope of minutes over 10 matches
        team_cs_last5               team_cs_lookup (team-level clean sheets last 5 matches)
        opp_xG_against              team_xg_lookup (opponent's total xG in last 5 matches)

        Notes
        ─────
        • creativity and threat are FPL ICT sub-indices stored in PlayerGameweekStats.
          They are merged into matches_df upstream (in build_full_feature_set /
          build_inference_features) as 'creativity' and 'threat' columns.
          If the columns are absent (old DB without migration) they default to 0.0.
        • team_goals_lookup, team_cs_lookup, team_xg_lookup are pre-built once
          in build_full_feature_set / build_inference_features.
        • All features return 0.0 on empty history — safe fallback for debut players.
        """
        _empty = {
            "form10_blended_xg_xa":      0.0,
            "form10_shots_on_target":    0.0,
            "form10_conversion_rate":    0.0,
            "form10_chance_created":     0.0,
            "form10_saves_per_game":     0.0,
            "form10_opp_goals_scored":   0.0,
            "form10_opp_goals_conceded": 0.0,
            "form10_minutes_trend":      0.0,
            "team_cs_last5":             0.0,
            "opp_xG_against":            0.0,
        }
        if matches.empty:
            return _empty

        # ── Take last EXTENDED_FORM_WINDOW matches (oldest → newest sort) ──────
        recent = (
            matches.sort_values("match_date")
            .tail(EXTENDED_FORM_WINDOW)
            .reset_index(drop=True)
        )
        n = len(recent)

        # ── Weights: index 0 = MOST RECENT match ─────────────────────────────
        weights = EXTENDED_FORM_WEIGHTS[:n]
        total_w = sum(weights)

        def _wav(vals_newest_first: list) -> float:
            """Decay-weighted average; NaN entries contribute 0."""
            if total_w == 0:
                return 0.0
            return sum(
                v * weights[i]
                for i, v in enumerate(vals_newest_first[:n])
                if not (isinstance(v, float) and np.isnan(v))
            ) / total_w

        # Reverse so index 0 = most-recent match
        rev = recent.iloc[::-1].reset_index(drop=True)

        # ── Build raw value lists (newest-first) ──────────────────────────────
        saves_vals = rev["saves"].fillna(0).tolist()
        goals_vals = rev["goals"].fillna(0).tolist()
        gc_vals    = rev["goals_conceded"].fillna(0).tolist()
        xg_vals    = rev["xg"].fillna(0).tolist() if "xg" in rev.columns else [0.0] * n
        xa_vals    = rev["xa"].fillna(0).tolist() if "xa" in rev.columns else [0.0] * n

        creativity_vals = (
            rev["creativity"].fillna(0).tolist()
            if "creativity" in rev.columns else [0.0] * n
        )
        threat_vals = (
            rev["threat"].fillna(0).tolist()
            if "threat" in rev.columns else [0.0] * n
        )

        # ── Opponent goals conceded (= goals player's team scored that match) ─
        opp_gc_vals: list[float] = []
        for _, row in rev.iterrows():
            opp_id   = row.get("opponent_id")
            was_home = bool(row.get("was_home", False))
            mdate    = row.get("match_date")
            if mdate is None or pd.isna(mdate) or opp_id is None or pd.isna(opp_id):
                opp_gc_vals.append(0.0)
                continue
            if hasattr(mdate, "date"):
                mdate = mdate.date()
            opp_gc_vals.append(
                float(team_goals_lookup.get((int(opp_id), was_home, mdate), 0))
            )

        # ── Weighted form features ─────────────────────────────────────────────
        saves_form        = _wav(saves_vals)
        blended_xg_xa     = _wav([xg + xa for xg, xa in zip(xg_vals, xa_vals)])
        opp_gs_form       = _wav(gc_vals)          # goals_conceded = opp goals scored
        opp_gc_form       = _wav(opp_gc_vals)

        # Shots-on-target proxy: FPL threat ÷ 10  (threat range ~0–100, shots ~0–10)
        sot_form          = _wav([t / 10.0 for t in threat_vals])

        # Conversion rate: season-window total goals ÷ total threat (%)
        total_goals_10  = sum(goals_vals[:n])
        total_threat_10 = sum(threat_vals[:n])
        conversion_rate = (
            min(total_goals_10 / total_threat_10 * 100, 100.0)
            if total_threat_10 > 0 else 0.0
        )

        # Chance created: creativity normalised to ~key-passes scale (÷10)
        chance_created_form = _wav([c / 10.0 for c in creativity_vals])

        # ── Minutes trend (linear slope oldest → newest) ──────────────────────
        mins_oldest_first = recent["minutes"].fillna(0).tolist()
        mins_trend        = _linear_slope(mins_oldest_first)

        # ── team_cs_last5: team-level clean sheets over last 5 matches ────────
        # Uses pre-built team_cs_lookup {(team_id, date): 0/1}.
        # Weighted average with XG_FORM_WEIGHTS [5,4,3,2,1] (5-match window).
        team_cs_form = 0.0
        if team_id is not None and team_cs_lookup:
            last5 = recent.tail(XG_FORM_WINDOW)   # last 5 of the 10
            cs_team_vals: list[float] = []
            for _, mrow in last5.iloc[::-1].iterrows():   # newest-first
                mdate = mrow.get("match_date")
                if mdate is None or pd.isna(mdate):
                    cs_team_vals.append(0.0)
                    continue
                if hasattr(mdate, "date"):
                    mdate = mdate.date()
                cs_team_vals.append(float(team_cs_lookup.get((team_id, mdate), 0)))
            w5 = XG_FORM_WEIGHTS[:len(cs_team_vals)]
            tw5 = sum(w5)
            team_cs_form = (
                sum(v * w for v, w in zip(cs_team_vals, w5)) / tw5
                if tw5 > 0 else 0.0
            )

        # ── opp_xG_against: opponent's total xG in last 5 matches ────────────
        # Uses pre-built team_xg_lookup {(team_id, date): total_team_xG}.
        # For GKPs/DEFs: how dangerous is the opponent attack recently.
        opp_xg_form = 0.0
        if team_xg_lookup:
            last5r = recent.tail(XG_FORM_WINDOW).iloc[::-1]   # newest-first
            opp_xg_vals: list[float] = []
            for _, mrow in last5r.iterrows():
                opp_id  = mrow.get("opponent_id")
                mdate   = mrow.get("match_date")
                if opp_id is None or pd.isna(opp_id) or mdate is None or pd.isna(mdate):
                    opp_xg_vals.append(0.0)
                    continue
                if hasattr(mdate, "date"):
                    mdate = mdate.date()
                opp_xg_vals.append(float(team_xg_lookup.get((int(opp_id), mdate), 0.0)))
            w5 = XG_FORM_WEIGHTS[:len(opp_xg_vals)]
            tw5 = sum(w5)
            opp_xg_form = (
                sum(v * w for v, w in zip(opp_xg_vals, w5)) / tw5
                if tw5 > 0 else 0.0
            )

        return {
            "form10_blended_xg_xa":      round(blended_xg_xa, 4),
            "form10_shots_on_target":    round(sot_form, 4),
            "form10_conversion_rate":    round(conversion_rate, 4),
            "form10_chance_created":     round(chance_created_form, 4),
            "form10_saves_per_game":     round(saves_form, 4),
            "form10_opp_goals_scored":   round(opp_gs_form, 4),
            "form10_opp_goals_conceded": round(opp_gc_form, 4),
            "form10_minutes_trend":      round(mins_trend, 4),
            "team_cs_last5":             round(team_cs_form, 4),
            "opp_xG_against":            round(opp_xg_form, 4),
        }

    def _build_interaction_features(self, form: dict, opponent: dict) -> dict:
        return {
            "inter_form_points_x_opp_def": round(
                form.get("form_points",       0.0) * opponent.get("opponent_defense_strength", 1.0), 4),
            "inter_form_goals_x_opp_def":  round(
                form.get("form_goals",        0.0) * opponent.get("opponent_defense_strength", 1.0), 4),
            "inter_form_cs_x_opp_att":     round(
                form.get("form_clean_sheets", 0.0) * opponent.get("opponent_attack_strength",  1.0), 4),
        }

    # ────────────────────── Row Builder ───────────────────────────────────────

    def _build_row(
        self,
        player_row:          pd.Series,
        gw:                  int,
        season:              str,
        past_matches:        pd.DataFrame,
        current_match:       pd.Series,
        all_baselines:       Dict[str, pd.DataFrame],
        price_lookup:        Dict[tuple, float],
        transfer_form_lookup: Dict[tuple, dict],
        debut_seasons:       Dict[int, str],
        strength_cache:      Dict,
        full_strength_map:   Dict[int, dict],
        fixtures_df:         pd.DataFrame,
        team_goals_lookup:   Dict[tuple, int],
        team_cs_lookup:      Optional[Dict] = None,
        team_xg_lookup:      Optional[Dict] = None,
    ) -> dict:

        pos     = player_row["position"]
        pid     = player_row.name        # player_id is the index after set_index
        tid     = player_row["team_id"]
        opp_id  = current_match.get("opponent_id")
        is_home = bool(current_match.get("was_home", False))
        match_dt= current_match.get("match_date")

        # FDR from fixture table
        fix_mask = (
            (fixtures_df["gameweek"] == gw) &
            ((fixtures_df["home_team_id"] == tid) | (fixtures_df["away_team_id"] == tid))
        )
        fix_rows = fixtures_df[fix_mask]
        fdr = 3
        if not fix_rows.empty:
            fr  = fix_rows.iloc[0]
            fdr = int(fr["home_difficulty"] if is_home else fr["away_difficulty"])

        # BUG 5 FIX: use date-specific team strength (no future leakage)
        # FIX: strength_cache[historical_date] returns {} (no current-season
        # fixtures existed before 2022-23 dates), so `or` catches the empty
        # dict and falls back to full_strength_map rather than using {}.
        cached = strength_cache.get(match_dt)
        team_str_map = cached if cached else full_strength_map

        # BUG 4 FIX: per-GW price from PlayerGameweekStats.value
        gw_price = price_lookup.get((pid, season, gw))
        price    = gw_price if (gw_price and gw_price > 0) else player_row.get("price", 5.0)

        # Precomputed decay-weighted form for transfers/ownership.
        # Covers only the 5 GWs BEFORE the current one → zero data leakage.
        # Computed once in build_full_feature_set → O(1) lookup here.
        _default_sel = float(player_row.get("selected_by_pct") or 0.0)
        t_form = transfer_form_lookup.get(
            (pid, season, gw),
            {"transfers_in": 0.0, "transfers_out": 0.0, "selected_by_pct": _default_sel},
        )

        form_feats        = self._build_form_features(past_matches, pos)
        momentum_feats    = self._build_momentum_features(past_matches)
        xg_form_feats     = self._build_xg_form_features(past_matches)
        advanced_form_feats = self._build_advanced_form_features(
            past_matches, team_goals_lookup,
            team_id=tid, team_cs_lookup=team_cs_lookup, team_xg_lookup=team_xg_lookup,
        )
        # FIX: pass is_debut_season so is_new_player stays 1 the whole first season
        is_debut = (debut_seasons.get(pid) == season)
        status_feats      = self._build_status_features(player_row, past_matches, is_debut)
        opponent_feats    = self._build_opponent_strength(opp_id, is_home, team_str_map, fdr)
        h2h_feats         = self._build_h2h_features(past_matches, opp_id)
        consistency_feats = self._build_consistency_features(past_matches)
        quality_feats     = self._build_quality_features(past_matches, player_row.get("data_completeness", 0.0))
        interaction_feats = self._build_interaction_features(form_feats, opponent_feats)
        availability_feats = self._build_availability_features(player_row, is_historical=True)
        days_since_start  = self._compute_days_since_last_start(past_matches, match_dt)

        # BUG 3 FIX: season-aware baseline
        baseline_feats = self._get_baseline_for_row(pid, season, all_baselines)

        targets = {
            "target_points":           current_match.get("points",          0),
            "target_goals":            current_match.get("goals",           0),
            "target_assists":          current_match.get("assists",         0),
            "target_bonus":            current_match.get("bonus",           0),
            "target_clean_sheets":     current_match.get("clean_sheets",    0),
            "target_def_contribution": current_match.get("def_contribution",0.0),
        }

        row = {
            "player_id":  pid,  "gameweek":  gw,
            "season":     season, "name":    player_row.get("name",""),
            "position":   pos,  "team_id":   tid,
            "match_date": match_dt, "has_fixture": 1,
            "price":      round(float(price), 1),
            # Precomputed form (decay-weighted avg of 5 prior GWs; current excluded → no leakage)
            "selected_by_pct": t_form["selected_by_pct"],
            "transfers_in":    t_form["transfers_in"],
            "transfers_out":   t_form["transfers_out"],
        }
        row.update(baseline_feats)
        row.update(form_feats)
        row.update(momentum_feats);   row.update(status_feats)
        row.update(opponent_feats)
        row.update(team_str_map.get(tid, _DEFAULT_TEAM_STRENGTH))
        row.update(h2h_feats);        row.update(interaction_feats)
        row.update(consistency_feats); row.update(quality_feats)
        row.update(xg_form_feats)
        row.update(advanced_form_feats)
        row.update(availability_feats)
        row["days_since_last_start"] = days_since_start
        row.update(targets)
        return row

    # ────────────────────── Next GW ───────────────────────────────────────────

    def _get_next_gameweek(self, fixtures_df: pd.DataFrame) -> Optional[int]:
        upcoming = fixtures_df[~fixtures_df["finished"]]
        return int(upcoming["gameweek"].min()) if not upcoming.empty else None

    def _build_next_gw_rows(
        self,
        players_df:        pd.DataFrame,
        matches_df:        pd.DataFrame,
        all_baselines:     Dict[str, pd.DataFrame],
        price_lookup:      Dict[tuple, float],
        latest_form:       Dict[int, dict],
        full_strength_map: Dict[int, dict],
        fixtures_df:       pd.DataFrame,
        target_gw:         int,
        debut_seasons:     Optional[Dict[int, str]] = None,
        team_goals_lookup: Optional[Dict[tuple, int]] = None,
        team_cs_lookup:    Optional[Dict] = None,
        team_xg_lookup:    Optional[Dict] = None,
    ) -> List[dict]:
        """
        One inference row per active player for target_gw.
        season='next_gameweek', NO target_* columns.
        Uses full_strength_map (most current team strength).
        """
        player_map = players_df.set_index("player_id")

        upcoming = fixtures_df[
            (fixtures_df["gameweek"] == target_gw) & (~fixtures_df["finished"])
        ]
        fixture_map: Dict[int, tuple] = {}
        for _, fix in upcoming.iterrows():
            fixture_map[int(fix["home_team_id"])] = (True,  int(fix["away_team_id"]), int(fix["home_difficulty"]))
            fixture_map[int(fix["away_team_id"])] = (False, int(fix["home_team_id"]), int(fix["away_difficulty"]))

        rows: List[dict] = []
        for _, player_row in players_df.iterrows():
            pid = player_row["player_id"]
            tid = player_row["team_id"]
            pos = player_row["position"]
            past = matches_df[matches_df["player_id"] == pid]

            is_home, opp_id, fdr = fixture_map.get(int(tid), (False, None, 3))

            form_feats        = self._build_form_features(past, pos)
            momentum_feats    = self._build_momentum_features(past)
            xg_form_feats     = self._build_xg_form_features(past)
            advanced_form_feats = self._build_advanced_form_features(
                past, team_goals_lookup or {},
                team_id=tid, team_cs_lookup=team_cs_lookup, team_xg_lookup=team_xg_lookup,
            )
            # FIX: player is still "new" if their debut season is the current season
            is_debut = (debut_seasons or {}).get(pid) == CURRENT_SEASON
            status_feats      = self._build_status_features(player_row, past, is_debut)
            opponent_feats    = self._build_opponent_strength(opp_id, is_home, full_strength_map, fdr)
            h2h_feats         = self._build_h2h_features(past, opp_id)
            consistency_feats = self._build_consistency_features(past)
            quality_feats     = self._build_quality_features(past, player_row.get("data_completeness", 0.0))
            interaction_feats = self._build_interaction_features(form_feats, opponent_feats)
            baseline_feats    = self._get_baseline_for_row(pid, "next_gameweek", all_baselines)
            availability_feats = self._build_availability_features(player_row, is_historical=False)
            # days since last start — use today's date as reference for next_gw
            days_since_start  = self._compute_days_since_last_start(
                past, pd.Timestamp.today()
            )

            # Precomputed latest form: decay-weighted avg of player's last 5 GWs.
            # No "current GW" exists for next_gw rows → already leakage-free.
            _def_sel = float(player_row.get("selected_by_pct") or 0.0)
            t_form = latest_form.get(
                pid,
                {"transfers_in": 0.0, "transfers_out": 0.0, "selected_by_pct": _def_sel},
            )
            row = {
                "player_id":       pid,
                "gameweek":        target_gw,
                "season":          "next_gameweek",
                "name":            player_row.get("name",""),
                "position":        pos,
                "team_id":         tid,
                "match_date":      None,
                "selected_by_pct": t_form["selected_by_pct"],
                "has_fixture":     int(int(tid) in fixture_map),
                "price":           round(float(player_row.get("price", 5.0)), 1),
                "is_home":         int(is_home),
                "transfers_in":    t_form["transfers_in"],
                "transfers_out":   t_form["transfers_out"],
            }
            row.update(baseline_feats)
            row.update(form_feats)
            row.update(momentum_feats);    row.update(status_feats)
            row.update(opponent_feats)
            row.update(full_strength_map.get(tid, _DEFAULT_TEAM_STRENGTH))
            row.update(h2h_feats);         row.update(interaction_feats)
            row.update(consistency_feats); row.update(quality_feats)
            row.update(xg_form_feats)
            row.update(advanced_form_feats)
            row.update(availability_feats)
            row["days_since_last_start"] = days_since_start
            # ── NO target_* keys here ──────────────────────────────────────
            rows.append(row)

        return rows

    # ────────────────────── Full Dataset Builder ──────────────────────────────

    def build_full_feature_set(self) -> pd.DataFrame:
        """
        One row per (player, played match) with targets.
        Appends next_gameweek rows (season='next_gameweek', no targets).

        Precomputes:
          • all_baselines   — season-aware prior-year stats    (BUG 3)
          • price_lookup    — per-GW price from GW stats       (BUG 4)
          • strength_cache  — team strength per match_date     (BUG 5)
        """
        logger.info("=== FeatureEngineer: Loading data from DB... ===")
        players_df    = self._load_players()
        logger.info(f"  [1/9] Players loaded: {len(players_df)}")

        matches_df    = self._load_fpl_matches()
        logger.info(f"  [2/9] FPL matches loaded: {len(matches_df)}")

        all_baselines = self._load_all_baselines()
        logger.info(f"  [3/9] Baselines loaded: {len(all_baselines)} seasons")

        price_lookup  = self._load_gw_price_lookup()
        logger.info(f"  [4/9] GW price lookup: {len(price_lookup)} rows")

        sel_pct_lookup = self._load_gw_selected_pct_lookup()
        logger.info(f"  [5/9] Selected% lookup: {len(sel_pct_lookup)} rows")

        # FIX: transfers lookup returns raw (tin, tout) per GW → no double-averaging
        transfers_lookup = self._load_gw_transfers_lookup()
        logger.info(f"  [6/9] Transfers lookup: {len(transfers_lookup)} rows")

        fixtures_df   = self._load_fixtures()
        logger.info(f"  [7/9] Fixtures loaded: {len(fixtures_df)}")

        # ── New: creativity/threat from PlayerGameweekStats ────────────────
        ct_lookup = self._load_creativity_threat()
        logger.info(f"  [8/9] Creativity/Threat lookup: {len(ct_lookup)} rows")

        # ── New: team goals lookup for opp_goals_conceded feature ─────────
        team_goals_lookup = self._load_team_goals_lookup()
        logger.info(f"  [9/9] Team-goals lookup: {len(team_goals_lookup)} entries")

        # ── New: team-level CS and xG lookups for team_cs_last5 / opp_xG_against ─
        team_cs_lookup  = self._build_team_cs_lookup(matches_df, players_df)
        team_xg_lookup  = self._build_team_xg_lookup(matches_df, players_df)
        logger.info(
            f"  [+] Team-CS lookup: {len(team_cs_lookup)} entries | "
            f"Team-xG lookup: {len(team_xg_lookup)} entries"
        )

        # ── Merge creativity/threat into matches_df ────────────────────────
        if ct_lookup and not matches_df.empty:
            ct_df = pd.DataFrame([
                {
                    "player_id":  k[0], "season": k[1], "gameweek": k[2],
                    "creativity": v[0], "threat":  v[1],
                }
                for k, v in ct_lookup.items()
            ])
            matches_df = matches_df.merge(
                ct_df, on=["player_id", "season", "gameweek"], how="left"
            )
            matches_df["creativity"] = matches_df["creativity"].fillna(0.0)
            matches_df["threat"]     = matches_df["threat"].fillna(0.0)
            logger.info(
                f"Creativity/Threat merged: "
                f"non-zero creativity rows = {(matches_df['creativity'] > 0).sum()}, "
                f"non-zero threat rows = {(matches_df['threat'] > 0).sum()}"
            )
        else:
            matches_df["creativity"] = 0.0
            matches_df["threat"]     = 0.0

        # Precompute decay-weighted form for transfers/ownership → O(N×W) once,
        # then O(1) lookup per row. Avoids recomputing inside the row-iteration loop.
        historical_form, latest_form = self._precompute_transfer_ownership_form(
            matches_df, transfers_lookup, sel_pct_lookup, players_df
        )
        # FIX: precompute debut seasons so is_new_player=1 for the full first season
        debut_seasons = self._compute_debut_seasons(matches_df)

        if matches_df.empty:
            logger.error("No FPL matches found — run FPLAllMatchesProcessor first!")
            return pd.DataFrame()

        logger.info(
            f"Players: {len(players_df)} | Matches: {len(matches_df)} | "
            f"Fixtures: {len(fixtures_df)} | GW prices: {len(price_lookup)} | "
            f"Transfers: {len(transfers_lookup)}"
        )

        players_df = (
            players_df
            .sort_values("data_completeness", ascending=False)
            .drop_duplicates("player_id", keep="first")
        )
        player_map = players_df.set_index("player_id")

        # BUG 5: precompute team strength at each unique match date
        unique_dates     = matches_df["match_date"].dropna().unique().tolist()
        strength_cache   = self._build_team_strength_cache(fixtures_df, unique_dates)
        full_strength_map = self._build_team_strength_map(fixtures_df)

        # ── Historical rows ─────────────────────────────────────────────────
        all_rows   = []
        player_ids = matches_df["player_id"].unique()

        for i, pid in enumerate(player_ids):
            if (i + 1) % 50 == 0 or (i + 1) == len(player_ids):
                logger.info(f"Building rows: {i+1}/{len(player_ids)} players...")
            if pid not in player_map.index:
                continue

            player_row = player_map.loc[pid]
            p_matches  = matches_df[matches_df["player_id"] == pid].reset_index(drop=True)

            for _, current_match in p_matches.iterrows():
                past = p_matches[p_matches["match_date"] < current_match["match_date"]]
                row  = self._build_row(
                    player_row=player_row,
                    gw=current_match["gameweek"],
                    season=current_match["season"],
                    past_matches=past,
                    current_match=current_match,
                    all_baselines=all_baselines,
                    price_lookup=price_lookup,
                    transfer_form_lookup=historical_form,
                    debut_seasons=debut_seasons,
                    strength_cache=strength_cache,
                    full_strength_map=full_strength_map,
                    fixtures_df=fixtures_df,
                    team_goals_lookup=team_goals_lookup,
                    team_cs_lookup=team_cs_lookup,
                    team_xg_lookup=team_xg_lookup,
                )
                all_rows.append(row)

        df = pd.DataFrame(all_rows)
        logger.success(f"Historical feature set: {df.shape} | players: {df['player_id'].nunique()}")

        # ── Next GW rows ────────────────────────────────────────────────────
        next_gw = self._get_next_gameweek(fixtures_df)
        if next_gw is not None:
            logger.info(f"Building next_gameweek rows for GW{next_gw}...")
            next_rows = self._build_next_gw_rows(
                players_df=players_df, matches_df=matches_df,
                all_baselines=all_baselines, price_lookup=price_lookup,
                latest_form=latest_form,
                full_strength_map=full_strength_map,
                fixtures_df=fixtures_df, target_gw=next_gw,
                debut_seasons=debut_seasons,
                team_goals_lookup=team_goals_lookup,
                team_cs_lookup=team_cs_lookup,
                team_xg_lookup=team_xg_lookup,
            )
            if next_rows:
                next_df = pd.DataFrame(next_rows)
                df = pd.concat([df, next_df], ignore_index=True)
                logger.success(
                    f"Appended {len(next_df)} next_gameweek rows for GW{next_gw}. "
                    f"Final shape: {df.shape}"
                )
        else:
            logger.info("No upcoming fixtures — no next_gameweek rows added.")

        return df

    # ────────────────────── Inference ─────────────────────────────────────────

    def build_inference_features(self, target_gw: int) -> pd.DataFrame:
        """Single-GW inference rows (no targets). For live prediction."""
        logger.info(f"Building inference features for GW{target_gw}...")
        players_df    = self._load_players()
        matches_df    = self._load_fpl_matches()
        all_baselines = self._load_all_baselines()
        price_lookup  = self._load_gw_price_lookup()
        sel_pct_lookup = self._load_gw_selected_pct_lookup()
        fixtures_df   = self._load_fixtures()
        debut_seasons = self._compute_debut_seasons(matches_df)

        # Merge creativity/threat for advanced form features
        ct_lookup = self._load_creativity_threat()
        team_goals_lookup = self._load_team_goals_lookup()
        if ct_lookup and not matches_df.empty:
            ct_df = pd.DataFrame([
                {
                    "player_id":  k[0], "season": k[1], "gameweek": k[2],
                    "creativity": v[0], "threat":  v[1],
                }
                for k, v in ct_lookup.items()
            ])
            matches_df = matches_df.merge(
                ct_df, on=["player_id", "season", "gameweek"], how="left"
            )
            matches_df["creativity"] = matches_df["creativity"].fillna(0.0)
            matches_df["threat"]     = matches_df["threat"].fillna(0.0)
        else:
            matches_df["creativity"] = 0.0
            matches_df["threat"]     = 0.0

        players_df = (
            players_df
            .sort_values("data_completeness", ascending=False)
            .drop_duplicates("player_id", keep="first")
        )
        full_strength_map = self._build_team_strength_map(fixtures_df)

        transfers_lookup = self._load_gw_transfers_lookup()
        _, latest_form = self._precompute_transfer_ownership_form(
            matches_df, transfers_lookup, sel_pct_lookup, players_df
        )
        team_cs_lookup = self._build_team_cs_lookup(matches_df, players_df)
        team_xg_lookup = self._build_team_xg_lookup(matches_df, players_df)
        rows = self._build_next_gw_rows(
            players_df=players_df, matches_df=matches_df,
            all_baselines=all_baselines, price_lookup=price_lookup,
            latest_form=latest_form,
            full_strength_map=full_strength_map,
            fixtures_df=fixtures_df, target_gw=target_gw,
            debut_seasons=debut_seasons,
            team_goals_lookup=team_goals_lookup,
            team_cs_lookup=team_cs_lookup,
            team_xg_lookup=team_xg_lookup,
        )
        df = pd.DataFrame(rows)
        logger.success(f"Inference features: {df.shape}")
        return df

    # ────────────────────── Metadata ──────────────────────────────────────────

    def get_final_feature_columns(self) -> List[str]:
        baseline = [
            "last_season_points","last_season_goals",
            "last_season_bonus","last_season_minutes","last_season_cs",
            "goals_per90_last_season","assists_per90_last_season",
            "points_per90_last_season","bonus_per90_last_season",
        ]
        form     = [f"form_{s}" for s in FORM_STATS]
        momentum = [f"momentum_{s}" for s in ("points","goals","assists")]
        status   = ["avg_minutes","started_last_match","sub_on_rate"]
        context  = ["selected_by_pct","transfers_in","transfers_out","price"]
        opponent = ["opponent_defense_strength","opponent_attack_strength","fixture_difficulty","is_home"]
        team     = ["team_attack_strength","team_defense_strength"]
        h2h      = ["h2h_points_form"]
        interact = ["inter_form_points_x_opp_def","inter_form_goals_x_opp_def","inter_form_cs_x_opp_att"]
        consist  = ["form_stability_index","consistency_score","volatility_score"]
        xg_feats = [
            "xA_form_weighted_5",
            "xA_per90_last5",
            "xG_consistency","xA_consistency",
        ]
        advanced_form = [
            "form10_blended_xg_xa",
            "form10_shots_on_target",
            "form10_conversion_rate",
            "form10_chance_created",
            "form10_saves_per_game",
            "form10_opp_goals_scored",
            "form10_opp_goals_conceded",
            "form10_minutes_trend",
            "team_cs_last5",
            "opp_xG_against",
        ]
        availability = [
            "chance_of_playing",
            "is_available",
            "days_since_last_start",
        ]
        return baseline + form + momentum + status + context + opponent + team + h2h + interact + consist + xg_feats + advanced_form + availability

    def get_targets(self) -> List[str]:
        return ["target_points","target_goals","target_assists",
                "target_bonus","target_clean_sheets","target_def_contribution"]

    def get_context_columns(self) -> List[str]:
        return ["player_id","gameweek","season","name","position","team_id","match_date"]

    def validate(self, df: pd.DataFrame) -> None:
        if df.empty:
            logger.error("Feature DataFrame is empty!")
            return

        hist_df = df[df["season"] != "next_gameweek"]
        next_df = df[df["season"] == "next_gameweek"]

        logger.info(f"Total shape: {df.shape}")
        logger.info(f"  Historical: {len(hist_df)} | next_gameweek: {len(next_df)}")
        logger.info(f"Players: {df['player_id'].nunique()}")
        logger.info(f"Seasons: {sorted(df['season'].unique())}")

        feat_cols = self.get_final_feature_columns()
        for col in feat_cols:
            if col in df.columns:
                pct = df[col].isna().mean() * 100
                if pct > 50:
                    logger.warning(f"  High null rate: {col} = {pct:.1f}%")
            else:
                logger.warning(f"  Missing column: {col}")

        # Leakage check
        overlap = set(feat_cols) & set(self.get_targets())
        if overlap:
            logger.error(f"LEAKAGE — targets in features: {overlap}")
        else:
            logger.success("No leakage ✅")

        # ── BUG 1 FIX: check VALUES not column existence for next_gameweek ──
        if not next_df.empty:
            leaked = [
                c for c in self.get_targets()
                if c in next_df.columns and not next_df[c].isna().all()
            ]
            if leaked:
                logger.error(
                    f"next_gameweek rows have non-NaN target values: {leaked} — "
                    "real target data leaked into inference rows!"
                )
            else:
                logger.success(
                    "next_gameweek rows: target columns all-NaN (expected after concat) ✅"
                )

        # Baseline coverage per season
        logger.info("Baseline coverage per season:")
        for season in sorted(hist_df["season"].unique()):
            bl_season = BASELINE_SEASON_MAP.get(season, "?")
            s_df  = hist_df[hist_df["season"] == season]
            null_pct = s_df["last_season_points"].isna().mean() * 100
            logger.info(
                f"  {season}: baseline_from={bl_season} | "
                f"last_season_points null={null_pct:.0f}%"
            )

        logger.success("Validation complete.")

# ══════════════════════════════════════════════════════════════════════════════
# IMPORTS needed for the model-side feature engineering
# (sklearn, scipy — used in ImputationPipeline and enforce_numeric_dtypes)
# ══════════════════════════════════════════════════════════════════════════════

import logging
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

log = logging.getLogger("fpl")

# ── Constants referenced by the feature-engineering functions ─────────────────
# (duplicated from model.py so feature_engineer.py is self-contained)
POSITIONS = ["GKP", "DEF", "MID", "FWD"]
SHRINK_MINUTES = 450.0

BASE_DROP = [
    "player_id", "name", "season", "match_date", "gameweek",
    "transfers_in", "transfers_out", "bonus_per90_last_season",
    "target_points", "target_goals", "target_assists",
    "target_bonus", "target_clean_sheets", "target_def_contribution", "position",
]

XGB_IMPUTE_COLS = [
    "assists_per90_last_season", "points_per90_last_season",
    "bonus_per90_last_season",   "goals_per90_last_season",
    "last_season_bonus",         "last_season_points",
    "last_season_goals",         "last_season_cs", "last_season_minutes",
]

MIN_AVG_MINUTES         = 20
MIN_FILTERED_TRAIN_ROWS = 60
BENCH_KEEP_RATE         = 0.20
LOW_MIN_KEEP_RATE       = 0.50
ZERO_KEEP_RATE          = 0.70

MAX_ZERO_RATIO = {
    ("DEF", "target_goals"):   12,
    ("DEF", "target_assists"): 6,
    ("MID", "target_goals"):   10,
    ("MID", "target_assists"): 10,
    ("FWD", "target_goals"):   None,
    ("FWD", "target_assists"): 6,
}

SOFT_CAP_PERCENTILE = 99.0


# ══════════════════════════════════════════════════════════════════════════════
# [F1] NUMERIC DTYPE ENFORCEMENT
# ══════════════════════════════════════════════════════════════════════════════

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


# ══════════════════════════════════════════════════════════════════════════════
# IMPUTATION PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class ImputationPipeline:
    def __init__(self, cols=None, clip_lower=0.0, min_known_rows=15):
        self.cols           = cols or XGB_IMPUTE_COLS
        self.clip_lower     = clip_lower
        self.min_known_rows = min_known_rows
        self._price_models: dict = {}
        self._xgb_models:   dict = {}
        self._xgb_feats:    dict = {}

    def _fit_price_one(self, df, col, pos):
        sub   = df[df["position"] == pos]
        known = sub[sub[col].notna() & sub["price"].notna()]
        if len(known) < self.min_known_rows:
            self._price_models[(col, pos)] = float(sub[col].median() or 0.0)
            return
        model = LinearRegression().fit(known[["price"]], known[col])
        self._price_models[(col, pos)] = model

    def _apply_price_one(self, df, col, pos):
        key = (col, pos)
        if key not in self._price_models:
            return df
        pm    = self._price_models[key]
        pmask = df["position"] == pos
        miss  = pmask & df[col].isna()
        can   = miss & df["price"].notna()
        still = miss & df["price"].isna()
        if can.sum():
            if isinstance(pm, float):
                df.loc[can, col] = pm
            else:
                df.loc[can, col] = np.clip(pm.predict(df.loc[can, ["price"]]), self.clip_lower, None)
        if still.sum():
            med = df.loc[pmask & df[col].notna(), col].median()
            df.loc[still, col] = float(med) if not np.isnan(med) else 0.0
        return df

    def _fit_hgb_one(self, df, col):
        miss = df[col].isna()
        if miss.sum() == 0:
            return
        excl  = set(BASE_DROP) | {col}
        fcols = [c for c in df.select_dtypes(include=["int64","float64"]).columns if c not in excl]
        known = df[~miss][fcols + [col]].dropna(subset=[col])
        if len(known) < 30:
            return
        X, y = known[fcols], known[col].values
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.20, random_state=42)
        mdl = HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.05, max_depth=4,
            l2_regularization=0.1, random_state=42)
        mdl.fit(Xtr, ytr)
        self._xgb_models[col] = mdl
        self._xgb_feats[col]  = fcols
        mae = mean_absolute_error(yte, np.clip(mdl.predict(Xte), self.clip_lower, None))
        log.info("ImputeHGB | %-38s | n_miss=%d MAE=%.4f", col, miss.sum(), mae)

    def _apply_xgb_one(self, df, col):
        if col not in self._xgb_models:
            return df
        miss = df[col].isna()
        if miss.sum() == 0:
            return df
        X   = df.loc[miss, self._xgb_feats[col]]
        prd = np.clip(self._xgb_models[col].predict(X), self.clip_lower, None)
        df.loc[miss, col] = prd
        return df

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if "price" not in df.columns or "position" not in df.columns:
            log.error("ImputationPipeline: need 'price' and 'position' columns.")
            return df
        df = df.copy()
        for col in self.cols:
            if col not in df.columns:
                continue
            for pos in POSITIONS:
                self._fit_price_one(df, col, pos)
                df = self._apply_price_one(df, col, pos)
            self._fit_hgb_one(df, col)
            df = self._apply_xgb_one(df, col)
        n_remaining = sum(df[c].isna().sum() for c in self.cols if c in df.columns)
        log.info("ImputationPipeline done | remaining_nulls=%d", n_remaining)
        return df

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in self.cols:
            if col not in df.columns:
                continue
            for pos in POSITIONS:
                df = self._apply_price_one(df, col, pos)
            df = self._apply_xgb_one(df, col)
        return df


# ══════════════════════════════════════════════════════════════════════════════
# PRICE REPAIR
# ══════════════════════════════════════════════════════════════════════════════

def investigate_and_fix_price(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    has_price = "price" in df.columns
    null_rate = df["price"].isna().mean() if has_price else 1.0
    price_std = df["price"].std()         if has_price else 0.0
    broken    = not has_price or null_rate > 0.40 or price_std < 0.01
    log.info("Price | present=%s null=%.1f%% std=%.3f broken=%s",
             has_price, null_rate*100, price_std, broken)
    if broken:
        if not has_price:
            df["price"] = np.nan
        proxy_cols = [
            c for c in df.select_dtypes(include=["float64","int64"]).columns
            if c not in set(BASE_DROP) | {"price","price_pct_in_pos"}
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
        grp = [c for c in ["season","gameweek","position"] if c in df.columns]
        df["price_pct_in_pos"] = df.groupby(grp)["price"].rank(pct=True, na_option="keep")
        for fb in [["season","position"], ["position"]]:
            fg    = [c for c in fb if c in df.columns]
            still = df["price_pct_in_pos"].isna()
            if still.sum() == 0 or not fg:
                break
            df.loc[still, "price_pct_in_pos"] = (
                df.loc[still].groupby(fg)["price"].rank(pct=True, na_option="keep").values)
        df["price_pct_in_pos"] = df["price_pct_in_pos"].fillna(0.5)
        log.info("price_pct_in_pos | std=%.4f unique=%d",
                 df["price_pct_in_pos"].std(), df["price_pct_in_pos"].nunique())
    return df


# ══════════════════════════════════════════════════════════════════════════════
# DATA PREPARATION
# ══════════════════════════════════════════════════════════════════════════════

def filter_active_players(df, min_avg_minutes=MIN_AVG_MINUTES,
                           min_rows=MIN_FILTERED_TRAIN_ROWS,
                           bench_keep_rate=BENCH_KEEP_RATE,
                           low_min_keep_rate=LOW_MIN_KEEP_RATE,
                           random_state=42):
    if "avg_minutes" not in df.columns:
        return df
    avg_m      = df["avg_minutes"]
    started    = df.get("started_last_match", pd.Series(0, index=df.index))
    f_goals    = df.get("form_goals", pd.Series(0.0, index=df.index))
    bench_mask = (avg_m < 5) & (started == 0) & (f_goals <= 0.01)
    low_mask   = (avg_m >= 5) & (avg_m < min_avg_minutes) & ~bench_mask
    active     = ~bench_mask & ~low_mask
    bench_sub  = (df[bench_mask].sample(n=max(1, int(bench_mask.sum() * bench_keep_rate)),
                                         random_state=random_state, replace=False)
                  if bench_mask.sum() else df[bench_mask])
    low_sub    = (df[low_mask].sample(n=max(1, int(low_mask.sum() * low_min_keep_rate)),
                                       random_state=random_state, replace=False)
                  if low_mask.sum() else df[low_mask])
    out = (pd.concat([df[active], bench_sub, low_sub])
             .sample(frac=1, random_state=random_state).reset_index(drop=True))
    log.info("filter_active | before=%d active=%d bench_kept=%d low_kept=%d after=%d",
             len(df), active.sum(), len(bench_sub), len(low_sub), len(out))
    return out if len(out) >= min_rows else df


def undersample_zeros(df, target, keep_rate=ZERO_KEEP_RATE,
                       random_state=42, position=None):
    zeros, nonzeros = df[df[target] == 0], df[df[target] > 0]
    if not len(zeros) or not len(nonzeros):
        return df
    xa_col = "xA_form_weighted_5" if "xA_form_weighted_5" in zeros.columns else None
    xg_col = "form10_blended_xg_xa" if "form10_blended_xg_xa" in zeros.columns else None
    XA_THRESHOLD = 0.08
    XG_THRESHOLD = 0.10
    if xa_col and "assist" in target:
        high_xa_zeros = zeros[zeros[xa_col] > XA_THRESHOLD]
        low_xa_zeros  = zeros[zeros[xa_col] <= XA_THRESHOLD]
    elif xg_col and "goal" in target:
        high_xa_zeros = zeros[zeros[xg_col] > XG_THRESHOLD]
        low_xa_zeros  = zeros[zeros[xg_col] <= XG_THRESHOLD]
    else:
        high_xa_zeros = pd.DataFrame(columns=zeros.columns)
        low_xa_zeros  = zeros
    ratio_val = MAX_ZERO_RATIO.get((position, target)) if position else None
    n_total_needed = (min(int(len(nonzeros) * ratio_val), len(zeros))
                      if ratio_val is not None
                      else min(max(int(len(zeros) * keep_rate), len(nonzeros)), len(zeros)))
    n_from_low = max(0, n_total_needed - len(high_xa_zeros))
    n_from_low = min(n_from_low, len(low_xa_zeros))
    sampled_low = (low_xa_zeros.sample(n=n_from_low, random_state=random_state)
                   if n_from_low > 0 else pd.DataFrame(columns=zeros.columns))
    kept_zeros = pd.concat([high_xa_zeros, sampled_low])
    out = (pd.concat([nonzeros, kept_zeros])
             .sample(frac=1, random_state=random_state).reset_index(drop=True))
    log.info("undersample_zeros [%-20s] | zeros %d→%d (high_x=%d) nonzeros=%d ratio=%.1f:1 total=%d",
             target, len(zeros), len(kept_zeros), len(high_xa_zeros),
             len(nonzeros), len(kept_zeros) / (len(nonzeros) + 1e-9), len(out))
    return out


# ══════════════════════════════════════════════════════════════════════════════
# SKLEARN FEATURE ENGINEERING  (rank / quality / interaction columns)
# ══════════════════════════════════════════════════════════════════════════════

def _safe_col(df, col, default=0.0):
    return df[col].fillna(default) if col in df.columns else pd.Series(default, index=df.index, dtype=float)


def _add_rank_features(df):
    grp = ["season", "gameweek", "position"]
    rank_map = {
        "form_points": "form_last3_rank", "momentum_points": "momentum_rank",
        "xA_form_weighted_5": "xA_rank", "xA_per90_last5": "xA_per90_rank",
        "form10_chance_created": "chance_created_rank", "form_assists": "form_assists_rank",
        "momentum_assists": "assist_momentum_rank", "form_goals": "form_goals_rank",
        "momentum_goals": "momentum_goals_rank", "form10_blended_xg_xa": "xg_xa_rank",
        "price": "price_rank",
    }
    for src, dst in rank_map.items():
        if src in df.columns and dst not in df.columns:
            df[dst] = df.groupby(grp)[src].rank(pct=True)
    if "price" in df.columns:
        df["price_pct_in_pos"] = df.groupby(grp)["price"].rank(pct=True)
        df["price_pct_in_pos"] = df["price_pct_in_pos"].fillna(
            df.groupby(["season","position"])["price"].rank(pct=True)).fillna(0.5)
    else:
        df["price_pct_in_pos"] = 0.5
    return df


def _add_quality_features(df):
    gls_per90_raw = _safe_col(df, "goals_per90_last_season")
    ast_per90_raw = _safe_col(df, "assists_per90_last_season")
    ls_goals      = _safe_col(df, "last_season_goals")
    ls_minutes    = _safe_col(df, "last_season_minutes", 200.0).clip(0, 3420)
    avg_mins      = _safe_col(df, "avg_minutes", 30.0).clip(0, 90)
    form_gls      = _safe_col(df, "form_goals")
    form_ast      = _safe_col(df, "form_assists")
    xg_cons       = _safe_col(df, "xG_consistency")
    xa_cons       = _safe_col(df, "xA_consistency")
    f10_blend     = _safe_col(df, "form10_blended_xg_xa")
    xa_w5         = _safe_col(df, "xA_form_weighted_5")
    price_pct     = df["price_pct_in_pos"]
    shrink        = (ls_minutes / (ls_minutes + SHRINK_MINUTES)).clip(0, 1)
    pt_frac       = (avg_mins / 90.0).clip(0, 1)
    gls_p90, ast_p90 = gls_per90_raw * shrink, ast_per90_raw * shrink
    df["player_quality_goals"]      = (gls_p90*2.5 + (ls_goals/35)*shrink + xg_cons*0.5 + price_pct*0.3).clip(0, 5)
    df["expected_goals_rate"]       = (gls_p90 * pt_frac).clip(0, 3)
    df["quality_x_minutes"]         = (df["player_quality_goals"] * pt_frac).clip(0, 5)
    df["form_x_quality"]            = (form_gls * df["player_quality_goals"]).clip(0, 3)
    df["xg_quality_blend"]          = (f10_blend*0.6 + xg_cons*0.4).clip(0, 2)
    df["xg_quality_x_minutes"]      = (df["xg_quality_blend"] * pt_frac).clip(0, 2)
    df["player_quality_assists"]    = (ast_p90*2.5 + xa_w5*2.0 + xa_cons*0.5 + price_pct*0.2).clip(0, 5)
    df["expected_assists_rate"]     = (ast_p90 * pt_frac).clip(0, 2)
    df["quality_assists_x_minutes"] = (df["player_quality_assists"] * pt_frac).clip(0, 5)
    df["form_x_quality_assists"]    = (form_ast * df["player_quality_assists"]).clip(0, 2)
    df["xa_quality_blend"]          = (xa_w5*0.7 + xa_cons*0.3).clip(0, 2)
    df["xa_quality_x_minutes"]      = (df["xa_quality_blend"] * pt_frac).clip(0, 2)
    return df


def _add_interaction_features(df):
    def _sdiv(a, bcol, shift=0.1):
        b = _safe_col(df, bcol, shift)
        return a / (b + shift)
    if "form10_blended_xg_xa" in df.columns and "opponent_defense_strength" in df.columns:
        df["xg_vs_opp_def"]    = _sdiv(df["form10_blended_xg_xa"], "opponent_defense_strength")
    if "form_goals" in df.columns and "opponent_defense_strength" in df.columns:
        df["goals_vs_opp_def"] = _sdiv(df["form_goals"], "opponent_defense_strength")
    if "xA_form_weighted_5" in df.columns:
        xa = df["xA_form_weighted_5"]
        if "avg_minutes" in df.columns:
            df["xa_x_minutes"] = xa * (df["avg_minutes"] / 90.0)
        if "opponent_attack_strength" in df.columns:
            df["xa_x_opp_att"] = xa * df["opponent_attack_strength"]
    if "form10_chance_created" in df.columns and "started_last_match" in df.columns:
        df["chance_x_started"] = df["form10_chance_created"] * df["started_last_match"]
    if "volatility_score" in df.columns and "form_assists" in df.columns:
        df["assist_vs_volatility"] = df["form_assists"] / (df["volatility_score"] + 0.01)
    if "team_defense_strength" in df.columns and "opponent_attack_strength" in df.columns:
        df["def_vs_opp_attack"] = _sdiv(df["team_defense_strength"], "opponent_attack_strength", 0.01)
    if "team_cs_last5" in df.columns and "opponent_attack_strength" in df.columns:
        df["cs_form_vs_opp"] = _sdiv(df["team_cs_last5"], "opponent_attack_strength", 0.01)
    if "opp_xG_against" in df.columns and "team_defense_strength" in df.columns:
        df["def_strength_vs_xG"] = _sdiv(df["team_defense_strength"], "opp_xG_against", 0.01)
    if "price" in df.columns:
        df["form_per_price"] = _safe_col(df, "form_points") / (df["price"] + 1)
    if "xA_form_weighted_5" in df.columns and "avg_minutes" in df.columns:
        df["xa_per_minute"] = (df["xA_form_weighted_5"] /
                               (df["avg_minutes"].clip(lower=1) / 90.0 + 0.01)).clip(0, 5)
    if "form_assists" in df.columns:
        df["recent_assist_streak"] = (df["form_assists"] > 0.05).astype(float)
    if "form10_chance_created" in df.columns and "form10_conversion_rate" in df.columns:
        df["chance_quality_index"] = (df["form10_chance_created"] *
                                       _safe_col(df, "form10_conversion_rate")).clip(0, 3)
    if "form10_chance_created" in df.columns and "avg_minutes" in df.columns:
        df["cross_attempt_rate"] = (df["form10_chance_created"] /
                                    (df["avg_minutes"].clip(lower=1) / 90.0 + 0.1)).clip(0, 10)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = _add_rank_features(df)
    df = _add_quality_features(df)
    df = _add_interaction_features(df)
    return df


# ══════════════════════════════════════════════════════════════════════════════
# FULL FEATURE BUILD PIPELINE  (entry point called by model.py)
# ══════════════════════════════════════════════════════════════════════════════

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    End-to-end feature pipeline:
      1. Price repair / imputation
      2. Historical imputation (ImputationPipeline)
      3. Rank / quality / interaction feature engineering
      4. Numeric dtype enforcement
    Called by model.py → main() and the run block.
    """
    log.info("raw input | rows=%d cols=%d", len(df), df.shape[1])
    df = investigate_and_fix_price(df)
    log.info("after price repair | rows=%d cols=%d", len(df), df.shape[1])
    imputer = ImputationPipeline()
    df      = imputer.fit_transform(df)
    log.info("after imputation | rows=%d cols=%d", len(df), df.shape[1])
    df = engineer_features(df)
    log.info("after feature engineering | rows=%d cols=%d", len(df), df.shape[1])
    numeric_enforce_drop = [c for c in BASE_DROP if c in df.columns]
    df = enforce_numeric_dtypes(df, numeric_enforce_drop)
    log.info("after dtype enforcement | rows=%d cols=%d", len(df), df.shape[1])
    return df