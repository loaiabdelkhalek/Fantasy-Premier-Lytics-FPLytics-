"""
all_matches_processor.py — v9
==============================

Converts PlayerGameweekStats → PlayerAllMatches (source='fpl').

Data flow:
  PlayerGameweekStats (season="2025-26")  → PlayerAllMatches (source='fpl')
  vaastav merged_gw.csv (2024-25, 2022-23) → PlayerAllMatches (source='fpl')
  FeatureEngineer._load_fpl_matches()     ← PlayerAllMatches (source='fpl')

Run order (see main.py):
  1. DataProcessor.run_full_pipeline()       → populates PlayerGameweekStats (2025-26)
  2. DataProcessor.run_historical_pipeline() → populates PlayerGameweekStats (2024-25, 2022-23)
  3. FPLAllMatchesProcessor.run_all()        → THIS FILE (bridge step)
  4. FeatureEngineer.build_full_feature_set()

Changes v9:
  - HISTORICAL_SEASONS list instead of single HISTORICAL_SEASON constant.
  - run_historical_season(season) takes a season param; run_all() loops over all.
  - SEASON_START_DATES: correct kickoff fallback date per season.
  - run_current_season(): patches xg/xa on existing rows that were stored as 0.0
    (happens when the xg/xa columns were added by migration AFTER first data write).
  - Historical xg/xa: accepts both 'expected_goals' and legacy 'xG' column names
    so 2022-23 CSV (which may lack the newer column name) is handled correctly.
"""

import re
import unicodedata
from datetime import datetime
from loguru import logger

import pandas as pd

from database.db import get_session
from database.models import Player, PlayerAllMatches, PlayerGameweekStats
from data_pipeline.fpl_historical_client import FPLHistoricalClient

CURRENT_SEASON = "2025-26"

# All historical seasons to process, oldest first so player-id assignment is stable.
HISTORICAL_SEASONS = ["2022-23", "2024-25"]

# Fallback season-start dates used when merged_gw.csv has no kickoff_time column.
SEASON_START_DATES: dict[str, datetime] = {
    "2022-23": datetime(2022, 8, 5),
    "2023-24": datetime(2023, 8, 11),
    "2024-25": datetime(2024, 8, 16),
}

# Historical-only players are assigned IDs starting here,
# safely above any FPL API player ID (currently up to ~900).
HISTORICAL_ONLY_ID_START = 100_000


# ── Shared name normaliser ────────────────────────────────────────────────────
def _norm(s: str) -> str:
    """Lowercase, strip accents, keep only a-z and spaces."""
    s = str(s).strip().lower()
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z\s]", "", s)).strip()


# ── vaastav position → FPL position ──────────────────────────────────────────
_VAASTAV_POS_MAP = {"GK": "GKP", "GKP": "GKP",
                    "DEF": "DEF", "MID": "MID", "FWD": "FWD"}


def _parse_xg_xa(row: pd.Series) -> tuple[float, float]:
    """
    Reads xG from 'expected_goals' (2024-25+) or 'xG' (older vaastav format).
    Returns (xg, xa) as floats, defaulting to 0.0.
    """
    xg = float(row.get("expected_goals", row.get("xG", 0)) or 0)
    xa = float(row.get("expected_assists", row.get("xA", 0)) or 0)
    return xg, xa


class FPLAllMatchesProcessor:
    """
    Converts PlayerGameweekStats → PlayerAllMatches (source='fpl').
    """

    BATCH_SIZE = 500

    # ── Fixture date + opponent lookup ────────────────────────────────────
    def _build_fixture_map(self, session) -> dict:
        """
        Returns {(team_id, gameweek): (kickoff_datetime, opponent_id, was_home)}.
        For DGWs takes the earliest kickoff per team.
        """
        from database.models import Fixture
        fixtures = session.query(Fixture).all()
        result: dict = {}
        for f in fixtures:
            if not f.kickoff_time or not f.gameweek:
                continue
            kt = f.kickoff_time
            if hasattr(kt, "tzinfo") and kt.tzinfo is not None:
                kt = kt.replace(tzinfo=None)

            for team_id, opponent_id, is_home in [
                (f.home_team_id, f.away_team_id, True),
                (f.away_team_id, f.home_team_id, False),
            ]:
                key = (team_id, f.gameweek)
                if key not in result or kt < result[key][0]:
                    result[key] = (kt, opponent_id, is_home)
        return result

    # ── def_contribution proxy ────────────────────────────────────────────
    @staticmethod
    def _def_contribution(stat) -> float:
        bps = float(getattr(stat, "bps", 0) or 0)
        return max(0.0, bps * 0.2)

    # ── Current season (2025-26) ──────────────────────────────────────────
    def run_current_season(self) -> dict:
        """
        Reads ONLY 2025-26 PlayerGameweekStats → writes to PlayerAllMatches.

        FIX (v9 — xG/xA patch):
          If a PlayerAllMatches row already exists but its xg == 0.0 AND xa == 0.0,
          AND the source PlayerGameweekStats now has non-zero expected_goals/assists,
          we update the values.  This fixes the case where the xg/xa columns were
          added by migrate_db() AFTER the first data write, leaving all rows at 0.0.
        """
        logger.info(f"=== FPLAllMatchesProcessor: current season ({CURRENT_SEASON}) ===")

        session = get_session()
        try:
            player_team = {p.id: p.team_id for p in session.query(Player).all()}
            fixture_map = self._build_fixture_map(session)
            gw_stats = (
                session.query(PlayerGameweekStats)
                .filter(PlayerGameweekStats.season == CURRENT_SEASON)
                .all()
            )
        except Exception as e:
            session.close()
            logger.error(f"Failed to load data: {e}")
            return {}
        finally:
            session.close()

        logger.info(f"  Loaded {len(gw_stats)} GW rows for {CURRENT_SEASON}")

        session = get_session()
        saved    = 0
        updated  = 0
        skipped  = 0
        no_fix   = 0
        no_team  = 0
        try:
            for stat in gw_stats:
                team_id = player_team.get(stat.player_id)
                if not team_id:
                    no_team += 1
                    continue

                fixture_info = fixture_map.get((team_id, stat.gameweek))
                if not fixture_info:
                    no_fix += 1
                    continue

                kickoff, opponent_id, was_home_fix = fixture_info
                was_home = stat.was_home if stat.was_home is not None else was_home_fix

                xg_new = float(getattr(stat, "expected_goals",  None) or 0.0)
                xa_new = float(getattr(stat, "expected_assists", None) or 0.0)

                existing = (
                    session.query(PlayerAllMatches)
                    .filter_by(player_id=stat.player_id, match_date=kickoff, source="fpl")
                    .first()
                )
                if existing:
                    # xG/xA patch: always sync if the source stat now has values.
                    # This covers both the zero-fallback case (migration ran after
                    # first write) and stale values from a previous partial run.
                    changed = False
                    if xg_new != (existing.xg or 0.0):
                        existing.xg = xg_new
                        changed = True
                    if xa_new != (existing.xa or 0.0):
                        existing.xa = xa_new
                        changed = True
                    if changed:
                        updated += 1
                    else:
                        skipped += 1
                    continue

                session.add(PlayerAllMatches(
                    player_id        = stat.player_id,
                    match_date       = kickoff,
                    season           = CURRENT_SEASON,
                    competition      = "PL",
                    gameweek         = stat.gameweek,
                    source           = "fpl",
                    was_home         = was_home,
                    opponent_id      = opponent_id,
                    minutes          = stat.minutes        or 0,
                    goals_scored     = stat.goals_scored   or 0,
                    assists          = stat.assists        or 0,
                    clean_sheets     = stat.clean_sheets   or 0,
                    goals_conceded   = stat.goals_conceded or 0,
                    saves            = stat.saves          or 0,
                    def_contribution = self._def_contribution(stat),
                    total_points     = stat.total_points   or 0,
                    bonus            = stat.bonus          or 0,
                    ict_index        = float(stat.ict_index or 0.0),
                    xg               = xg_new,
                    xa               = xa_new,
                ))
                saved += 1

                if saved % self.BATCH_SIZE == 0:
                    session.commit()
                    logger.info(f"  Committed {saved} FPL rows so far...")

            session.commit()
            logger.success(
                f"Current season done: saved={saved}, xg_xa_patched={updated}, "
                f"skipped_dup={skipped}, no_fixture={no_fix}, no_team={no_team}"
            )
            return {"saved": saved, "updated": updated, "skipped": skipped, "no_fixture": no_fix}

        except Exception as e:
            session.rollback()
            logger.error(f"FPLAllMatchesProcessor.run_current_season error: {e}")
            raise
        finally:
            session.close()

    # ── Historical-only player insertion ─────────────────────────────────
    def _insert_historical_only_players(
        self,
        df: pd.DataFrame,
        name_map: dict,
        norm_to_id: dict,
    ) -> tuple[dict, dict]:
        """
        Players not found in the current FPL players table are inserted as
        'historical-only' records (id >= HISTORICAL_ONLY_ID_START) so their
        match rows can be stored and used for form features.
        """
        logger.info("  Pre-scanning for unmatched historical players...")

        if "name" in df.columns:
            names_series = df["name"].astype(str).str.lower().str.strip()
        else:
            fn = df.get("first_name", pd.Series("", index=df.index)).astype(str)
            sn = df.get("second_name", pd.Series("", index=df.index)).astype(str)
            names_series = (fn + " " + sn).str.lower().str.strip()

        pos_series = df.get("position", pd.Series("MID", index=df.index)).astype(str)

        _norm_names = list(norm_to_id.keys())
        _fuzzy_cache: dict = {}

        def _is_matchable(raw: str, norm: str) -> bool:
            if raw in name_map or norm in norm_to_id:
                return True
            if norm in _fuzzy_cache:
                return _fuzzy_cache[norm]
            try:
                from rapidfuzz import process, fuzz
                result = process.extractOne(
                    norm, _norm_names, scorer=fuzz.WRatio, score_cutoff=88
                )
                matchable = result is not None
                _fuzzy_cache[norm] = matchable
                return matchable
            except ImportError:
                _fuzzy_cache[norm] = False
                return False

        unmatched: dict[str, str] = {}
        for raw, pos in zip(names_series, pos_series):
            if raw in unmatched:
                continue
            if _is_matchable(raw, _norm(raw)):
                continue
            unmatched[raw] = _VAASTAV_POS_MAP.get(str(pos).upper().strip(), "MID")

        if not unmatched:
            logger.info("  No unmatched historical players — nothing to insert.")
            return name_map, norm_to_id

        logger.info(f"  Found {len(unmatched)} unmatched names — inserting as historical-only players...")

        session = get_session()
        try:
            max_existing = session.query(Player).order_by(Player.id.desc()).first()
            max_id = max_existing.id if max_existing else 0
        finally:
            session.close()

        next_id = max(max_id + 1, HISTORICAL_ONLY_ID_START)

        new_players: list[dict] = []
        for raw_name, position in unmatched.items():
            title_name = raw_name.title()
            norm_name  = _norm(raw_name)
            new_players.append({
                "id": next_id, "name": title_name,
                "position": position,
                "norm_name": norm_name, "raw_name": raw_name,
            })
            name_map[raw_name]    = next_id
            norm_to_id[norm_name] = next_id
            next_id += 1

        session = get_session()
        inserted = 0
        try:
            for p_data in new_players:
                existing = (
                    session.query(Player)
                    .filter(
                        Player.name        == p_data["name"],
                        Player.last_league == "historical-only",
                    )
                    .first()
                )
                if existing:
                    name_map[p_data["raw_name"]]    = existing.id
                    norm_to_id[p_data["norm_name"]] = existing.id
                    continue
                session.add(Player(
                    id                = p_data["id"],
                    name              = p_data["name"],
                    position          = p_data["position"],
                    last_league       = "historical-only",
                    data_completeness = 0.0,
                    data_source       = "historical-only",
                ))
                inserted += 1

            session.commit()
            logger.success(f"  Inserted {inserted} historical-only player records.")
        except Exception as e:
            session.rollback()
            logger.error(f"  Failed to insert historical-only players: {e}")
        finally:
            session.close()

        return name_map, norm_to_id

    # ── Historical season (single season) ─────────────────────────────────
    def run_historical_season(self, season: str) -> dict:
        """
        Reads vaastav merged_gw.csv for `season` and writes to PlayerAllMatches.

        Skip reason categories:
          no_pid_exact  — name not matched (exact)
          no_pid_fuzzy  — fuzzy match also failed
          bad_date      — kickoff_time parse failed
          duplicate     — row already in PlayerAllMatches

        v9: accepts 'expected_goals'/'xG' and 'expected_assists'/'xA' column
            names so both 2024-25 and 2022-23 CSVs parse correctly.
        v10 (FIX): populates opponent_id using 'opponent_team' column so that
            h2h_* features work for historical seasons.
        """
        logger.info(f"=== FPLAllMatchesProcessor: historical ({season}) ===")

        hist_client = FPLHistoricalClient()
        df = hist_client.get_merged_gw(season)
        if df.empty:
            logger.error(f"Historical merged_gw.csv empty for {season} -- skipping.")
            return {}

        # ── Build team-name → team_id lookup ─────────────────────────────
        session = get_session()
        try:
            from database.models import Team
            teams = session.query(Team).all()
        finally:
            session.close()

        # Build multiple lookup keys per team: full name, short name, normalised
        _team_name_map: dict[str, int] = {}
        for t in teams:
            for alias in [t.name, t.short_name]:
                if alias:
                    _team_name_map[alias.lower().strip()] = t.id
                    _team_name_map[_norm(alias)] = t.id

        def _resolve_team_id(raw: str) -> int | None:
            if not raw or pd.isna(raw):
                return None
            key = str(raw).lower().strip()
            tid = _team_name_map.get(key) or _team_name_map.get(_norm(key))
            if tid:
                return tid
            # Fallback: partial match (first word)
            for name_key, tid in _team_name_map.items():
                if key in name_key or name_key in key:
                    return tid
            return None

        session = get_session()
        try:
            players   = session.query(Player).all()
            name_map  = {p.name.lower().strip(): p.id for p in players}
        finally:
            session.close()

        norm_to_id = {_norm(n): pid for n, pid in name_map.items()}

        # ── Parse name + date columns ─────────────────────────────────────
        name_col = "name" if "name" in df.columns else None
        if name_col is None:
            fn = df.get("first_name", pd.Series("", index=df.index)).astype(str)
            sn = df.get("second_name", pd.Series("", index=df.index)).astype(str)
            df["__name__"] = (fn + " " + sn).str.lower().str.strip()
        else:
            df["__name__"] = df[name_col].astype(str).str.lower().str.strip()

        df["__name_norm__"] = df["__name__"].map(_norm)

        if "kickoff_time" in df.columns:
            df["__kt__"] = pd.to_datetime(df["kickoff_time"], errors="coerce", utc=True)
            df["__kt__"] = df["__kt__"].dt.tz_localize(None)
        else:
            # Fallback: estimate kickoff from GW number and season start date.
            season_start = SEASON_START_DATES.get(season, datetime(2022, 8, 5))
            df["__kt__"] = df["GW"].apply(
                lambda gw: season_start + pd.Timedelta(weeks=int(gw) - 1)
            )
            logger.warning(
                f"  No kickoff_time column in {season} CSV — "
                f"estimating from GW + season_start={season_start.date()}"
            )

        # ── Insert historical-only players BEFORE the main loop ───────────
        name_map, norm_to_id = self._insert_historical_only_players(
            df, name_map, norm_to_id
        )

        # ── Fuzzy match cache (rebuilt with updated norm_to_id) ───────────
        _fuzzy_cache: dict = {}
        _norm_names = list(norm_to_id.keys())

        def _resolve_player_id(raw_name: str, norm_name: str) -> tuple:
            """Returns (player_id, method): method in 'exact','norm','fuzzy','none'."""
            pid = name_map.get(raw_name)
            if pid:
                return pid, "exact"

            pid = norm_to_id.get(norm_name)
            if pid:
                return pid, "norm"

            if norm_name in _fuzzy_cache:
                return _fuzzy_cache[norm_name]

            try:
                from rapidfuzz import process, fuzz
                result = process.extractOne(
                    norm_name, _norm_names, scorer=fuzz.WRatio, score_cutoff=88
                )
                if result:
                    best_norm, score, _ = result
                    pid = norm_to_id.get(best_norm)
                    _fuzzy_cache[norm_name] = (pid, f"fuzzy@{score:.0f}")
                    return pid, f"fuzzy@{score:.0f}"
            except ImportError:
                pass

            _fuzzy_cache[norm_name] = (None, "none")
            return None, "none"

        # ── Write to PlayerAllMatches ─────────────────────────────────────
        session = get_session()
        saved         = 0
        skipped_dup   = 0
        no_pid_exact  = 0
        no_pid_fuzzy  = 0
        bad_date      = 0
        fuzzy_matched = 0
        unmatched_sample: list[str] = []

        try:
            for _, row in df.iterrows():
                raw_name  = row["__name__"]
                norm_name = row["__name_norm__"]

                pid, method = _resolve_player_id(raw_name, norm_name)

                if pid is None:
                    if method == "none":
                        no_pid_fuzzy += 1
                        if len(unmatched_sample) < 20:
                            unmatched_sample.append(raw_name)
                    else:
                        no_pid_exact += 1
                    continue

                if "fuzzy" in method:
                    fuzzy_matched += 1

                kt = row["__kt__"]
                if pd.isna(kt):
                    bad_date += 1
                    continue

                kt_dt = kt.to_pydatetime() if hasattr(kt, "to_pydatetime") else kt

                gw      = int(row.get("GW", row.get("round", 0)) or 0)
                bps_val = float(row.get("bps", 0) or 0)
                xg, xa  = _parse_xg_xa(row)

                # FIX: vaastav opponent_team is a numeric FPL team code (1-20).
                # _resolve_team_id() does string lookups against team names and
                # always returned None for raw integers.  Try int cast first.
                opp_raw = row.get("opponent_team", row.get("opponent", None))
                opp_id: int | None = None
                if opp_raw is not None and str(opp_raw).strip() != "" and not pd.isna(opp_raw):
                    try:
                        opp_id = int(float(opp_raw))   # handles "3", "3.0", 3
                    except (ValueError, TypeError):
                        opp_id = _resolve_team_id(str(opp_raw))

                existing = (
                    session.query(PlayerAllMatches)
                    .filter_by(player_id=pid, match_date=kt_dt, source="fpl")
                    .first()
                )
                if existing:
                    # FIX: patch xg/xa and opponent_id for rows written before
                    # the migration added these columns (same as run_current_season).
                    changed = False
                    if xg != (existing.xg or 0.0):
                        existing.xg = xg;  changed = True
                    if xa != (existing.xa or 0.0):
                        existing.xa = xa;  changed = True
                    if opp_id is not None and existing.opponent_id is None:
                        existing.opponent_id = opp_id;  changed = True
                    if not changed:
                        skipped_dup += 1
                    continue

                session.add(PlayerAllMatches(
                    player_id        = pid,
                    match_date       = kt_dt,
                    season           = season,
                    competition      = "PL",
                    gameweek         = gw if gw > 0 else None,
                    source           = "fpl",
                    was_home         = bool(row.get("was_home", False)),
                    opponent_id      = opp_id,
                    minutes          = int(row.get("minutes",       0) or 0),
                    goals_scored     = int(row.get("goals_scored",  0) or 0),
                    assists          = int(row.get("assists",        0) or 0),
                    clean_sheets     = int(row.get("clean_sheets",  0) or 0),
                    goals_conceded   = int(row.get("goals_conceded",0) or 0),
                    saves            = int(row.get("saves",         0) or 0),
                    def_contribution = max(0.0, bps_val * 0.2),
                    total_points     = int(row.get("total_points",  0) or 0),
                    bonus            = int(row.get("bonus",         0) or 0),
                    ict_index        = float(row.get("ict_index",   0) or 0),
                    xg               = xg,
                    xa               = xa,
                ))
                saved += 1

                if saved % self.BATCH_SIZE == 0:
                    session.commit()
                    logger.info(f"  Committed {saved} historical rows so far...")

            session.commit()

            total_rows = len(df)
            match_rate = saved / max(total_rows, 1) * 100
            logger.success(
                f"{season}: saved={saved}/{total_rows} ({match_rate:.1f}%) | "
                f"dup={skipped_dup} | bad_date={bad_date} | "
                f"fuzzy_matched={fuzzy_matched} | still_unmatched={no_pid_fuzzy}"
            )
            if no_pid_fuzzy > 0:
                logger.warning(
                    f"  {no_pid_fuzzy} rows still unmatched after historical-only insertion.\n"
                    "  First 20 unmatched names:\n"
                    + "\n".join(f"    - {n}" for n in unmatched_sample)
                )
                if no_pid_fuzzy > total_rows * 0.10:
                    logger.error(
                        f"  Unmatched rate {no_pid_fuzzy/total_rows*100:.1f}% > 10%! "
                        "Review _insert_historical_only_players or name normalisation."
                    )

            return {
                "season": season,
                "saved": saved, "skipped_dup": skipped_dup,
                "no_player_match": no_pid_fuzzy, "bad_date": bad_date,
                "fuzzy_matched": fuzzy_matched,
            }

        except Exception as e:
            session.rollback()
            logger.error(f"FPLAllMatchesProcessor.run_historical_season({season}) error: {e}")
            raise
        finally:
            session.close()

    def run_all(self) -> None:
        """Run current season then all historical seasons."""
        self.run_current_season()
        for season in HISTORICAL_SEASONS:
            self.run_historical_season(season)


def _date_to_season(dt: datetime) -> str:
    year  = dt.year
    month = dt.month
    if month >= 8:
        return f"{year}-{str(year + 1)[-2:]}"
    else:
        return f"{year - 1}-{str(year)[-2:]}"