"""
data_processor.py
=================
Fetches data from the FPL API and vaastav GitHub, then writes it to the DB.

Tables written:
  - Team
  - Player
  - Fixture
  - PlayerGameweekStats  (current season via FPLClient async bulk fetch)
  - PlayerGameweekStats  (historical season via FPLHistoricalClient CSV)

Called by main.py:
  processor.run_full_pipeline()       # current season (FPL API)
  processor.run_historical_pipeline() # 2023-24 (vaastav CSV)
"""

import pandas as pd
from loguru import logger
from database.db import get_session
from database.models import Player, Team, PlayerGameweekStats, Fixture
from data_pipeline.fpl_client import FPLClient
from data_pipeline.fpl_historical_client import FPLHistoricalClient
from datetime import datetime

CURRENT_SEASON = "2025-26"


class DataProcessor:

    def __init__(self):
        self.client      = FPLClient()
        self.hist_client = FPLHistoricalClient()

    # ─── Teams ───────────────────────────────────────────
    def save_teams(self, teams_data: list):
        session = get_session()
        try:
            for t in teams_data:
                team = session.get(Team, t["id"]) or Team(id=t["id"])
                team.name       = t["name"]
                team.short_name = t["short_name"]
                team.strength   = t["strength"]
                session.merge(team)
            session.commit()
            logger.success(f"Saved {len(teams_data)} teams.")
        except Exception as e:
            session.rollback()
            logger.error(f"Error saving teams: {e}")
        finally:
            session.close()

    # ─── Players ──────────────────────────────────────────
    def save_players(self, players_data: list):
        position_map = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}
        session = get_session()
        try:
            for p in players_data:
                player = session.get(Player, p["id"]) or Player(id=p["id"])
                player.name             = f"{p['first_name']} {p['second_name']}"
                player.team_id          = p["team"]
                player.position         = position_map.get(p["element_type"], "UNK")
                player.price            = p["now_cost"] / 10
                player.selected_by_pct  = float(p.get("selected_by_percent", 0))
                player.status           = p.get("status", "a")
                player.updated_at       = datetime.utcnow()
                # fpl_id populated so the partial unique index works
                # and player lookups by fpl_id are possible from other modules.
                player.fpl_id           = p["id"]
                session.merge(player)
            session.commit()
            logger.success(f"Saved {len(players_data)} players.")
        except Exception as e:
            session.rollback()
            logger.error(f"Error saving players: {e}")
        finally:
            session.close()

    # ─── Gameweek Stats (BATCHED) ─────────────────────────
    def save_all_players_gw_stats(self, players: list, season: str = CURRENT_SEASON, total_players: int = 0):
        """
        Stores `season` on every row so GW5 of 2023-24 and GW5 of 2024-25
        for the same player are separate records.
        Unique constraint: (player_id, season, gameweek).

        `total_players` (from bootstrap-static) is used to convert the raw
        `selected` count → a real ownership percentage.  If 0, ownership is
        stored as NaN so the fallback to Player.selected_by_pct kicks in.

        Uses a single concurrent async bulk fetch (aiohttp, semaphore=10)
        instead of 829 sequential HTTP requests.
        """
        player_ids = [p["id"] for p in players]
        logger.info(f"Bulk-fetching histories for {len(player_ids)} players (concurrency=10)...")
        histories = self.client.fetch_all_player_histories(player_ids)

        session = get_session()
        saved   = 0
        failed  = 0
        try:
            for i, player in enumerate(players):
                pid        = player["id"]
                gw_history = histories.get(pid, {}).get("history", [])

                for gw in gw_history:
                    stat = (
                        session.query(PlayerGameweekStats)
                        .filter_by(player_id=pid, season=season, gameweek=gw["round"])
                        .first()
                    ) or PlayerGameweekStats(player_id=pid, season=season, gameweek=gw["round"])

                    stat.total_points      = gw.get("total_points", 0)
                    stat.minutes           = gw.get("minutes", 0)
                    stat.was_home          = gw.get("was_home", False)
                    stat.goals_scored      = gw.get("goals_scored", 0)
                    stat.assists           = gw.get("assists", 0)
                    stat.clean_sheets      = gw.get("clean_sheets", 0)
                    stat.goals_conceded    = gw.get("goals_conceded", 0)
                    stat.saves             = gw.get("saves", 0)
                    stat.yellow_cards      = gw.get("yellow_cards", 0)
                    stat.red_cards         = gw.get("red_cards", 0)
                    stat.penalties_saved   = gw.get("penalties_saved", 0)
                    stat.penalties_missed  = gw.get("penalties_missed", 0)
                    stat.penalties_scored  = gw.get("penalties_scored", 0)
                    stat.own_goals         = gw.get("own_goals", 0)
                    stat.bonus             = gw.get("bonus", 0)
                    stat.bps               = gw.get("bps", 0)
                    stat.influence         = float(gw.get("influence",  0) or 0)
                    stat.creativity        = float(gw.get("creativity", 0) or 0)
                    stat.threat            = float(gw.get("threat",     0) or 0)
                    stat.ict_index         = float(gw.get("ict_index",  0) or 0)
                    stat.value             = (gw.get("value", 0) or 0) / 10
                    stat.transfers_in      = gw.get("transfers_in",  0)
                    stat.transfers_out     = gw.get("transfers_out", 0)
                    # Per-GW ownership % — FPL element-summary history exposes
                    # `selected` as a raw player count, NOT a percentage.
                    # Divide by total_players (from bootstrap-static) to get %.
                    # If total_players is unknown, store None so the fallback to
                    # the static Player.selected_by_pct fires in feature_engineer.
                    raw_sel = gw.get("selected", None)
                    if raw_sel is not None and total_players > 0:
                        try:
                            stat.selected_by_pct = round(float(raw_sel) / total_players * 100, 4)
                        except (TypeError, ValueError):
                            stat.selected_by_pct = None
                    else:
                        stat.selected_by_pct = None
                    # xG / xA — available in FPL element-summary history endpoint
                    stat.expected_goals   = float(gw.get("expected_goals",   0) or 0)
                    stat.expected_assists = float(gw.get("expected_assists",  0) or 0)

                    session.merge(stat)
                    saved += 1

                if not gw_history:
                    failed += 1

                if (i + 1) % 100 == 0:
                    session.commit()
                    logger.info(f"DB write progress: {i + 1}/{len(players)}")

            session.commit()
            logger.success(
                f"GW stats saved for season={season}. "
                f"rows={saved}, players_with_no_data={failed}"
            )

        except Exception as e:
            session.rollback()
            logger.error(f"Error saving GW stats: {e}")
        finally:
            session.close()

    # ─── Historical Data (from vaastav GitHub) ────────────
    # Approximate total FPL players per historical season (used to convert
    # vaastav's raw `selected` count → ownership %).
    # Source: public FPL community records; update as needed.
    _HISTORICAL_TOTAL_PLAYERS: dict = {
        "2022-23": 9_000_000,
        "2023-24": 10_500_000,
        "2024-25": 11_000_000,
    }

    def save_historical_gw_stats(self):
        """
        Writes historical GW stats to PlayerGameweekStats with correct season tag.
        Iterates over fpl_historical_client.SEASONS (currently ["2023-24"]).
        Unique constraint: (player_id, season, gameweek) — no collision with current season.
        """
        logger.info("=== Saving historical GW data (vaastav) ===")
        session = get_session()

        try:
            players    = session.query(Player).all()
            name_to_id = {p.name.lower().strip(): p.id for p in players}
        finally:
            session.close()

        for season in self.hist_client.SEASONS:
            df = self.hist_client.get_merged_gw(season)
            if df.empty:
                logger.warning(f"No data for season {season} — skipping.")
                continue

            # Normalise names
            if "name" in df.columns:
                df["name_lower"] = df["name"].astype(str).str.lower().str.strip()
            else:
                fn = df.get("first_name", pd.Series("", index=df.index)).astype(str)
                sn = df.get("second_name", pd.Series("", index=df.index)).astype(str)
                df["name_lower"] = (fn + " " + sn).str.lower().str.strip()

            saved   = 0
            skipped = 0
            no_pid  = 0
            no_gw   = 0

            session = get_session()
            try:
                for _, row in df.iterrows():
                    player_id = name_to_id.get(row["name_lower"])
                    if not player_id:
                        no_pid += 1
                        continue

                    gw = int(row.get("GW", row.get("round", 0)) or 0)
                    if gw <= 0:
                        no_gw += 1
                        continue

                    stat = (
                        session.query(PlayerGameweekStats)
                        .filter_by(player_id=player_id, season=season, gameweek=gw)
                        .first()
                    )

                    # FPLAllMatchesProcessor.run_historical_season() can pick them
                    # up even when the row was written before the xg/xa migration.
                    xg_val = float(row.get("expected_goals", row.get("xG",  0)) or 0)
                    xa_val = float(row.get("expected_assists",row.get("xA", 0)) or 0)

                    if stat:
                        # Only update if we now have real values and old ones are zero.
                        if xg_val > 0 and (stat.expected_goals or 0.0) == 0.0:
                            stat.expected_goals   = xg_val
                            stat.expected_assists = xa_val
                        skipped += 1
                        continue

                    stat = PlayerGameweekStats(player_id=player_id, season=season, gameweek=gw)
                    stat.total_points   = int(row.get("total_points", 0) or 0)
                    stat.minutes        = int(row.get("minutes",       0) or 0)
                    stat.was_home       = bool(row.get("was_home", False))
                    stat.goals_scored   = int(row.get("goals_scored",  0) or 0)
                    stat.assists        = int(row.get("assists",        0) or 0)
                    stat.clean_sheets   = int(row.get("clean_sheets",  0) or 0)
                    stat.goals_conceded = int(row.get("goals_conceded",0) or 0)
                    stat.saves          = int(row.get("saves",         0) or 0)
                    stat.yellow_cards   = int(row.get("yellow_cards",  0) or 0)
                    stat.red_cards      = int(row.get("red_cards",     0) or 0)
                    stat.bonus          = int(row.get("bonus",         0) or 0)
                    stat.bps            = int(row.get("bps",           0) or 0)
                    stat.influence      = float(row.get("influence",   0) or 0)
                    stat.creativity     = float(row.get("creativity",  0) or 0)
                    stat.threat         = float(row.get("threat",      0) or 0)
                    stat.ict_index      = float(row.get("ict_index",   0) or 0)
                    stat.value          = float(row.get("value",       0) or 0) / 10
                    stat.transfers_in   = int(row.get("transfers_in",  0) or 0)
                    stat.transfers_out  = int(row.get("transfers_out", 0) or 0)
                    # FIX: store xG/xA from vaastav CSV (supports both column name formats)
                    stat.expected_goals   = xg_val
                    stat.expected_assists = xa_val
                    # vaastav `selected` = raw player count (not a %).
                    # Divide by approximate season total to get ownership %.
                    raw_sel = row.get("selected", None)
                    season_total = self._HISTORICAL_TOTAL_PLAYERS.get(season, 0)
                    if raw_sel is not None and season_total > 0:
                        try:
                            stat.selected_by_pct = round(float(raw_sel) / season_total * 100, 4)
                        except (TypeError, ValueError):
                            stat.selected_by_pct = None
                    else:
                        stat.selected_by_pct = None

                    try:
                        session.add(stat)
                        session.flush()
                        saved += 1
                    except Exception as row_err:
                        session.rollback()
                        skipped += 1
                        logger.debug(f"  Row skipped: {row_err}")

                session.commit()
                logger.success(
                    f"{season}: saved={saved}, skipped_dup={skipped}, "
                    f"no_player={no_pid}, no_gw={no_gw}"
                )

            except Exception as e:
                session.rollback()
                logger.error(f"Error saving historical stats for {season}: {e}")
            finally:
                session.close()

    # ─── Fixtures ─────────────────────────────────────────
    def save_fixtures(self, fixtures_data: list):
        session = get_session()
        try:
            for f in fixtures_data:
                if f.get("event") is None:
                    continue
                fix = session.get(Fixture, f["id"]) or Fixture(id=f["id"])
                fix.gameweek             = f["event"]
                fix.home_team_id         = f["team_h"]
                fix.away_team_id         = f["team_a"]
                fix.home_team_difficulty = f.get("team_h_difficulty", 3)
                fix.away_team_difficulty = f.get("team_a_difficulty", 3)
                fix.finished             = f.get("finished", False)
                fix.home_score           = f.get("team_h_score")
                fix.away_score           = f.get("team_a_score")
                if f.get("kickoff_time"):
                    fix.kickoff_time = datetime.fromisoformat(
                        f["kickoff_time"].replace("Z", "+00:00")
                    )
                session.merge(fix)
            session.commit()
            logger.success(f"Saved {len(fixtures_data)} fixtures.")
        except Exception as e:
            session.rollback()
            logger.error(f"Error saving fixtures: {e}")
        finally:
            session.close()

    # ─── Full Pipeline ─────────────────────────────────────
    def run_full_pipeline(self):
        """Fetches and saves all current-season data from the FPL API."""
        logger.info("=== Starting Full Data Pipeline ===")

        bootstrap = self.client.get_bootstrap()
        if not bootstrap:
            logger.error("Failed to fetch bootstrap. Aborting.")
            return

        self.save_teams(bootstrap.get("teams", []))
        players = bootstrap.get("elements", [])
        self.save_players(players)

        fixtures = self.client.get_fixtures()
        self.save_fixtures(fixtures)

        total_players = bootstrap.get("total_players", 0)
        logger.info(f"Fetching history for {len(players)} players (total_players={total_players})...")
        self.save_all_players_gw_stats(players, season=CURRENT_SEASON, total_players=total_players)

        logger.success("=== Pipeline Complete! ===")

    def run_historical_pipeline(self):
        """Writes 2023-24 GW stats to PlayerGameweekStats with correct season tag."""
        self.save_historical_gw_stats()