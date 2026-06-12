import pandas as pd
import numpy as np
from loguru import logger
from database.db import get_session
from database.models import Fixture, Team


class FixtureAnalyzer:
    """
    Analyze fixtures and build smarter difficulty metrics:
    - Goals scored and conceded for each team (home and away)
    - Time decay weighting to prioritize recent matches
    - Four key ratios: home_attack, home_defense, away_attack, away_defense
    """

    DECAY_FACTOR = 0.85

    def get_finished_fixtures(self) -> pd.DataFrame:
        session = get_session()
        try:
            fixtures = (
                session.query(Fixture)
                .filter(Fixture.finished == True)
                .filter(Fixture.home_score != None)
                .order_by(Fixture.gameweek)
                .all()
            )
            data = [
                {
                    "gameweek":     f.gameweek,
                    "home_team_id": f.home_team_id,
                    "away_team_id": f.away_team_id,
                    "home_score":   f.home_score,
                    "away_score":   f.away_score,
                }
                for f in fixtures
            ]
            return pd.DataFrame(data)
        finally:
            session.close()

    def calc_weighted_avg(self, values: list) -> float:
        """
        Compute weighted average using time decay (recent matches have higher weight).
        Returns 1.0 if the list is empty to represent a neutral baseline.
        """
        if not values:
            return 1.0
        n       = len(values)
        weights = [self.DECAY_FACTOR ** (n - 1 - i) for i in range(n)]
        weighted_sum  = sum(v * w for v, w in zip(values, weights))
        total_weight  = sum(weights)
        return round(weighted_sum / total_weight, 3)

    def build_team_stats(self, fixtures_df: pd.DataFrame) -> dict:
        """
        Build per-team statistics:
        - home_scored / home_conceded
        - away_scored / away_conceded
        """
        teams = set(
            fixtures_df["home_team_id"].tolist() +
            fixtures_df["away_team_id"].tolist()
        )
        team_stats = {}
        for team_id in teams:
            home_games = fixtures_df[
                fixtures_df["home_team_id"] == team_id
            ].sort_values("gameweek")
            away_games = fixtures_df[
                fixtures_df["away_team_id"] == team_id
            ].sort_values("gameweek")

            team_stats[team_id] = {
                "home_scored":   self.calc_weighted_avg(home_games["home_score"].tolist()),
                "home_conceded": self.calc_weighted_avg(home_games["away_score"].tolist()),
                "away_scored":   self.calc_weighted_avg(away_games["away_score"].tolist()),
                "away_conceded": self.calc_weighted_avg(away_games["home_score"].tolist()),
            }
        return team_stats

    def get_opponent_stats_for_player(
        self,
        player_team_id: int,
        opponent_team_id: int,
        is_home: bool,
        team_stats: dict,
        next_gw: int,
        current_gw: int,
    ) -> dict:
        opp         = team_stats.get(opponent_team_id, {})
        gws_away    = next_gw - current_gw
        time_weight = self.DECAY_FACTOR ** max(0, gws_away - 1)

        if is_home:
            attack_exposure  = opp.get("away_conceded", 1.0)
            defense_exposure = opp.get("away_scored",   1.0)
        else:
            attack_exposure  = opp.get("home_conceded", 1.0)
            defense_exposure = opp.get("home_scored",   1.0)

        return {
            "opp_goals_conceded":     round(attack_exposure  * time_weight, 3),
            "opp_goals_scored":       round(defense_exposure * time_weight, 3),
            "opp_goals_conceded_raw": round(attack_exposure,  3),
            "opp_goals_scored_raw":   round(defense_exposure, 3),
            "is_home":                int(is_home),
            "gws_until_match":        gws_away,
            "time_weight":            round(time_weight, 3),
        }

    def build_fixture_features(
        self, players_df: pd.DataFrame, next_gw: int, current_gw: int
    ) -> pd.DataFrame:
        logger.info(f"Building fixture features for GW{next_gw}...")

        fixtures_df = self.get_finished_fixtures()
        if fixtures_df.empty:
            logger.warning("No finished fixtures found!")
            return pd.DataFrame()

        team_stats = self.build_team_stats(fixtures_df)

        session = get_session()
        try:
            upcoming = (
                session.query(Fixture)
                .filter(Fixture.gameweek == next_gw)
                .filter(Fixture.finished == False)
                .all()
            )
        finally:
            session.close()

        if not upcoming:
            logger.warning(f"No upcoming fixtures for GW{next_gw}")
            return pd.DataFrame()

        # Map each team to its upcoming fixture (home/away and opponent)
        fixture_map: dict[int, tuple[bool, int]] = {}
        for fix in upcoming:
            fixture_map[fix.home_team_id] = (True,  fix.away_team_id)
            fixture_map[fix.away_team_id] = (False, fix.home_team_id)

        # Number of gameweeks until next match (used for blank weeks)
        blank_gws = next_gw - current_gw

        results = []
        for _, player in players_df.iterrows():
            team_id = player["team_id"]

            if team_id not in fixture_map:
                # Player has no fixture in this gameweek
                results.append({
                    "player_id":              player["player_id"],
                    "has_fixture":            0,
                    "is_home":                0,
                    "opp_goals_conceded":     0.0,
                    "opp_goals_scored":       0.0,
                    "opp_goals_conceded_raw": 0.0,
                    "opp_goals_scored_raw":   0.0,
                    "gws_until_match":        blank_gws,
                    "time_weight":            0.0,
                })
                continue

            is_home, opponent_id = fixture_map[team_id]
            stats = self.get_opponent_stats_for_player(
                player_team_id=team_id,
                opponent_team_id=opponent_id,
                is_home=is_home,
                team_stats=team_stats,
                next_gw=next_gw,
                current_gw=current_gw,
            )
            results.append({
                "player_id": player["player_id"],
                "has_fixture": 1,
                **stats
            })

        result_df = pd.DataFrame(results)
        logger.success(f"Fixture features built for {len(result_df)} players!")
        return result_df