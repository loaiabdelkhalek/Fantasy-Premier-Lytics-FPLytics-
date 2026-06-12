from loguru import logger
from database.db import get_session
from database.models import Player, PlayerGameweekStats
from sqlalchemy import func


class PlayerDataMerger:

    POSITION_AVG_POINTS = {"GKP": 4.2, "DEF": 4.5, "MID": 5.1, "FWD": 4.8}

    # الـ weights الجديدة — FPL فقط، مفيش fbref
    COMPLETENESS_WEIGHTS = {
        "fpl_gw_data":    0.70,   
        "has_enough_gws": 0.30,  
    }
    ENOUGH_GWS_THRESHOLD = 5

    def _build_gw_count_map(self, session) -> dict:
        """
        query واحدة بدل N queries — بترجع {player_id: gw_count}
        """
        rows = (
            session.query(
                PlayerGameweekStats.player_id,
                func.count(PlayerGameweekStats.id).label("cnt"),
            )
            .group_by(PlayerGameweekStats.player_id)
            .all()
        )
        return {r.player_id: r.cnt for r in rows}

    def calculate_completeness(self, player: Player, gw_count: int = None) -> tuple[float, str]:
        """
        بتحسب data_completeness وبترجع (score, source_label)

        Scoring (FPL only):
          FPL GW data present         → +0.70
          GW count >= 5 (enough data) → +0.30
          Max possible                =  1.00
        """
        score   = 0.0
        sources = []

        if gw_count is None:
            session = get_session()
            try:
                gw_count = (
                    session.query(func.count(PlayerGameweekStats.id))
                    .filter(PlayerGameweekStats.player_id == player.id)
                    .scalar()
                ) or 0
            finally:
                session.close()

        if gw_count > 0:
            score += self.COMPLETENESS_WEIGHTS["fpl_gw_data"]
            sources.append("fpl")

        if gw_count >= self.ENOUGH_GWS_THRESHOLD:
            score += self.COMPLETENESS_WEIGHTS["has_enough_gws"]
            sources.append("fpl_sufficient")

        source_label = "+".join(sources) if sources else "unknown"
        return round(score, 2), source_label

    def get_confidence_level(self, completeness: float) -> str:
        if completeness >= 0.8:
            return "HIGH ✅"
        elif completeness >= 0.5:
            return "MEDIUM ⚠️"
        elif completeness >= 0.2:
            return "LOW ⚠️"
        else:
            return "UNKNOWN ❌"

    def prepare_features(self, player: Player) -> dict:
        session  = get_session()
        features = {}

        try:
            gw_stats = (
                session.query(PlayerGameweekStats)
                .filter(PlayerGameweekStats.player_id == player.id)
                .order_by(PlayerGameweekStats.gameweek.desc())
                .limit(5)
                .all()
            )

            if gw_stats:
                features["avg_points_last_5"]  = sum(g.total_points for g in gw_stats) / len(gw_stats)
                features["avg_minutes_last_5"] = sum(g.minutes for g in gw_stats) / len(gw_stats)
                features["points_source"]      = "fpl_actual"
            else:
                features["avg_points_last_5"]  = self.POSITION_AVG_POINTS.get(player.position, 4.5)
                features["avg_minutes_last_5"] = 70.0
                features["points_source"]      = "position_average"

            gw_count             = len(gw_stats)
            completeness, source = self.calculate_completeness(player, gw_count)
            features["data_completeness"] = completeness
            features["confidence"]        = self.get_confidence_level(completeness)
            features["has_fbref"] = False

        finally:
            session.close()

        return features

    def update_all_players_completeness(self):
        session = get_session()
        try:
            gw_count_map = self._build_gw_count_map(session)

            players = session.query(Player).all()
            for player in players:
                gw_count                 = gw_count_map.get(player.id, 0)
                score, source            = self.calculate_completeness(player, gw_count)
                player.data_completeness = score
                player.data_source       = source

            session.commit()
            logger.success(f"Updated completeness for {len(players)} players.")
        except Exception as e:
            session.rollback()
            logger.error(f"Error updating completeness: {e}")
        finally:
            session.close()

    def get_player_report(self, player_name: str) -> dict:
        session = get_session()
        try:
            player = (
                session.query(Player)
                .filter(Player.name.ilike(f"%{player_name}%"))
                .first()
            )
            if not player:
                return {"error": f"Player '{player_name}' not found"}

            features = self.prepare_features(player)
            return {
                "name":              player.name,
                "position":          player.position,
                "price":             player.price,
                "status":            player.status,
                # fbref_id kept in DB schema but not used in pipeline
                "fbref_id":          player.fbref_id,
                "data_completeness": features["data_completeness"],
                "confidence":        features["confidence"],
                "features":          features,
            }
        finally:
            session.close()