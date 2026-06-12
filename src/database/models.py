from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, ForeignKey, UniqueConstraint
from sqlalchemy.orm import declarative_base, relationship
from datetime import datetime

Base = declarative_base()


class Team(Base):
    __tablename__ = "teams"

    id         = Column(Integer, primary_key=True)
    name       = Column(String, nullable=False)
    short_name = Column(String)
    strength   = Column(Integer)

    # One team can have many players
    players  = relationship("Player", back_populates="team")


class Player(Base):
    __tablename__ = "players"

    # Prevent duplicate players with same name and league
    # fpl_id uniqueness is handled separately using a partial index
    __table_args__ = (
        UniqueConstraint("name", "last_league", name="uq_player_name_league"),
    )

    id              = Column(Integer, primary_key=True)
    name            = Column(String, nullable=False)
    team_id         = Column(Integer, ForeignKey("teams.id"))
    position        = Column(String)
    price           = Column(Float)
    selected_by_pct = Column(Float)
    status          = Column(String)
    updated_at      = Column(DateTime, default=datetime.utcnow)

    # External data source identifiers
    fpl_id      = Column(Integer, nullable=True)
    fbref_id    = Column(String,  nullable=True)
    last_league = Column(String,  nullable=True, default="Premier League")

    # Data quality tracking
    data_completeness = Column(Float, default=0.0)
    data_source       = Column(String, default="unknown")

    # Relationships
    team        = relationship("Team", back_populates="players")
    gw_stats    = relationship("PlayerGameweekStats", back_populates="player")
    all_matches = relationship("PlayerAllMatches", back_populates="player")


class PlayerGameweekStats(Base):
    __tablename__ = "player_gameweek_stats"

    # Unique constraint ensures no duplicate records per player, season, and gameweek
    __table_args__ = (
        UniqueConstraint("player_id", "season", "gameweek", name="uq_player_season_gw"),
    )

    id        = Column(Integer, primary_key=True, autoincrement=True)
    player_id = Column(Integer, ForeignKey("players.id"))

    # Season is required to separate gameweeks across different years
    season    = Column(String, nullable=True, default="2024-25")

    gameweek  = Column(Integer)

    # Core performance stats
    total_points     = Column(Integer, default=0)
    minutes          = Column(Integer, default=0)
    was_home         = Column(Boolean)

    goals_scored     = Column(Integer, default=0)
    assists          = Column(Integer, default=0)

    clean_sheets     = Column(Integer, default=0)
    goals_conceded   = Column(Integer, default=0)
    saves            = Column(Integer, default=0)

    # Discipline and penalties
    yellow_cards      = Column(Integer, default=0)
    red_cards         = Column(Integer, default=0)
    penalties_saved   = Column(Integer, default=0)
    penalties_missed  = Column(Integer, default=0)
    penalties_scored  = Column(Integer, default=0)
    own_goals         = Column(Integer, default=0)

    # Bonus system
    bonus = Column(Integer, default=0)
    bps   = Column(Integer, default=0)

    # Advanced expected metrics
    expected_goals   = Column(Float, default=0.0)
    expected_assists = Column(Float, default=0.0)

    # ICT metrics
    influence  = Column(Float, default=0.0)
    creativity = Column(Float, default=0.0)
    threat     = Column(Float, default=0.0)
    ict_index  = Column(Float, default=0.0)

    # Transfer and ownership data
    value           = Column(Float)
    transfers_in    = Column(Integer, default=0)
    transfers_out   = Column(Integer, default=0)
    selected_by_pct = Column(Float, nullable=True)

    # Relationship back to player
    player = relationship("Player", back_populates="gw_stats")


class PlayerAllMatches(Base):
    """
    Unified table storing all player matches across sources.
    """
    __tablename__ = "player_all_matches"

    # Prevent duplicate match entries per source
    __table_args__ = (
        UniqueConstraint("player_id", "match_date", "source", name="uq_player_match_source"),
    )

    id        = Column(Integer, primary_key=True, autoincrement=True)
    player_id = Column(Integer, ForeignKey("players.id"))

    # Match metadata
    match_date  = Column(DateTime, nullable=False)
    season      = Column(String)
    competition = Column(String)
    gameweek    = Column(Integer, nullable=True)
    was_home    = Column(Boolean)
    opponent_id = Column(Integer, nullable=True)

    # Performance metrics
    minutes          = Column(Integer, default=0)
    goals_scored     = Column(Integer, default=0)
    assists          = Column(Integer, default=0)
    clean_sheets     = Column(Integer, default=0)
    goals_conceded   = Column(Integer, default=0)
    saves            = Column(Integer, default=0)
    def_contribution = Column(Float,   default=0.0)

    # FPL-specific metrics
    total_points = Column(Integer, nullable=True)
    bonus        = Column(Integer, nullable=True)
    ict_index    = Column(Float,   nullable=True)
    xg           = Column(Float,   default=0.0)
    xa           = Column(Float,   default=0.0)

    # Data source identifier
    source = Column(String)

    # Relationship back to player
    player = relationship("Player", back_populates="all_matches")


class Fixture(Base):
    __tablename__ = "fixtures"

    id                   = Column(Integer, primary_key=True)
    gameweek             = Column(Integer)
    home_team_id         = Column(Integer, ForeignKey("teams.id"))
    away_team_id         = Column(Integer, ForeignKey("teams.id"))
    home_team_difficulty = Column(Integer)
    away_team_difficulty = Column(Integer)
    finished             = Column(Boolean, default=False)
    home_score           = Column(Integer)
    away_score           = Column(Integer)
    kickoff_time         = Column(DateTime)


class PredictionResult(Base):
    """
    Stores per-player predictions for a specific gameweek.
    One row per (player_id, gameweek, season) — upserted on every run.
    """
    __tablename__ = "prediction_results"

    __table_args__ = (
        UniqueConstraint(
            "player_id", "gameweek", "season",
            name="uq_prediction_player_gw_season",
        ),
    )

    id        = Column(Integer, primary_key=True, autoincrement=True)
    player_id = Column(Integer, ForeignKey("players.id"), nullable=False)
    gameweek  = Column(Integer, nullable=False)
    season    = Column(String, nullable=False)

    # Core predictions
    pred_goals        = Column(Float, nullable=True)
    pred_assists      = Column(Float, nullable=True)
    pred_clean_sheets = Column(Float, nullable=True)
    pred_points       = Column(Float, nullable=True)

    # Metadata — useful for debugging / API responses
    position    = Column(String, nullable=True)
    team_id     = Column(Integer, nullable=True)
    price       = Column(Float, nullable=True)
    is_home     = Column(Boolean, nullable=True)
    has_fixture = Column(Boolean, nullable=True)

    created_at  = Column(DateTime, default=datetime.utcnow)
    updated_at  = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationship
    player = relationship("Player")