import os
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from loguru import logger
from .models import Base, PredictionResult

# Resolve project root and load environment variables
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
dotenv_path = os.path.join(root_dir, ".env")
load_dotenv(dotenv_path)

# Read database connection string
DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise ValueError(f"DATABASE_URL is not set. Checked path: {dotenv_path}")

# Initialize engine and session factory
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine)


def init_db():
    """Creates tables if they don't exist."""
    logger.info("Initializing database...")
    Base.metadata.create_all(engine)
    logger.success("Database ready!")


# Column migrations (table, column, type)
_MIGRATIONS: list[tuple] = [
    ("players",               "last_league",       "VARCHAR"),
    # Season column used for unique constraint with gameweek
    ("player_gameweek_stats", "season",            "VARCHAR DEFAULT '2025-26'"),
    # Expected metrics from FPL API history
    ("player_gameweek_stats", "expected_goals",    "FLOAT DEFAULT 0.0"),
    ("player_gameweek_stats", "expected_assists",  "FLOAT DEFAULT 0.0"),
    ("player_all_matches",    "xg",                "FLOAT DEFAULT 0.0"),
    ("player_all_matches",    "xa",                "FLOAT DEFAULT 0.0"),
    # Ownership percentage per gameweek
    ("player_gameweek_stats", "selected_by_pct",   "FLOAT"),
    # Prediction results metadata columns
    ("prediction_results",    "position",          "VARCHAR"),
    ("prediction_results",    "team_id",           "INTEGER"),
    ("prediction_results",    "price",             "FLOAT"),
    ("prediction_results",    "is_home",           "BOOLEAN"),
    ("prediction_results",    "has_fixture",       "BOOLEAN"),
    ("prediction_results",    "updated_at",        "TIMESTAMP"),
]

# Constraints that must always be removed
_DROP_ONLY_CONSTRAINTS: list[tuple] = [
    ("player_gameweek_stats", "uq_player_gw"),
]

# Raw SQL migrations (for indexes or unsupported features)
_RAW_MIGRATIONS: list[tuple] = [
    (
        "partial unique index on players.fpl_id (WHERE fpl_id IS NOT NULL)",
        "CREATE UNIQUE INDEX IF NOT EXISTS uix_players_fpl_id "
        "ON players (fpl_id) WHERE fpl_id IS NOT NULL;",
    ),
]

# Constraint migrations (replace old constraints with new ones)
_CONSTRAINT_MIGRATIONS: list[dict] = [
    {
        "table":       "player_gameweek_stats",
        "drop_old":    "uq_player_gw",
        "add_new":     "uq_player_season_gw",
        "new_columns": "player_id, season, gameweek",
    },
    {
        "table":       "players",
        "drop_old":    "uq_player_name_league_old",
        "add_new":     "uq_player_name_league",
        "new_columns": "name, last_league",
    },
]


def _constraint_exists(conn, table: str, conname: str) -> bool:
    """
    Check if a constraint exists on a specific table.
    """
    row = conn.execute(
        text(
            f"SELECT 1 FROM pg_constraint "
            f"WHERE conname = :name "
            f"AND conrelid = '{table}'::regclass LIMIT 1;"
        ),
        {"name": conname},
    ).fetchone()
    return row is not None


def _ddl_conn():
    """
    Create a connection with AUTOCOMMIT isolation level.
    Each DDL statement runs independently to avoid transaction issues.
    """
    return engine.connect().execution_options(isolation_level="AUTOCOMMIT")


def migrate_db():
    """
    Apply schema migrations in an idempotent way.
    Safe to run multiple times.
    """
    logger.info("Running DB migrations...")
    applied = 0

    # Apply column changes
    for table, column, col_type in _MIGRATIONS:
        sql = text(
            f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS {column} {col_type};"
        )
        try:
            with _ddl_conn() as conn:
                conn.execute(sql)
            logger.debug(f"  column {table}.{column} ({col_type})")
            applied += 1
        except Exception as e:
            logger.error(f"  column migration failed {table}.{column}: {e}")

    # Drop retired constraints
    for table, conname in _DROP_ONLY_CONSTRAINTS:
        try:
            with _ddl_conn() as conn:
                conn.execute(
                    text(f"ALTER TABLE {table} DROP CONSTRAINT IF EXISTS {conname};")
                )
                if _constraint_exists(conn, table, conname):
                    logger.error(
                        f"  constraint {conname} still exists on {table}, manual drop required"
                    )
                else:
                    logger.debug(f"  constraint {conname} removed")
            applied += 1
        except Exception as e:
            logger.warning(f"  failed to drop {conname}: {e}")

    # Apply constraint updates
    for cm in _CONSTRAINT_MIGRATIONS:
        table    = cm["table"]
        drop_old = cm["drop_old"]
        add_new  = cm["add_new"]
        new_cols = cm["new_columns"]

        already_exists = False
        try:
            with _ddl_conn() as conn:
                row = conn.execute(
                    text(
                        f"SELECT 1 FROM pg_constraint "
                        f"WHERE conname = :name "
                        f"AND conrelid = '{table}'::regclass LIMIT 1;"
                    ),
                    {"name": add_new},
                ).fetchone()
                already_exists = row is not None
        except Exception as check_err:
            logger.warning(
                f"  constraint check failed for {add_new}: {check_err}"
            )
            already_exists = True

        if already_exists:
            logger.debug(f"  constraint {add_new} already exists")
            continue

        # Drop old constraint if present
        try:
            with _ddl_conn() as conn:
                conn.execute(
                    text(f"ALTER TABLE {table} DROP CONSTRAINT IF EXISTS {drop_old};")
                )
            logger.debug(f"  dropped {drop_old}")
        except Exception as e:
            logger.warning(f"  could not drop {drop_old}: {e}")

        # Add new constraint safely
        add_sql = text(
            f"""
            DO $$
            BEGIN
                IF NOT EXISTS (
                    SELECT 1 FROM pg_constraint
                    WHERE conname = '{add_new}'
                    AND   conrelid = '{table}'::regclass
                ) THEN
                    ALTER TABLE {table}
                        ADD CONSTRAINT {add_new} UNIQUE ({new_cols});
                END IF;
            END
            $$;
            """
        )
        try:
            with _ddl_conn() as conn:
                conn.execute(add_sql)
            logger.debug(f"  added {add_new} ({new_cols})")
            applied += 1
        except Exception as e:
            logger.error(f"  failed to add {add_new}: {e}")

    # Execute raw SQL migrations
    for desc, sql in _RAW_MIGRATIONS:
        try:
            with _ddl_conn() as conn:
                conn.execute(text(sql))
            logger.debug(f"  raw migration applied: {desc}")
            applied += 1
        except Exception as e:
            logger.error(f"  raw migration failed ({desc}): {e}")

    logger.success(f"Migrations done: {applied} change(s) applied.")


def get_session():
    """Return a new database session."""
    return SessionLocal()