import requests
import time
import io
import pandas as pd
from loguru import logger


class FPLHistoricalClient:
    """
    Fetch historical FPL data from vaastav GitHub repository
    Uses merged_gw.csv which contains all players and all gameweeks
    """

    GITHUB_BASE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"

    # Seasons are ordered from oldest to newest for consistent player id mapping
    SEASONS = ["2022-23", "2024-25"]

    def _get(self, url: str, retries: int = 3) -> any:
        # Simple retry mechanism for HTTP requests
        for attempt in range(retries):
            try:
                response = requests.get(url, timeout=15)
                response.raise_for_status()
                return response
            except requests.RequestException as e:
                logger.warning(f"Attempt {attempt + 1} failed: {e}")
                if attempt < retries - 1:
                    time.sleep(3)
        return None

    def get_merged_gw(self, season: str) -> pd.DataFrame:
        """
        Fetch merged_gw.csv which contains all players and all gameweeks
        More efficient than fetching each player individually
        """
        url = f"{self.GITHUB_BASE}/{season}/gws/merged_gw.csv"
        logger.info(f"Fetching merged_gw for {season}...")
        response = self._get(url)
        if not response:
            logger.error(f"Failed to fetch merged_gw for {season}")
            return pd.DataFrame()

        try:
            df = pd.read_csv(io.StringIO(response.text))
            logger.success(f"Fetched {len(df)} records for {season}")
            return df
        except Exception as e:
            logger.error(f"Error parsing merged_gw for {season}: {e}")
            return pd.DataFrame()

    def get_players_raw(self, season: str) -> pd.DataFrame:
        """Fetch base player information for a given season"""
        url = f"{self.GITHUB_BASE}/{season}/players_raw.csv"
        response = self._get(url)
        if not response:
            return pd.DataFrame()
        try:
            return pd.read_csv(io.StringIO(response.text))
        except Exception:
            return pd.DataFrame()