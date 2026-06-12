"""
fpl_client.py
=============

Client for fetching live data from the official FPL API.

Provides:
  - get_bootstrap()              → teams, players, and gameweek metadata
  - get_fixtures()               → all season fixtures
  - fetch_all_player_histories() → concurrent fetch of player histories

Used by:
  - data_processor.py for saving teams, players, fixtures, and stats
"""

import asyncio
import aiohttp
import requests
import time
from loguru import logger


BASE_URL = "https://fantasy.premierleague.com/api"


class FPLClient:
    """
    Combined synchronous and asynchronous FPL API client.

    Synchronous methods:
      - get_bootstrap()
      - get_fixtures()

    Async bulk method:
      - fetch_all_player_histories() using aiohttp with concurrency control
    """

    # Synchronous request helper with retry logic
    def _get(self, url: str, retries: int = 3) -> dict | None:
        for attempt in range(retries):
            try:
                resp = requests.get(url, timeout=15)
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException as e:
                logger.warning(f"Attempt {attempt + 1} failed ({url}): {e}")
                if attempt < retries - 1:
                    time.sleep(3)
        logger.error(f"All retries exhausted for {url}")
        return None

    def get_bootstrap(self) -> dict | None:
        """
        Fetch bootstrap-static endpoint which includes:
          - elements (players)
          - teams
          - events (gameweeks)
          - element_types (positions)
        """
        logger.info("Fetching FPL bootstrap-static...")
        data = self._get(f"{BASE_URL}/bootstrap-static/")
        if data:
            n_players = len(data.get("elements", []))
            n_teams   = len(data.get("teams", []))
            logger.success(f"Bootstrap: {n_players} players, {n_teams} teams")
        return data

    def get_fixtures(self) -> list:
        """Fetch all fixtures for the current season."""
        logger.info("Fetching fixtures...")
        data = self._get(f"{BASE_URL}/fixtures/")
        if data is None:
            return []
        logger.success(f"Fetched {len(data)} fixtures")
        return data

    # Async method to fetch a single player's history
    async def _fetch_player_history(
        self,
        session: aiohttp.ClientSession,
        player_id: int,
        semaphore: asyncio.Semaphore,
    ) -> tuple[int, dict]:
        url = f"{BASE_URL}/element-summary/{player_id}/"
        async with semaphore:
            for attempt in range(3):
                try:
                    async with session.get(
                        url,
                        timeout=aiohttp.ClientTimeout(total=15)
                    ) as resp:
                        resp.raise_for_status()
                        data = await resp.json()
                        return player_id, data
                except Exception as e:
                    if attempt < 2:
                        await asyncio.sleep(2)
                    else:
                        logger.debug(f"Failed player {player_id}: {e}")
                        return player_id, {}
        return player_id, {}

    # Async bulk fetch for all players
    async def _fetch_all_async(
        self,
        player_ids: list[int],
        concurrency: int = 10
    ) -> dict[int, dict]:
        semaphore = asyncio.Semaphore(concurrency)
        connector = aiohttp.TCPConnector(limit=concurrency)
        results   = {}

        async with aiohttp.ClientSession(connector=connector) as session:
            tasks = [
                self._fetch_player_history(session, pid, semaphore)
                for pid in player_ids
            ]
            for i, coro in enumerate(asyncio.as_completed(tasks)):
                pid, data = await coro
                results[pid] = data
                if (i + 1) % 100 == 0:
                    logger.info(
                        f"  Fetched {i + 1}/{len(player_ids)} player histories..."
                    )

        return results

    def fetch_all_player_histories(
        self,
        player_ids: list[int],
        concurrency: int = 10
    ) -> dict[int, dict]:
        """
        Entry point for fetching player histories using async pool.

        Returns:
          {
            player_id: {
                "history": [...],
                "history_past": [...],
                "fixtures": [...]
            }
          }
        """
        logger.info(
            f"Bulk-fetching histories for {len(player_ids)} players "
            f"(concurrency={concurrency})..."
        )
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Handle environments with active event loop (e.g. notebooks)
                import nest_asyncio
                nest_asyncio.apply()
                results = loop.run_until_complete(
                    self._fetch_all_async(player_ids, concurrency)
                )
            else:
                results = loop.run_until_complete(
                    self._fetch_all_async(player_ids, concurrency)
                )
        except RuntimeError:
            # Fallback if no event loop exists
            results = asyncio.run(
                self._fetch_all_async(player_ids, concurrency)
            )

        logger.success(f"Fetched histories for {len(results)} players.")
        return results