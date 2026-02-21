"""Rate-limited HTTP session wrapper for blockchain API access."""

from __future__ import annotations

import time
import logging
from typing import Any

import requests

logger = logging.getLogger(__name__)


class RateLimitedSession:
    """Thin wrapper around ``requests.Session`` that enforces a maximum
    request rate expressed in *requests per second* (rps).

    Parameters
    ----------
    base_url:
        All relative paths passed to :meth:`get` / :meth:`post` are
        resolved against this URL.
    rps:
        Maximum requests per second.  Use fractional values for rates
        lower than 1 rps (e.g. ``0.17`` -> ~10 requests per minute).
    timeout:
        Default request timeout in seconds.
    """

    def __init__(
        self,
        base_url: str,
        rps: float = 10.0,
        timeout: float = 30.0,
        user_agent: str = "ChainCluster/1.0",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.rps = rps
        self.min_interval = 1.0 / rps if rps > 0 else 0.0
        self.timeout = timeout
        self._last_request_time: float = 0.0
        self._session = requests.Session()
        self._session.headers.update({"User-Agent": user_agent})

    def _wait(self) -> None:
        """Block until the rate limit window allows another request."""
        if self.min_interval <= 0:
            return
        elapsed = time.monotonic() - self._last_request_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_request_time = time.monotonic()

    def _url(self, path: str) -> str:
        if path.startswith("http://") or path.startswith("https://"):
            return path
        return f"{self.base_url}/{path.lstrip('/')}"

    def get(self, path: str, **kwargs: Any) -> requests.Response:
        """Rate-limited GET request."""
        self._wait()
        kwargs.setdefault("timeout", self.timeout)
        url = self._url(path)
        logger.debug("GET %s", url)
        return self._session.get(url, **kwargs)

    def post(self, path: str, **kwargs: Any) -> requests.Response:
        """Rate-limited POST request."""
        self._wait()
        kwargs.setdefault("timeout", self.timeout)
        url = self._url(path)
        logger.debug("POST %s", url)
        return self._session.post(url, **kwargs)

    def close(self) -> None:
        self._session.close()

    def __enter__(self) -> "RateLimitedSession":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
