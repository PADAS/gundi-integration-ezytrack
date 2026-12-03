"""Client for the Ezypro Integration API (EzyTrack's fleet platform).

This module only talks to Ezypro. It takes plain values, returns plain data,
and raises the errors below so the caller can decide what to do about them.
It does not retry: retries belong to the action handlers.

API reference: "Ezypro Integration API" (https://ezytrack-api.ezytrack.co.zw/api/v1).
- POST /auth with email and password returns a bearer token that never
  expires. Signing in again replaces the previous token.
- Data paths start with the organisation name: /<organisation>/assets, ...
- /history needs from/to (at most 31 days apart) and is paginated
  (page from 1, pageSize up to 500). It must be asked by device serial
  (imei): asking by assetId returns 500 "Something went wrong." even though
  the doc lists both.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import quote

import httpx

DEFAULT_BASE_URL = "https://ezytrack-api.ezytrack.co.zw/api/v1"
DEFAULT_TIMEOUT = 30.0
MAX_PAGE_SIZE = 500
MAX_HISTORY_WINDOW = timedelta(days=31)


class EzytrackError(Exception):
    """Ezypro answered with an error, or could not be reached."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class EzytrackConnectionError(EzytrackError):
    """Ezypro could not be reached (no answer, timeout, connection refused)."""


class EzytrackAuthError(EzytrackError):
    """Ezypro did not accept the credentials or the token (sign-in failed or 401)."""


class EzytrackTwoFactorRequired(EzytrackAuthError):
    """The Ezypro user has two-factor sign-in on, so it can't sign in unattended."""


class EzytrackPermissionError(EzytrackError):
    """The Ezypro user is not allowed to use the Integration API (403)."""


class EzytrackNotFoundError(EzytrackError):
    """Ezypro could not find the organisation or vehicle (404)."""


@dataclass
class SignInResult:
    token: str
    organisation_name: Optional[str]


def _format_time(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    value = value.astimezone(timezone.utc)
    return value.strftime("%Y-%m-%dT%H:%M:%S.") + f"{value.microsecond // 1000:03d}Z"


def history_windows(start: datetime, end: datetime, window: timedelta = MAX_HISTORY_WINDOW) -> List[tuple]:
    """Split [start, end] into consecutive windows, oldest first.

    Ezypro accepts 31 days at most per request, so `window` is capped there.
    """
    window = min(window, MAX_HISTORY_WINDOW)
    windows = []
    window_start = start
    while window_start < end:
        window_end = min(window_start + window, end)
        windows.append((window_start, window_end))
        window_start = window_end
    return windows


class EzytrackClient:

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT,
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ):
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = timeout
        self._transport = transport

    def _http(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=self.timeout, transport=self._transport)

    async def sign_in(self, email: str, password: str) -> SignInResult:
        """Sign in and get a new token. This replaces any token the user had before."""
        async with self._http() as http:
            try:
                response = await http.post(
                    f"{self.base_url}/auth",
                    json={"email": email, "password": password},
                )
            except httpx.TransportError as e:
                raise EzytrackConnectionError(f"Could not reach Ezypro: {e}") from e

        body = _json_or_empty(response)
        if response.status_code in (400, 401):
            raise EzytrackAuthError(
                body.get("message") or "Ezypro did not accept the email and password.",
                status_code=response.status_code,
            )
        _raise_for_status(response, body)

        data = body.get("data") or {}
        if body.get("twoFactorRequired") or data.get("twoFactorRequired"):
            raise EzytrackTwoFactorRequired(
                "This Ezypro user has two-factor sign-in turned on.",
                status_code=response.status_code,
            )
        token = data.get("token")
        if not token:
            raise EzytrackAuthError(
                body.get("message") or "Ezypro signed in but did not return a token.",
                status_code=response.status_code,
            )
        user = data.get("user") or {}
        return SignInResult(token=token, organisation_name=user.get("organisationName"))

    async def get_assets(self, token: str, organisation: str) -> List[Dict[str, Any]]:
        """List the vehicles this user can see."""
        body = await self._request("GET", token, organisation, "/assets")
        return _items(body)

    async def get_history(
        self,
        token: str,
        organisation: str,
        imei: str,
        start: datetime,
        end: datetime,
        page_size: int = MAX_PAGE_SIZE,
    ) -> List[Dict[str, Any]]:
        """All GPS points for one device between start and end, every page."""
        points: List[Dict[str, Any]] = []
        for window_start, window_end in history_windows(start, end):
            page = 1
            fetched = 0
            while True:
                body = await self._request(
                    "POST",
                    token,
                    organisation,
                    "/history",
                    json={
                        "imei": imei,
                        "from": _format_time(window_start),
                        "to": _format_time(window_end),
                        "page": page,
                        "pageSize": page_size,
                    },
                )
                items = _items(body)
                points.extend(items)
                fetched += len(items)
                total = (body.get("data") or {}).get("totalCount") or 0
                # Count what came back, not what was asked for, in case
                # Ezypro sends fewer rows per page than requested.
                if not items or fetched >= total:
                    break
                page += 1
        return points

    async def _request(
        self, method: str, token: str, organisation: str, path: str, json: Optional[dict] = None
    ) -> dict:
        url = f"{self.base_url}/{quote(organisation, safe='')}{path}"
        async with self._http() as http:
            try:
                response = await http.request(
                    method, url, json=json, headers={"Authorization": f"Bearer {token}"}
                )
            except httpx.TransportError as e:
                raise EzytrackConnectionError(f"Could not reach Ezypro: {e}") from e
        body = _json_or_empty(response)
        _raise_for_status(response, body)
        if not isinstance(body.get("data"), (dict, list)):
            # Never treat an unreadable answer as "no data": the caller could
            # move past positions it never received.
            raise EzytrackError(
                "Ezypro sent back an answer Gundi couldn't read.", status_code=response.status_code
            )
        return body


def _json_or_empty(response: httpx.Response) -> dict:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _items(body: dict) -> List[Dict[str, Any]]:
    data = body.get("data")
    # Ezypro always sends "items" (an empty list when there is nothing), so a
    # missing or null list is an unreadable answer, not an empty one.
    items = data if isinstance(data, list) else data.get("items")
    if not isinstance(items, list):
        raise EzytrackError("Ezypro sent back an answer Gundi couldn't read.")
    return items


def _raise_for_status(response: httpx.Response, body: dict) -> None:
    status = response.status_code
    if status < 400 and body.get("status", True) is not False:
        return
    message = body.get("message") or f"Ezypro answered with status {status}."
    if status == 401:
        raise EzytrackAuthError(message, status_code=status)
    if status == 403:
        raise EzytrackPermissionError(message, status_code=status)
    if status == 404:
        raise EzytrackNotFoundError(message, status_code=status)
    raise EzytrackError(message, status_code=status)
