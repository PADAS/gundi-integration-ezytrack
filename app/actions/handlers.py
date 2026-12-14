import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import List, Optional, Tuple
from urllib.parse import urlparse

import pydantic
from gundi_core.events import LogLevel
from gundi_core.schemas.v2 import Integration

from app.actions.client import (
    DEFAULT_BASE_URL,
    EzytrackAuthError,
    EzytrackClient,
    EzytrackConnectionError,
    EzytrackError,
    EzytrackNotFoundError,
    EzytrackPermissionError,
    EzytrackTwoFactorRequired,
    history_windows,
)
from app.actions.configurations import DEFAULT_SUBJECT_TYPE, EzytrackAuthConfig, PullObservationsConfig
from app.actions.core import action_description, action_title
from app.services.action_scheduler import crontab_schedule
from app.services.activity_logger import activity_logger, log_action_activity
from app.services.errors import (
    IntegrationAuthError,
    IntegrationBadResponseError,
    IntegrationConfigurationError,
    IntegrationConnectionError,
    IntegrationError,
    IntegrationRateLimitError,
)
from app.services.gundi import send_observations_to_gundi
from app.services.retry_policies import is_retryable_failure
from app.services.state import IntegrationStateManager
from app.services.utils import find_config_for_action

logger = logging.getLogger(__name__)

AUTH_ACTION_ID = "auth"
PULL_ACTION_ID = "pull_observations"
SESSION_STATE_ID = "session"
RUN_LOCK_ID = "run-lock"
# Longer than the runner's own limit (MAX_ACTION_EXECUTION_TIME, 9 minutes), so
# a lock left by a run that was killed outright clears before long.
RUN_LOCK_SECONDS = 10 * 60
# Cloud Run stops a request after 300 s by default. Stop sending new batches
# well before that and pick up the rest on the next run.
TIME_BUDGET_SECONDS = 240
PARALLEL_VEHICLES = 5
# History is fetched and sent one day at a time, oldest first, so every run
# makes progress even on a long backlog.
HISTORY_CHUNK = timedelta(days=1)
# A day with no positions is only skipped for good once it is this old, in
# case a device uploads stored positions late.
LATE_DATA_GRACE = timedelta(days=7)
BATCH_SIZE = 200
MAX_NAMES_IN_LOG = 10

state_manager = IntegrationStateManager()


def _count(number: int, word: str) -> str:
    return f"{number} {word}" if number == 1 else f"{number} {word}s"


def _names(names: List[str]) -> str:
    shown = ", ".join(names[:MAX_NAMES_IN_LOG])
    extra = len(names) - MAX_NAMES_IN_LOG
    return f"{shown} and {extra} more" if extra > 0 else shown


def friendly_error(error: Exception, missing: str = "organisation") -> str:
    """Plain-English explanation of an Ezypro error, for the portal activity log.

    `missing` names what a "not found" answer refers to: the organisation for
    account-wide requests, or the vehicle for one vehicle's history.
    """
    if isinstance(error, EzytrackTwoFactorRequired):
        return (
            "Ezypro asked for a sign-in code, because two-factor sign-in is on for this user. "
            "Turn it off for the Ezypro user Gundi uses."
        )
    if isinstance(error, EzytrackAuthError):
        return "Ezypro didn't accept the email and password. Check them in the sign-in settings."
    if isinstance(error, EzytrackPermissionError):
        return (
            "This Ezypro user isn't allowed to share data. "
            "Tick Integration View for the user in Ezypro."
        )
    if isinstance(error, EzytrackNotFoundError):
        if missing == "vehicle":
            return "Ezypro couldn't find this vehicle for the user Gundi signs in with."
        return (
            "Ezypro couldn't find the organisation. "
            "Check the organisation name in the sign-in settings."
        )
    if isinstance(error, EzytrackError):
        return f"Ezypro sent back an error: {error.message}"
    return str(error)


def as_integration_error(error: EzytrackError, prefix: str = "", missing: str = "organisation") -> IntegrationError:
    """The runner's shared error type for an Ezypro failure, with a plain-English message.

    The shared types tell the runner which failures are worth retrying
    (connection problems, 429, 5xx) and which status to show the portal.
    """
    text = f"{prefix} {friendly_error(error, missing=missing)}".strip()
    if isinstance(error, EzytrackTwoFactorRequired):
        return IntegrationConfigurationError(text)
    if isinstance(error, EzytrackPermissionError):
        return IntegrationAuthError(text, status_code=403)
    if isinstance(error, EzytrackAuthError):
        return IntegrationAuthError(text, status_code=401)
    if isinstance(error, EzytrackNotFoundError) and missing == "organisation":
        return IntegrationConfigurationError(text)
    if isinstance(error, EzytrackConnectionError):
        return IntegrationConnectionError(text)
    if error.status_code == 429:
        return IntegrationRateLimitError(text, status_code=429)
    return IntegrationBadResponseError(text, status_code=error.status_code)


EZYPRO_DOMAIN = "ezytrack.co.zw"


def _is_ezypro_address(url: str) -> bool:
    """Only EzyTrack's own https servers get the Ezypro email and password."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    return parsed.scheme == "https" and (host == EZYPRO_DOMAIN or host.endswith("." + EZYPRO_DOMAIN))


def _client(integration: Integration) -> EzytrackClient:
    base_url = str(integration.base_url or "")
    if not _is_ezypro_address(base_url):
        # No address, or one that isn't EzyTrack's: use the public Ezypro address.
        base_url = DEFAULT_BASE_URL
    return EzytrackClient(base_url=base_url)


def _get_auth_config(integration: Integration) -> EzytrackAuthConfig:
    config = find_config_for_action(integration.configurations, AUTH_ACTION_ID)
    if not config or not config.data:
        raise IntegrationConfigurationError(
            "Couldn't get positions because the Ezypro sign-in settings are missing. "
            "Add the email and password in the sign-in settings."
        )
    try:
        return EzytrackAuthConfig.parse_obj(config.data)
    except pydantic.ValidationError as e:
        fields = ", ".join(str(err["loc"][0]).replace("_", " ") for err in e.errors())
        raise IntegrationConfigurationError(
            f"Couldn't get positions because the Ezypro sign-in settings are incomplete ({fields}). "
            "Fill them in the sign-in settings."
        ) from e


async def _sign_in(integration_id: str, client: EzytrackClient, auth: EzytrackAuthConfig) -> Tuple[str, str]:
    """Sign in to Ezypro, keep the new token, and return (token, organisation)."""
    result = await client.sign_in(auth.email, auth.password.get_secret_value())
    organisation = auth.organisation_name.strip() or result.organisation_name
    if not organisation:
        raise IntegrationConfigurationError(
            "Couldn't work out which Ezypro organisation to read. "
            "Add the organisation name in the sign-in settings."
        )
    await state_manager.set_state(
        integration_id=integration_id,
        action_id=AUTH_ACTION_ID,
        source_id=SESSION_STATE_ID,
        state={
            "token": result.token,
            "email": auth.email.lower(),
            "organisation": organisation,
            # What the settings asked for ("" = the user's default), so a
            # change to that setting, including clearing it, signs in again.
            "organisation_setting": auth.organisation_name.strip(),
        },
    )
    return result.token, organisation


async def _get_session(integration_id: str, client: EzytrackClient, auth: EzytrackAuthConfig) -> Tuple[str, str]:
    """Reuse the saved token when it belongs to the same user, otherwise sign in.

    Ezypro tokens don't expire, and every sign-in replaces the previous token,
    so signing in on every run is avoided on purpose.
    """
    session = await state_manager.get_state(
        integration_id=integration_id, action_id=AUTH_ACTION_ID, source_id=SESSION_STATE_ID
    )
    if (
        session.get("token")
        and session.get("organisation")
        and session.get("email") == auth.email.lower()
        and session.get("organisation_setting") == auth.organisation_name.strip()
    ):
        return session["token"], session["organisation"]
    return await _sign_in(integration_id, client, auth)


@action_title("Ezypro sign-in")
@action_description(
    "Signs in to Ezypro with the email and password, and lists the vehicles that user can see."
)
async def action_auth(integration: Integration, action_config: EzytrackAuthConfig):
    client = _client(integration)
    try:
        token, organisation = await _sign_in(str(integration.id), client, action_config)
        assets = await client.get_assets(token, organisation)
    except EzytrackError as e:
        raise as_integration_error(e) from e
    names = [a.get("name") or a.get("registrationNumber") or a.get("id") for a in assets]
    return {
        "valid_credentials": True,
        "message": f"Signed in to Ezypro. Found {_count(len(assets), 'vehicle')} in {organisation}.",
        "organisation": organisation,
        "vehicles": names,
    }


def _batches_by_time(observations: List[dict], size: int):
    """Batches of about `size`, never splitting positions with the same time.

    Progress is saved as the last time sent, so a batch boundary between two
    positions with the same time could skip the second one on the next run.
    """
    batch: List[dict] = []
    for observation in observations:
        if len(batch) >= size and observation["recorded_at"] != batch[-1]["recorded_at"]:
            yield batch
            batch = []
        batch.append(observation)
    if batch:
        yield batch


def _parse_time(value) -> Optional[datetime]:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def transform_point(point: dict, asset: dict, subject_type: str = DEFAULT_SUBJECT_TYPE) -> Optional[dict]:
    """Turn one Ezypro GPS point into a Gundi observation, or None if it has no position."""
    latitude, longitude = point.get("latitude"), point.get("longitude")
    recorded_at = _parse_time(point.get("timestamp"))
    if latitude is None or longitude is None or recorded_at is None:
        return None
    additional = {
        "speed_kmph": point.get("speed"),
        "heading": point.get("angle"),
        "altitude": point.get("altitude"),
        "ignition": point.get("ignition"),
        "is_running": point.get("isRunning"),
        "odometer_km": point.get("odometer"),
        "fuel_litres": point.get("fuelLitres"),
        "battery_level": point.get("batteryLevel"),
        "registration_number": asset.get("registrationNumber"),
        "asset_type": asset.get("assetType"),
        "department": asset.get("department"),
        "ezypro_asset_id": asset.get("id"),
    }
    return {
        "source": asset.get("imei") or point.get("imei") or asset.get("id"),
        "source_name": asset.get("name") or asset.get("registrationNumber") or asset.get("imei"),
        "type": "tracking-device",
        "subject_type": subject_type,
        "recorded_at": recorded_at.isoformat(),
        "location": {"lat": latitude, "lon": longitude},
        "additional": {k: v for k, v in additional.items() if v not in (None, "")},
    }


@action_title("Get vehicle positions")
@action_description(
    "Gets the latest GPS positions of every vehicle in Ezypro and sends them to Gundi."
)
@crontab_schedule("*/5 * * * *")
@activity_logger()
async def action_pull_observations(integration: Integration, action_config: PullObservationsConfig):
    integration_id = str(integration.id)
    # A first run can take several minutes. Don't start a second one meanwhile,
    # or the same positions would be sent twice.
    got_lock = await state_manager.set_if_absent(
        integration_id=integration_id,
        action_id=PULL_ACTION_ID,
        source_id=RUN_LOCK_ID,
        ttl_seconds=RUN_LOCK_SECONDS,
    )
    if not got_lock:
        await log_action_activity(
            integration_id=integration_id,
            action_id=PULL_ACTION_ID,
            level=LogLevel.INFO,
            title="Skipped this check because the previous one is still running.",
        )
        return {"skipped": True}
    try:
        return await _pull_observations(integration, action_config)
    finally:
        await state_manager.delete_state(
            integration_id=integration_id, action_id=PULL_ACTION_ID, source_id=RUN_LOCK_ID
        )


@dataclass
class _RunTotals:
    observations_sent: int = 0
    vehicles_with_data: int = 0
    failed_vehicles: List[str] = field(default_factory=list)
    unfinished_vehicles: List[str] = field(default_factory=list)
    # One per vehicle whose history request failed (each vehicle stops at its first).
    history_errors: List[EzytrackError] = field(default_factory=list)


async def _pull_observations(integration: Integration, action_config: PullObservationsConfig) -> dict:
    integration_id = str(integration.id)
    deadline = time.monotonic() + TIME_BUDGET_SECONDS
    client = _client(integration)
    auth = _get_auth_config(integration)

    try:
        token, organisation = await _get_session(integration_id, client, auth)
        try:
            assets = await client.get_assets(token, organisation)
        except EzytrackAuthError:
            # The saved token was replaced by another sign-in. Sign in once more.
            token, organisation = await _sign_in(integration_id, client, auth)
            assets = await client.get_assets(token, organisation)
    except EzytrackError as e:
        raise as_integration_error(e, prefix="Couldn't get vehicles from Ezypro.") from e

    now = datetime.now(tz=timezone.utc)
    first_run_start = now - timedelta(days=action_config.lookback_days)
    totals = _RunTotals()
    # Sending to Gundi is the slow part, so vehicles are worked on side by side.
    parallel = asyncio.Semaphore(PARALLEL_VEHICLES)

    async def pull_one(asset: dict):
        async with parallel:
            try:
                await _pull_vehicle(
                    integration_id, client, token, organisation, asset, first_run_start, now, deadline, totals,
                    action_config.subject_type,
                )
            except Exception as e:
                # Keep the other vehicles going, and never leave them running
                # after this run has ended.
                vehicle_name = asset.get("name") or asset.get("registrationNumber") or str(asset.get("id"))
                logger.exception(f"Unexpected error pulling asset {asset.get('id')}")
                totals.failed_vehicles.append(vehicle_name)
                await log_action_activity(
                    integration_id=integration_id,
                    action_id=PULL_ACTION_ID,
                    level=LogLevel.ERROR,
                    title=f"Couldn't send positions for {vehicle_name} to Gundi because something went wrong: {e}",
                )

    tasks = [asyncio.ensure_future(pull_one(asset)) for asset in assets if not asset.get("disabled")]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        # Stop every vehicle before leaving, so nothing keeps sending or
        # saving progress after the run lock is released.
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise

    vehicles = _count(len(assets), "vehicle")
    if totals.observations_sent:
        title = (
            f"Sent {_count(totals.observations_sent, 'new position')} from {totals.vehicles_with_data} "
            f"of {vehicles} in {organisation}."
        )
    elif totals.failed_vehicles:
        title = f"No positions were sent from {organisation}."
    elif totals.unfinished_vehicles:
        title = f"No positions were sent from {organisation} before the time limit."
    else:
        title = f"No new positions from the {vehicles} in {organisation} since the last check."
    if totals.unfinished_vehicles:
        unfinished = len(totals.unfinished_vehicles)
        title += (
            f" Stopped early to stay within the time limit. "
            f"{_count(unfinished, 'vehicle')} {'wasn' if unfinished == 1 else 'weren'}'t fully checked: "
            f"{_names(totals.unfinished_vehicles)}."
        )
    if totals.failed_vehicles:
        title += f" {len(totals.failed_vehicles)} of {vehicles} had a problem: {_names(totals.failed_vehicles)}."
    await log_action_activity(
        integration_id=integration_id,
        action_id=PULL_ACTION_ID,
        level=LogLevel.WARNING if totals.failed_vehicles else LogLevel.INFO,
        title=title,
    )
    _raise_if_every_vehicle_failed_for_now(len(tasks), totals)
    return {
        "organisation": organisation,
        "vehicles": len(assets),
        "vehicles_with_new_positions": totals.vehicles_with_data,
        "observations_sent": totals.observations_sent,
        "vehicles_with_errors": totals.failed_vehicles,
        "vehicles_unfinished": totals.unfinished_vehicles,
    }


def _raise_if_every_vehicle_failed_for_now(attempted: int, totals: _RunTotals) -> None:
    """Fail the run so the runner retries it when Ezypro was briefly unavailable
    (busy, down or unreachable) for every vehicle. Progress already saved stays."""
    if not attempted or totals.observations_sent or len(totals.history_errors) != attempted:
        return
    errors = [
        as_integration_error(e, prefix="Couldn't get positions for any vehicle from Ezypro.", missing="vehicle")
        for e in totals.history_errors
    ]
    if all(is_retryable_failure(error) for error in errors):
        raise errors[0] from totals.history_errors[0]


async def _pull_vehicle(
    integration_id: str,
    client: EzytrackClient,
    token: str,
    organisation: str,
    asset: dict,
    first_run_start: datetime,
    now: datetime,
    deadline: float,
    totals: _RunTotals,
    subject_type: str = DEFAULT_SUBJECT_TYPE,
):
    asset_id = str(asset.get("id"))
    vehicle_name = asset.get("name") or asset.get("registrationNumber") or asset_id
    imei = asset.get("imei")
    if not imei:
        totals.failed_vehicles.append(vehicle_name)
        await log_action_activity(
            integration_id=integration_id,
            action_id=PULL_ACTION_ID,
            level=LogLevel.WARNING,
            title=f"Couldn't get positions for {vehicle_name} because it has no tracking device in Ezypro.",
        )
        return
    if time.monotonic() >= deadline:
        totals.unfinished_vehicles.append(vehicle_name)
        return

    vehicle_state = await state_manager.get_state(
        integration_id=integration_id, action_id=PULL_ACTION_ID, source_id=asset_id
    )
    # Resume from the vehicle's last position. The lookback only applies to
    # vehicles that have never been pulled.
    last_seen = _parse_time(vehicle_state.get("latest_timestamp"))
    start = last_seen or first_run_start
    sent = 0

    async def save_progress(timestamp: str):
        await state_manager.set_state(
            integration_id=integration_id,
            action_id=PULL_ACTION_ID,
            source_id=asset_id,
            state={"latest_timestamp": timestamp},
        )

    try:
        for window_start, window_end in history_windows(start, now, window=HISTORY_CHUNK):
            if time.monotonic() >= deadline:
                totals.unfinished_vehicles.append(vehicle_name)
                break
            try:
                points = await client.get_history(token, organisation, imei, window_start, window_end)
            except EzytrackError as e:
                logger.warning(f"History request failed for asset {asset_id}: {e}")
                totals.failed_vehicles.append(vehicle_name)
                totals.history_errors.append(e)
                await log_action_activity(
                    integration_id=integration_id,
                    action_id=PULL_ACTION_ID,
                    level=LogLevel.WARNING,
                    title=f"Couldn't get positions for {vehicle_name}. {friendly_error(e, missing='vehicle')}",
                )
                break

            observations = []
            for point in points:
                observation = transform_point(point, asset, subject_type=subject_type)
                if not observation:
                    continue
                if last_seen and _parse_time(observation["recorded_at"]) <= last_seen:
                    continue  # Already sent
                observations.append(observation)

            if not observations:
                if window_end <= now - LATE_DATA_GRACE:
                    # Nothing that day, and too long ago for late uploads: don't ask again.
                    await save_progress(window_end.isoformat())
                    last_seen = window_end
                continue

            # Oldest first, saving progress after each batch, so a run that stops
            # early picks up where it left off instead of sending positions again.
            observations.sort(key=lambda o: o["recorded_at"])
            stopped = False
            for batch in _batches_by_time(observations, BATCH_SIZE):
                if time.monotonic() >= deadline:
                    stopped = True
                    break
                await send_observations_to_gundi(observations=batch, integration_id=integration_id)
                await save_progress(batch[-1]["recorded_at"])
                last_seen = _parse_time(batch[-1]["recorded_at"])
                sent += len(batch)
            if stopped:
                totals.unfinished_vehicles.append(vehicle_name)
                break
    finally:
        # Count batches already delivered, even if a later step failed.
        if sent:
            totals.observations_sent += sent
            totals.vehicles_with_data += 1
