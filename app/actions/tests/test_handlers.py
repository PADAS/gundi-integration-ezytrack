import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.actions import handlers
from app.actions.client import (
    EzytrackAuthError,
    EzytrackConnectionError,
    EzytrackError,
    EzytrackNotFoundError,
    EzytrackPermissionError,
    EzytrackTwoFactorRequired,
    SignInResult,
)
from app.actions.configurations import EzytrackAuthConfig, PullObservationsConfig
from app.services.errors import (
    IntegrationAuthError,
    IntegrationBadResponseError,
    IntegrationConfigurationError,
    IntegrationConnectionError,
    IntegrationRateLimitError,
)
from app.services.retry_policies import is_retryable_failure

ASSET = {
    "id": "a1", "imei": "352094080000001", "name": "Land Cruiser 1",
    "registrationNumber": "ABC123", "assetType": "Truck", "disabled": False,
}
AUTH = {"email": "Fleet@Example.org", "password": "secret", "organisation_name": ""}


def point(minutes_ago, lat=-15.9, lon=30.1):
    ts = datetime.now(tz=timezone.utc) - timedelta(minutes=minutes_ago)
    return {"timestamp": ts.isoformat().replace("+00:00", "Z"), "latitude": lat, "longitude": lon, "speed": 40, "angle": 90}


def days_ago(days, hours=0):
    return point(minutes_ago=(days * 24 + hours) * 60)


def _time_of(raw):
    return datetime.fromisoformat(raw["timestamp"].replace("Z", "+00:00"))


def make_integration(auth_data=None):
    configurations = []
    if auth_data is not None:
        configurations.append(SimpleNamespace(action=SimpleNamespace(value="auth"), data=auth_data))
    return SimpleNamespace(id="779ff3ab-5589-4f4c-9e0a-ae8d6c9edff0", base_url=None, configurations=configurations)


@pytest.fixture
def state(mocker):
    """In-memory state manager, keyed like the real one."""
    store = {}

    async def get_state(integration_id, action_id, source_id="no-source"):
        return dict(store.get((action_id, source_id), {}))

    async def set_state(integration_id, action_id, state, source_id="no-source"):
        store[(action_id, source_id)] = state

    async def set_if_absent(integration_id, action_id, ttl_seconds, source_id="no-source"):
        if (action_id, source_id) in store:
            return False
        store[(action_id, source_id)] = "1"
        return True

    async def delete_state(integration_id, action_id, source_id="no-source"):
        store.pop((action_id, source_id), None)

    manager = SimpleNamespace(
        get_state=get_state, set_state=set_state, set_if_absent=set_if_absent,
        delete_state=delete_state, store=store,
    )
    mocker.patch.object(handlers, "state_manager", manager)
    return manager


@pytest.fixture
def client(mocker):
    """Fake Ezypro: `history` holds each device's points (key "default" for any
    device), `errors` makes a device's history request fail. Like Ezypro, a
    history request only returns the points inside its window."""
    history = {"default": [point(10), point(5)]}
    errors = {}

    async def get_history(token, organisation, imei, start, end):
        if imei in errors:
            raise errors[imei]
        return [p for p in history.get(imei, history["default"]) if start <= _time_of(p) <= end]

    fake = SimpleNamespace(
        sign_in=AsyncMock(return_value=SignInResult(token="tok", organisation_name="Chewore")),
        get_assets=AsyncMock(return_value=[ASSET]),
        get_history=AsyncMock(side_effect=get_history),
        history=history,
        errors=errors,
    )
    mocker.patch.object(handlers, "_client", return_value=fake)
    return fake


@pytest.fixture
def sent(mocker):
    return mocker.patch.object(handlers, "send_observations_to_gundi", AsyncMock())


@pytest.fixture
def activity(mocker):
    mocker.patch("app.services.activity_logger.publish_event", AsyncMock())
    return mocker.patch.object(handlers, "log_action_activity", AsyncMock())


async def run_pull(lookback_days=7, auth=AUTH):
    return await handlers.action_pull_observations(
        integration=make_integration(auth), action_config=PullObservationsConfig(lookback_days=lookback_days)
    )


def titles(activity):
    return [c.kwargs["title"] for c in activity.await_args_list]


# --- Transform and config -------------------------------------------------

def test_transform_point_builds_a_vehicle_observation():
    observation = handlers.transform_point(
        {"timestamp": "2026-12-01T10:00:00.000Z", "latitude": -15.9, "longitude": 30.1, "speed": 40, "angle": 90, "fuelLitres": None},
        ASSET,
    )

    assert observation == {
        "source": "352094080000001",
        "source_name": "Land Cruiser 1",
        "type": "tracking-device",
        "subject_type": "vehicle",
        "recorded_at": "2026-12-01T10:00:00+00:00",
        "location": {"lat": -15.9, "lon": 30.1},
        "additional": {
            "speed_kmph": 40, "heading": 90, "registration_number": "ABC123",
            "asset_type": "Truck", "ezypro_asset_id": "a1",
        },
    }


@pytest.mark.parametrize("missing", ["latitude", "longitude", "timestamp"])
def test_transform_point_skips_points_without_a_position(missing):
    raw = {"timestamp": "2026-12-01T10:00:00Z", "latitude": -15.9, "longitude": 30.1}
    raw[missing] = None

    assert handlers.transform_point(raw, ASSET) is None


def test_lookback_days_is_a_slider_from_1_to_30():
    schema = PullObservationsConfig.schema()["properties"]["lookback_days"]

    assert (schema["minimum"], schema["maximum"], schema["default"]) == (1, 30, 7)
    assert PullObservationsConfig.ui_schema()["lookback_days"]["ui:widget"] == "range"


def test_every_config_field_has_a_description():
    for model in (EzytrackAuthConfig, PullObservationsConfig):
        for name, prop in model.schema()["properties"].items():
            assert prop.get("description"), f"{model.__name__}.{name} has no description"


def test_actions_have_a_title_and_description():
    for func in (handlers.action_auth, handlers.action_pull_observations):
        assert getattr(func, "action_title", None)
        assert getattr(func, "action_description", None)


@pytest.mark.parametrize("configured, expected", [(None, "vehicle"), ("", "vehicle"), ("  truck ", "truck")])
def test_pull_config_subject_type_defaults_to_vehicle(configured, expected):
    data = {} if configured is None else {"subject_type": configured}

    assert PullObservationsConfig.parse_obj(data).subject_type == expected


@pytest.mark.asyncio
async def test_pull_observations_sends_the_configured_subject_type(state, client, sent, activity):
    await handlers.action_pull_observations(
        integration=make_integration(AUTH), action_config=PullObservationsConfig(subject_type="truck")
    )

    observations = [o for c in sent.await_args_list for o in c.kwargs["observations"]]
    assert observations
    assert {o["subject_type"] for o in observations} == {"truck"}


def test_type_description_defaults_to_the_portal_text():
    from app import settings

    assert settings.INTEGRATION_TYPE_DESCRIPTION == "Patrol and support vehicle locations from EzyTrack."


def test_long_lists_of_vehicle_names_are_shortened():
    assert handlers._names([f"v{i}" for i in range(12)]) == "v0, v1, v2, v3, v4, v5, v6, v7, v8, v9 and 2 more"


# --- Error mapping --------------------------------------------------------

@pytest.mark.parametrize("error, expected_type, status, retryable", [
    (EzytrackAuthError("bad", 400), IntegrationAuthError, 401, False),
    (EzytrackPermissionError("denied", 403), IntegrationAuthError, 403, False),
    (EzytrackTwoFactorRequired("2fa", 200), IntegrationConfigurationError, None, False),
    (EzytrackNotFoundError("Organisation not found", 404), IntegrationConfigurationError, None, False),
    (EzytrackConnectionError("timeout"), IntegrationConnectionError, None, True),
    (EzytrackError("slow down", 429), IntegrationRateLimitError, 429, True),
    (EzytrackError("Something went wrong.", 500), IntegrationBadResponseError, 500, True),
    (EzytrackError("bad request", 400), IntegrationBadResponseError, 400, False),
])
def test_ezypro_failures_become_the_runners_shared_errors(error, expected_type, status, retryable):
    mapped = handlers.as_integration_error(error, prefix="Couldn't get vehicles from Ezypro.")

    assert type(mapped) is expected_type
    assert mapped.status_code == status
    assert is_retryable_failure(mapped) is retryable
    assert mapped.message.startswith("Couldn't get vehicles from Ezypro. ")


# --- Sign-in check ----------------------------------------------------------

@pytest.mark.asyncio
async def test_auth_check_reports_the_vehicles_found(state, client):
    result = await handlers.action_auth(
        integration=make_integration(), action_config=EzytrackAuthConfig.parse_obj(AUTH)
    )

    assert result["valid_credentials"] is True
    assert result["vehicles"] == ["Land Cruiser 1"]
    assert state.store[("auth", "session")]["token"] == "tok"


@pytest.mark.asyncio
async def test_auth_check_with_a_wrong_password_raises_an_auth_error(state, client):
    client.sign_in.side_effect = EzytrackAuthError("Invalid credentials", 400)

    with pytest.raises(IntegrationAuthError) as error:
        await handlers.action_auth(integration=make_integration(), action_config=EzytrackAuthConfig.parse_obj(AUTH))

    assert error.value.status_code == 401
    assert "didn't accept the email and password" in error.value.message


@pytest.mark.asyncio
async def test_auth_check_explains_two_factor_sign_in(state, client):
    client.sign_in.side_effect = EzytrackTwoFactorRequired("2fa")

    with pytest.raises(IntegrationConfigurationError) as error:
        await handlers.action_auth(integration=make_integration(), action_config=EzytrackAuthConfig.parse_obj(AUTH))

    assert "two-factor sign-in is on" in error.value.message


@pytest.mark.asyncio
async def test_auth_check_with_ezypro_down_raises_a_retryable_error(state, client):
    client.get_assets.side_effect = EzytrackError("Something went wrong.", 500)

    with pytest.raises(IntegrationBadResponseError) as error:
        await handlers.action_auth(integration=make_integration(), action_config=EzytrackAuthConfig.parse_obj(AUTH))

    assert error.value.status_code == 500


# --- Pull: sign-in and session ------------------------------------------------

@pytest.mark.asyncio
async def test_first_run_signs_in_fetches_the_lookback_window_and_sends_positions(state, client, sent, activity):
    result = await run_pull(lookback_days=3)

    client.sign_in.assert_awaited_once_with("Fleet@Example.org", "secret")
    calls = [c.args for c in client.get_history.await_args_list]
    assert all(c[1:3] == ("Chewore", "352094080000001") for c in calls)
    first_start, last_end = calls[0][3], calls[-1][4]
    assert abs((last_end - first_start) - timedelta(days=3)) < timedelta(seconds=5)
    assert sent.await_count == 1
    assert len(sent.await_args.kwargs["observations"]) == 2
    assert result["observations_sent"] == 2
    assert titles(activity)[-1] == "Sent 2 new positions from 1 of 1 vehicle in Chewore."


@pytest.mark.asyncio
async def test_later_runs_reuse_the_saved_token_and_skip_positions_already_sent(state, client, sent, activity):
    already_sent = [point(10), point(5)]
    client.history["default"] = already_sent
    await run_pull()
    client.sign_in.reset_mock()
    sent.reset_mock()
    client.history["default"] = [already_sent[1], point(1)]

    result = await run_pull()

    client.sign_in.assert_not_awaited()
    assert result["observations_sent"] == 1
    assert len(sent.await_args.kwargs["observations"]) == 1


@pytest.mark.asyncio
async def test_a_replaced_token_triggers_one_new_sign_in(state, client, sent, activity):
    state.store[("auth", "session")] = {
        "token": "old", "email": "fleet@example.org", "organisation": "Chewore", "organisation_setting": "",
    }
    client.get_assets.side_effect = [EzytrackAuthError("expired", 401), [ASSET]]

    result = await run_pull()

    client.sign_in.assert_awaited_once()
    assert client.get_assets.await_args.args[0] == "tok"
    assert result["observations_sent"] == 2


@pytest.mark.asyncio
async def test_changing_the_email_signs_in_again(state, client, sent, activity):
    state.store[("auth", "session")] = {"token": "old", "email": "someone@else.org", "organisation": "Chewore"}

    await run_pull()

    client.sign_in.assert_awaited_once()


@pytest.mark.asyncio
async def test_organisation_name_from_settings_wins_over_the_users_default(state, client, sent, activity):
    await run_pull(auth={**AUTH, "organisation_name": "Chewore South"})

    assert client.get_assets.await_args.args[1] == "Chewore South"


@pytest.mark.asyncio
async def test_clearing_the_organisation_setting_goes_back_to_the_users_default(state, client, sent, activity):
    await run_pull(auth={**AUTH, "organisation_name": "Chewore South"})
    client.sign_in.reset_mock()

    await run_pull(auth={**AUTH, "organisation_name": ""})

    client.sign_in.assert_awaited_once()
    assert client.get_assets.await_args.args[1] == "Chewore"


@pytest.mark.asyncio
async def test_bad_credentials_fail_the_run_with_a_plain_message(state, client, sent, activity):
    client.sign_in.side_effect = EzytrackAuthError("Invalid credentials", 401)

    with pytest.raises(IntegrationAuthError) as error:
        await run_pull()

    assert "didn't accept the email and password" in str(error.value)
    assert is_retryable_failure(error.value) is False
    sent.assert_not_awaited()


@pytest.mark.asyncio
async def test_ezypro_down_when_listing_vehicles_fails_the_run_as_retryable(state, client, sent, activity):
    client.get_assets.side_effect = EzytrackError("Something went wrong.", 503)

    with pytest.raises(IntegrationBadResponseError) as error:
        await run_pull()

    assert error.value.status_code == 503
    assert is_retryable_failure(error.value) is True
    assert str(error.value).startswith("Couldn't get vehicles from Ezypro.")


@pytest.mark.asyncio
async def test_missing_sign_in_settings_fail_with_a_plain_message(state, client, sent, activity):
    with pytest.raises(IntegrationConfigurationError) as error:
        await run_pull(auth=None)

    assert "sign-in settings are missing" in str(error.value)


@pytest.mark.asyncio
async def test_incomplete_sign_in_settings_name_the_missing_field(state, client, sent, activity):
    with pytest.raises(IntegrationConfigurationError) as error:
        await run_pull(auth={"email": "fleet@example.org"})

    assert "incomplete (password)" in str(error.value)


# --- Pull: vehicles ---------------------------------------------------------

@pytest.mark.asyncio
async def test_disabled_vehicles_are_skipped(state, client, sent, activity):
    client.get_assets.return_value = [{**ASSET, "disabled": True}]

    result = await run_pull()

    client.get_history.assert_not_awaited()
    assert result["observations_sent"] == 0
    assert "No new positions" in titles(activity)[-1]


@pytest.mark.asyncio
async def test_one_vehicle_failing_does_not_stop_the_others(state, client, sent, activity):
    client.get_assets.return_value = [ASSET, {**ASSET, "id": "a2", "imei": "imei2", "name": "Hilux 2"}]
    client.errors[ASSET["imei"]] = EzytrackError("busy", 500)
    client.history["imei2"] = [point(3)]

    result = await run_pull()

    assert result["observations_sent"] == 1
    assert result["vehicles_with_errors"] == ["Land Cruiser 1"]
    assert "Couldn't get positions for Land Cruiser 1. Ezypro sent back an error: busy" in titles(activity)
    assert titles(activity)[-1] == (
        "Sent 1 new position from 1 of 2 vehicles in Chewore. "
        "1 of 2 vehicles had a problem: Land Cruiser 1."
    )


@pytest.mark.asyncio
async def test_when_every_vehicle_fails_the_summary_does_not_say_nothing_new(state, client, sent, activity):
    client.errors[ASSET["imei"]] = EzytrackError("Something went wrong.", 500)

    with pytest.raises(IntegrationBadResponseError):
        await run_pull()

    assert titles(activity)[-1] == (
        "No positions were sent from Chewore. 1 of 1 vehicle had a problem: Land Cruiser 1."
    )


@pytest.mark.asyncio
async def test_a_vehicle_without_a_tracking_device_is_reported(state, client, sent, activity):
    client.get_assets.return_value = [{**ASSET, "imei": None}]

    result = await run_pull()

    client.get_history.assert_not_awaited()
    assert result["vehicles_with_errors"] == ["Land Cruiser 1"]
    assert "Couldn't get positions for Land Cruiser 1 because it has no tracking device in Ezypro." in titles(activity)


@pytest.mark.asyncio
async def test_a_vehicle_ezypro_cant_find_is_explained_as_a_missing_vehicle(state, client, sent, activity):
    client.errors[ASSET["imei"]] = EzytrackNotFoundError("That vehicle is not on this login", 404)

    await run_pull()

    assert (
        "Couldn't get positions for Land Cruiser 1. "
        "Ezypro couldn't find this vehicle for the user Gundi signs in with."
    ) in titles(activity)


@pytest.mark.asyncio
async def test_an_unexpected_send_error_on_one_vehicle_does_not_stop_the_others(state, client, sent, activity):
    client.get_assets.return_value = [ASSET, {**ASSET, "id": "a2", "imei": "imei2", "name": "Hilux 2"}]

    async def send(observations, integration_id):
        if observations[0]["source"] == ASSET["imei"]:
            raise RuntimeError("Gundi said no")

    sent.side_effect = send

    result = await run_pull()

    assert result["observations_sent"] == 2
    assert result["vehicles_with_errors"] == ["Land Cruiser 1"]
    assert "Couldn't send positions for Land Cruiser 1 to Gundi because something went wrong: Gundi said no" in titles(activity)


@pytest.mark.asyncio
async def test_vehicles_are_pulled_side_by_side(state, client, sent, activity):
    client.get_assets.return_value = [{**ASSET, "id": f"a{i}", "imei": f"imei{i}", "name": f"V{i}"} for i in range(3)]
    running = 0
    most_at_once = 0

    async def slow_history(token, organisation, imei, start, end):
        nonlocal running, most_at_once
        running += 1
        most_at_once = max(most_at_once, running)
        await asyncio.sleep(0.01)
        running -= 1
        return [p for p in [point(1)] if start <= _time_of(p) <= end]

    client.get_history.side_effect = slow_history

    result = await run_pull()

    assert most_at_once == 3
    assert result["observations_sent"] == 3
    assert result["vehicles_with_new_positions"] == 3


@pytest.mark.asyncio
async def test_if_a_vehicle_task_escapes_the_others_are_cancelled_before_the_run_ends(state, client, sent, activity):
    client.get_assets.return_value = [ASSET, {**ASSET, "id": "a2", "imei": "imei2", "name": "Hilux 2"}]
    client.errors[ASSET["imei"]] = EzytrackError("busy", 500)
    slow_vehicle_finished = False

    async def history(token, organisation, imei, start, end):
        nonlocal slow_vehicle_finished
        if imei == ASSET["imei"]:
            raise EzytrackError("busy", 500)
        await asyncio.sleep(0.05)
        slow_vehicle_finished = True
        return []

    client.get_history.side_effect = history
    activity.side_effect = RuntimeError("activity log is down")  # the error handler itself fails

    with pytest.raises(RuntimeError):
        await run_pull()

    await asyncio.sleep(0.1)
    assert slow_vehicle_finished is False
    assert ("pull_observations", "run-lock") not in state.store


# --- Pull: progress and backlog -----------------------------------------------

@pytest.mark.asyncio
async def test_positions_are_sent_oldest_first_and_progress_is_saved_after_each_batch(state, client, sent, activity, mocker):
    mocker.patch.object(handlers, "BATCH_SIZE", 2)
    client.history["default"] = [point(1), point(2), point(3)]  # Ezypro returns newest first
    saved_after_each_send = []

    async def send(observations, integration_id):
        saved_after_each_send.append(state.store.get(("pull_observations", "a1")))

    sent.side_effect = send

    await run_pull()

    batches = [c.kwargs["observations"] for c in sent.await_args_list]
    times = [o["recorded_at"] for batch in batches for o in batch]
    assert times == sorted(times)
    assert [len(b) for b in batches] == [2, 1]
    assert saved_after_each_send[1] == {"latest_timestamp": batches[0][-1]["recorded_at"]}
    assert state.store[("pull_observations", "a1")] == {"latest_timestamp": times[-1]}


@pytest.mark.asyncio
async def test_a_saved_position_older_than_the_lookback_is_still_the_starting_point(state, client, sent, activity):
    checkpoint = datetime.now(tz=timezone.utc) - timedelta(days=10)
    state.store[("pull_observations", "a1")] = {"latest_timestamp": checkpoint.isoformat()}
    client.history["default"] = [days_ago(9), days_ago(8), point(5)]

    result = await run_pull(lookback_days=7)

    assert client.get_history.await_args_list[0].args[3] == checkpoint
    assert result["observations_sent"] == 3


@pytest.mark.asyncio
async def test_history_is_fetched_a_day_at_a_time_oldest_first(state, client, sent, activity):
    client.history["default"] = [days_ago(2, hours=1), days_ago(1, hours=1), point(5)]

    await run_pull(lookback_days=3)

    windows = [(c.args[3], c.args[4]) for c in client.get_history.await_args_list]
    assert all(end - start <= timedelta(days=1) for start, end in windows)
    assert [start for start, _ in windows] == sorted(start for start, _ in windows)
    sent_times = [c.kwargs["observations"][0]["recorded_at"] for c in sent.await_args_list]
    assert sent_times == sorted(sent_times) and len(sent_times) == 3


@pytest.mark.asyncio
async def test_a_long_backlog_still_makes_progress_when_the_time_limit_hits(state, client, sent, activity, mocker):
    client.history["default"] = [days_ago(d) for d in (5, 4, 3, 2, 1)]
    out_of_time = False
    mocker.patch.object(handlers, "TIME_BUDGET_SECONDS", 10)
    mocker.patch.object(handlers.time, "monotonic", lambda: 999 if out_of_time else 0)

    async def send(observations, integration_id):
        nonlocal out_of_time
        out_of_time = True  # the limit passes right after the first day is sent

    sent.side_effect = send

    result = await run_pull(lookback_days=6)

    assert result["observations_sent"] == 1
    assert result["vehicles_unfinished"] == ["Land Cruiser 1"]
    assert state.store[("pull_observations", "a1")]["latest_timestamp"] == sent.await_args.kwargs["observations"][0]["recorded_at"]
    assert titles(activity)[-1] == (
        "Sent 1 new position from 1 of 1 vehicle in Chewore. Stopped early to stay within the time limit. "
        "1 vehicle wasn't fully checked: Land Cruiser 1."
    )


@pytest.mark.asyncio
async def test_old_empty_days_move_the_starting_point_but_recent_ones_do_not(state, client, sent, activity):
    checkpoint = datetime.now(tz=timezone.utc) - timedelta(days=20)
    state.store[("pull_observations", "a1")] = {"latest_timestamp": checkpoint.isoformat()}
    client.history["default"] = []

    await run_pull()

    saved = datetime.fromisoformat(state.store[("pull_observations", "a1")]["latest_timestamp"])
    now = datetime.now(tz=timezone.utc)
    assert now - timedelta(days=8) < saved <= now - handlers.LATE_DATA_GRACE


@pytest.mark.asyncio
async def test_a_second_run_is_skipped_while_the_first_is_still_running(state, client, sent, activity):
    state.store[("pull_observations", "run-lock")] = "1"

    result = await run_pull()

    assert result == {"skipped": True}
    client.get_assets.assert_not_awaited()
    assert titles(activity)[-1] == "Skipped this check because the previous one is still running."


@pytest.mark.asyncio
async def test_the_run_lock_is_released_even_when_the_run_fails(state, client, sent, activity):
    client.sign_in.side_effect = EzytrackAuthError("nope", 401)

    with pytest.raises(IntegrationAuthError):
        await run_pull()

    assert ("pull_observations", "run-lock") not in state.store


@pytest.mark.asyncio
async def test_positions_already_sent_are_counted_when_a_later_batch_fails(state, client, sent, activity, mocker):
    mocker.patch.object(handlers, "BATCH_SIZE", 1)
    client.history["default"] = [point(2), point(1)]
    sent.side_effect = [None, RuntimeError("Gundi said no")]

    result = await run_pull()

    assert result["observations_sent"] == 1
    assert result["vehicles_with_new_positions"] == 1
    assert result["vehicles_with_errors"] == ["Land Cruiser 1"]


def test_batches_never_split_positions_with_the_same_time():
    times = ["t1", "t2", "t2", "t2", "t3"]
    observations = [{"recorded_at": t} for t in times]

    batches = list(handlers._batches_by_time(observations, 2))

    assert [[o["recorded_at"] for o in b] for b in batches] == [["t1", "t2", "t2", "t2"], ["t3"]]


@pytest.mark.parametrize("base_url, expected", [
    (None, "https://ezytrack-api.ezytrack.co.zw/api/v1"),
    ("https://ezytrack-api.ezytrack.co.zw/api/v1", "https://ezytrack-api.ezytrack.co.zw/api/v1"),
    ("https://staging.ezytrack.co.zw/api/v1/", "https://staging.ezytrack.co.zw/api/v1"),
    ("https://evil.example.com/ezytrack", "https://ezytrack-api.ezytrack.co.zw/api/v1"),
    ("https://ezytrack.co.zw.evil.com/api/v1", "https://ezytrack-api.ezytrack.co.zw/api/v1"),
    ("http://ezytrack-api.ezytrack.co.zw/api/v1", "https://ezytrack-api.ezytrack.co.zw/api/v1"),
])
def test_credentials_only_go_to_ezytracks_own_servers(base_url, expected):
    integration = SimpleNamespace(base_url=base_url)

    assert handlers._client(integration).base_url == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("error, expected_type", [
    (EzytrackError("Service unavailable", 503), IntegrationBadResponseError),
    (EzytrackError("Too many requests", 429), IntegrationRateLimitError),
    (EzytrackConnectionError("timeout"), IntegrationConnectionError),
])
async def test_when_ezypro_is_briefly_down_for_every_vehicle_the_run_fails_so_it_is_retried(
    state, client, sent, activity, error, expected_type
):
    client.get_assets.return_value = [ASSET, {**ASSET, "id": "a2", "imei": "imei2", "name": "Hilux 2"}]
    client.errors[ASSET["imei"]] = error
    client.errors["imei2"] = error

    with pytest.raises(expected_type) as raised:
        await run_pull()

    assert is_retryable_failure(raised.value) is True
    assert str(raised.value).startswith("Couldn't get positions for any vehicle from Ezypro.")
    assert titles(activity)[-1].startswith("No positions were sent from Chewore. 2 of 2 vehicles had a problem")
    assert ("pull_observations", "run-lock") not in state.store


@pytest.mark.asyncio
async def test_a_run_where_only_some_vehicles_fail_for_now_still_succeeds(state, client, sent, activity):
    client.get_assets.return_value = [ASSET, {**ASSET, "id": "a2", "imei": "imei2", "name": "Hilux 2"}]
    client.errors[ASSET["imei"]] = EzytrackError("Service unavailable", 503)

    result = await run_pull()

    assert result["observations_sent"] == 2
    assert result["vehicles_with_errors"] == ["Land Cruiser 1"]


@pytest.mark.asyncio
async def test_a_permanent_failure_on_every_vehicle_is_logged_not_retried(state, client, sent, activity):
    client.errors[ASSET["imei"]] = EzytrackNotFoundError("That vehicle is not on this login", 404)

    result = await run_pull()

    assert result["vehicles_with_errors"] == ["Land Cruiser 1"]
