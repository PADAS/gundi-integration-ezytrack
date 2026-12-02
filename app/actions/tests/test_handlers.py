import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.actions import handlers
from app.actions.client import EzytrackAuthError, EzytrackError, EzytrackTwoFactorRequired, SignInResult
from app.actions.configurations import EzytrackAuthConfig, PullObservationsConfig

ASSET = {
    "id": "a1", "imei": "352094080000001", "name": "Land Cruiser 1",
    "registrationNumber": "ABC123", "assetType": "Truck", "disabled": False,
}


def point(minutes_ago, lat=-15.9, lon=30.1):
    ts = datetime.now(tz=timezone.utc) - timedelta(minutes=minutes_ago)
    return {"timestamp": ts.isoformat().replace("+00:00", "Z"), "latitude": lat, "longitude": lon, "speed": 40, "angle": 90}


def make_integration(auth_data=None):
    configurations = []
    if auth_data is not None:
        configurations.append(SimpleNamespace(action=SimpleNamespace(value="auth"), data=auth_data))
    return SimpleNamespace(id="779ff3ab-5589-4f4c-9e0a-ae8d6c9edff0", base_url=None, configurations=configurations)


AUTH = {"email": "Fleet@Example.org", "password": "secret", "organisation_name": ""}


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
    fake = SimpleNamespace(
        sign_in=AsyncMock(return_value=SignInResult(token="tok", organisation_name="Chewore")),
        get_assets=AsyncMock(return_value=[ASSET]),
        get_history=AsyncMock(return_value=[point(10), point(5)]),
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


@pytest.mark.asyncio
async def test_first_run_signs_in_fetches_the_lookback_window_and_sends_positions(state, client, sent, activity):
    result = await run_pull(lookback_days=3)

    client.sign_in.assert_awaited_once_with("Fleet@Example.org", "secret")
    _, organisation, imei, start, end = client.get_history.await_args.args
    assert (organisation, imei) == ("Chewore", "352094080000001")
    assert timedelta(days=3) - (end - start) < timedelta(seconds=5)
    assert sent.await_count == 1
    assert len(sent.await_args.kwargs["observations"]) == 2
    assert result["observations_sent"] == 2
    assert state.store[("pull_observations", "a1")]["latest_timestamp"]
    assert "Sent 2 new positions from 1 of 1 vehicle in Chewore." == activity.await_args.kwargs["title"]


@pytest.mark.asyncio
async def test_later_runs_reuse_the_saved_token_and_skip_positions_already_sent(state, client, sent, activity):
    already_sent = [point(10), point(5)]
    client.get_history.return_value = already_sent
    await run_pull()
    client.sign_in.reset_mock()
    sent.reset_mock()
    client.get_history.return_value = [already_sent[1], point(1)]  # the first one was sent last run

    result = await run_pull()

    client.sign_in.assert_not_awaited()
    assert result["observations_sent"] == 1
    assert len(sent.await_args.kwargs["observations"]) == 1


@pytest.mark.asyncio
async def test_a_replaced_token_triggers_one_new_sign_in(state, client, sent, activity):
    state.store[("auth", "session")] = {"token": "old", "email": "fleet@example.org", "organisation": "Chewore"}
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
async def test_disabled_vehicles_are_skipped(state, client, sent, activity):
    client.get_assets.return_value = [{**ASSET, "disabled": True}]

    result = await run_pull()

    client.get_history.assert_not_awaited()
    assert result["observations_sent"] == 0
    assert "No new positions" in activity.await_args.kwargs["title"]


@pytest.mark.asyncio
async def test_one_vehicle_failing_does_not_stop_the_others(state, client, sent, activity):
    client.get_assets.return_value = [ASSET, {**ASSET, "id": "a2", "name": "Hilux 2"}]
    client.get_history.side_effect = [EzytrackError("busy", 500), [point(3)]]

    result = await run_pull()

    assert result["observations_sent"] == 1
    assert result["vehicles_with_errors"] == ["Land Cruiser 1"]
    titles = [c.kwargs["title"] for c in activity.await_args_list]
    assert "Couldn't get positions for Land Cruiser 1. Ezypro sent back an error: busy" in titles
    assert titles[-1] == (
        "Sent 1 new position from 1 of 2 vehicles in Chewore. "
        "1 of 2 vehicles had a problem: Land Cruiser 1."
    )


@pytest.mark.asyncio
async def test_bad_credentials_fail_the_run_with_a_plain_message(state, client, sent, activity):
    client.sign_in.side_effect = EzytrackAuthError("Invalid credentials", 401)

    with pytest.raises(handlers.EzytrackSetupError) as error:
        await run_pull()

    assert "didn't accept the email and password" in str(error.value)
    sent.assert_not_awaited()


@pytest.mark.asyncio
async def test_missing_sign_in_settings_fail_with_a_plain_message(state, client, sent, activity):
    with pytest.raises(handlers.EzytrackSetupError) as error:
        await run_pull(auth=None)

    assert "sign-in settings are missing" in str(error.value)


@pytest.mark.asyncio
async def test_auth_check_reports_the_vehicles_found(state, client):
    result = await handlers.action_auth(
        integration=make_integration(), action_config=EzytrackAuthConfig.parse_obj(AUTH)
    )

    assert result["valid_credentials"] is True
    assert result["vehicles"] == ["Land Cruiser 1"]
    assert state.store[("auth", "session")]["token"] == "tok"


@pytest.mark.asyncio
async def test_auth_check_explains_two_factor_sign_in(state, client):
    client.sign_in.side_effect = EzytrackTwoFactorRequired("2fa")

    result = await handlers.action_auth(
        integration=make_integration(), action_config=EzytrackAuthConfig.parse_obj(AUTH)
    )

    assert result["valid_credentials"] is False
    assert "two-factor sign-in is on" in result["message"]


@pytest.mark.asyncio
async def test_when_every_vehicle_fails_the_summary_does_not_say_nothing_new(state, client, sent, activity):
    client.get_history.side_effect = EzytrackError("Something went wrong.", 500)

    await run_pull()

    assert activity.await_args.kwargs["title"] == (
        "No positions were sent from Chewore. 1 of 1 vehicle had a problem: Land Cruiser 1."
    )


@pytest.mark.asyncio
async def test_a_vehicle_without_a_tracking_device_is_reported(state, client, sent, activity):
    client.get_assets.return_value = [{**ASSET, "imei": None}]

    result = await run_pull()

    client.get_history.assert_not_awaited()
    assert result["vehicles_with_errors"] == ["Land Cruiser 1"]
    titles = [c.kwargs["title"] for c in activity.await_args_list]
    assert "Couldn't get positions for Land Cruiser 1 because it has no tracking device in Ezypro." in titles


@pytest.mark.asyncio
async def test_a_second_run_is_skipped_while_the_first_is_still_running(state, client, sent, activity):
    state.store[("pull_observations", "run-lock")] = "1"

    result = await run_pull()

    assert result == {"skipped": True}
    client.get_assets.assert_not_awaited()
    assert activity.await_args.kwargs["title"] == "Skipped this check because the previous one is still running."


@pytest.mark.asyncio
async def test_the_run_lock_is_released_even_when_the_run_fails(state, client, sent, activity):
    client.sign_in.side_effect = EzytrackAuthError("nope", 401)

    with pytest.raises(handlers.EzytrackSetupError):
        await run_pull()

    assert ("pull_observations", "run-lock") not in state.store


@pytest.mark.asyncio
async def test_positions_are_sent_oldest_first_and_progress_is_saved_after_each_batch(state, client, sent, activity, mocker):
    mocker.patch.object(handlers, "BATCH_SIZE", 2)
    newest, middle, oldest = point(1), point(2), point(3)
    client.get_history.return_value = [newest, middle, oldest]  # Ezypro returns newest first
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
async def test_incomplete_sign_in_settings_name_the_missing_field(state, client, sent, activity):
    with pytest.raises(handlers.EzytrackSetupError) as error:
        await run_pull(auth={"email": "fleet@example.org"})

    assert "incomplete (password)" in str(error.value)


@pytest.mark.asyncio
async def test_a_vehicle_ezypro_cant_find_is_explained_as_a_missing_vehicle(state, client, sent, activity):
    from app.actions.client import EzytrackNotFoundError
    client.get_history.side_effect = EzytrackNotFoundError("That vehicle is not on this login", 404)

    await run_pull()

    titles = [c.kwargs["title"] for c in activity.await_args_list]
    assert (
        "Couldn't get positions for Land Cruiser 1. "
        "Ezypro couldn't find this vehicle for the user Gundi signs in with."
    ) in titles


def test_long_lists_of_vehicle_names_are_shortened():
    assert handlers._names([f"v{i}" for i in range(12)]) == "v0, v1, v2, v3, v4, v5, v6, v7, v8, v9 and 2 more"


@pytest.mark.asyncio
async def test_a_run_stops_sending_at_the_time_limit_and_says_what_is_left(state, client, sent, activity, mocker):
    mocker.patch.object(handlers, "BATCH_SIZE", 1)
    clock = iter([0, 0, 0, 0, 999, 999, 999, 999])  # the limit passes after the first batch
    mocker.patch.object(handlers.time, "monotonic", lambda: next(clock))
    mocker.patch.object(handlers, "TIME_BUDGET_SECONDS", 10)
    client.get_history.return_value = [point(3), point(2), point(1)]

    result = await run_pull()

    assert result["observations_sent"] == 1
    assert result["vehicles_unfinished"] == ["Land Cruiser 1"]
    assert state.store[("pull_observations", "a1")]["latest_timestamp"] == sent.await_args.kwargs["observations"][0]["recorded_at"]
    assert activity.await_args.kwargs["title"] == (
        "Sent 1 new position from 1 of 1 vehicle in Chewore. Stopped early to stay within the time limit. "
        "1 vehicle still has older positions to send: Land Cruiser 1."
    )


@pytest.mark.asyncio
async def test_vehicles_are_pulled_side_by_side(state, client, sent, activity):
    client.get_assets.return_value = [{**ASSET, "id": f"a{i}", "imei": f"imei{i}", "name": f"V{i}"} for i in range(3)]
    running = 0
    most_at_once = 0

    async def slow_history(*args):
        nonlocal running, most_at_once
        running += 1
        most_at_once = max(most_at_once, running)
        await asyncio.sleep(0.01)
        running -= 1
        return [point(1)]

    client.get_history.side_effect = slow_history

    result = await run_pull()

    assert most_at_once == 3
    assert result["observations_sent"] == 3
    assert result["vehicles_with_new_positions"] == 3


@pytest.mark.asyncio
async def test_an_unexpected_send_error_on_one_vehicle_does_not_stop_the_others(state, client, sent, activity):
    client.get_assets.return_value = [ASSET, {**ASSET, "id": "a2", "imei": "imei2", "name": "Hilux 2"}]
    calls = 0

    async def send(observations, integration_id):
        nonlocal calls
        calls += 1
        if observations[0]["source"] == ASSET["imei"]:
            raise RuntimeError("Gundi said no")

    sent.side_effect = send

    result = await run_pull()

    assert result["observations_sent"] == 2
    assert result["vehicles_with_errors"] == ["Land Cruiser 1"]
    titles = [c.kwargs["title"] for c in activity.await_args_list]
    assert "Couldn't send positions for Land Cruiser 1 to Gundi because something went wrong: Gundi said no" in titles
