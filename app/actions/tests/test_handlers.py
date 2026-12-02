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

    manager = SimpleNamespace(get_state=get_state, set_state=set_state, store=store)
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
    assert "Sent 2 new positions from 1 of 1 vehicles in Chewore." == activity.await_args.kwargs["title"]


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
        "Sent 1 new positions from 1 of 2 vehicles in Chewore. "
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
        "No positions were sent from Chewore. 1 of 1 vehicles had a problem: Land Cruiser 1."
    )


@pytest.mark.asyncio
async def test_a_vehicle_without_a_tracking_device_is_reported(state, client, sent, activity):
    client.get_assets.return_value = [{**ASSET, "imei": None}]

    result = await run_pull()

    client.get_history.assert_not_awaited()
    assert result["vehicles_with_errors"] == ["Land Cruiser 1"]
    titles = [c.kwargs["title"] for c in activity.await_args_list]
    assert "Couldn't get positions for Land Cruiser 1 because it has no tracking device in Ezypro." in titles
