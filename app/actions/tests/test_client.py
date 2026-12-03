import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from app.actions.client import (
    EzytrackAuthError,
    EzytrackClient,
    EzytrackError,
    EzytrackNotFoundError,
    EzytrackPermissionError,
    EzytrackTwoFactorRequired,
    history_windows,
)

BASE = "https://ezytrack.test/api/v1"


def make_client(handler):
    return EzytrackClient(base_url=BASE, transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_sign_in_returns_the_token_and_the_users_organisation():
    def handler(request):
        assert request.url.path == "/api/v1/auth"
        assert json.loads(request.content) == {"email": "a@b.co", "password": "pw"}
        return httpx.Response(200, json={
            "status": True,
            "data": {"token": "tok", "tokenType": "Bearer", "user": {"organisationName": "Acme Transport"}},
        })

    result = await make_client(handler).sign_in("a@b.co", "pw")

    assert result.token == "tok"
    assert result.organisation_name == "Acme Transport"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 401])
async def test_sign_in_rejected_raises_auth_error_with_ezypros_message(status):
    client = make_client(lambda r: httpx.Response(status, json={"status": False, "message": "Wrong password"}))

    with pytest.raises(EzytrackAuthError) as error:
        await client.sign_in("a@b.co", "bad")

    assert error.value.message == "Wrong password"


@pytest.mark.asyncio
async def test_sign_in_with_two_factor_on_raises_two_factor_required():
    client = make_client(lambda r: httpx.Response(200, json={
        "status": True, "data": {"twoFactorRequired": True, "challengeToken": "c"},
    }))

    with pytest.raises(EzytrackTwoFactorRequired):
        await client.sign_in("a@b.co", "pw")


@pytest.mark.asyncio
async def test_sign_in_unreachable_raises_ezytrack_error():
    def handler(request):
        raise httpx.ConnectError("boom")

    with pytest.raises(EzytrackError):
        await make_client(handler).sign_in("a@b.co", "pw")


@pytest.mark.asyncio
async def test_get_assets_puts_the_encoded_organisation_in_the_path_and_sends_the_token():
    def handler(request):
        assert request.url.raw_path == b"/api/v1/Acme%20Transport/assets"
        assert request.headers["Authorization"] == "Bearer tok"
        return httpx.Response(200, json={"status": True, "data": {"items": [{"id": "1"}, {"id": "2"}]}})

    assets = await make_client(handler).get_assets("tok", "Acme Transport")

    assert [a["id"] for a in assets] == ["1", "2"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status, error_class", [
    (401, EzytrackAuthError),
    (403, EzytrackPermissionError),
    (404, EzytrackNotFoundError),
    (500, EzytrackError),
])
async def test_data_errors_map_to_specific_exceptions(status, error_class):
    client = make_client(lambda r: httpx.Response(status, json={"status": False, "message": "nope"}))

    with pytest.raises(error_class) as error:
        await client.get_assets("tok", "Acme")

    assert error.value.status_code == status


@pytest.mark.asyncio
async def test_get_history_reads_every_page():
    pages = {1: [{"id": "p1"}, {"id": "p2"}], 2: [{"id": "p3"}]}
    requested = []

    def handler(request):
        body = json.loads(request.content)
        requested.append(body["page"])
        assert body["imei"] == "a1"
        assert body["pageSize"] == 2
        return httpx.Response(200, json={
            "status": True, "data": {"items": pages[body["page"]], "totalCount": 3, "page": body["page"]},
        })

    end = datetime(2026, 12, 1, tzinfo=timezone.utc)
    points = await make_client(handler).get_history("tok", "Acme", "a1", end - timedelta(days=1), end, page_size=2)

    assert [p["id"] for p in points] == ["p1", "p2", "p3"]
    assert requested == [1, 2]


@pytest.mark.asyncio
async def test_get_history_sends_utc_times_in_ezypros_format():
    def handler(request):
        body = json.loads(request.content)
        assert body["from"] == "2026-11-30T00:00:00.000Z"
        assert body["to"] == "2026-12-01T00:00:00.000Z"
        return httpx.Response(200, json={"status": True, "data": {"items": [], "totalCount": 0}})

    end = datetime(2026, 12, 1, tzinfo=timezone.utc)
    await make_client(handler).get_history("tok", "Acme", "a1", end - timedelta(days=1), end)


def test_history_windows_never_exceed_31_days():
    end = datetime(2026, 12, 1, tzinfo=timezone.utc)
    windows = history_windows(end - timedelta(days=70), end)

    assert len(windows) == 3
    assert windows[0][0] == end - timedelta(days=70)
    assert windows[-1][1] == end
    assert all(w_end - w_start <= timedelta(days=31) for w_start, w_end in windows)


@pytest.mark.asyncio
async def test_sign_in_without_integration_permission_raises_permission_error():
    client = make_client(lambda r: httpx.Response(403, json={"status": False, "message": "Integration View required"}))

    with pytest.raises(EzytrackPermissionError):
        await client.sign_in("a@b.co", "pw")


@pytest.mark.asyncio
async def test_get_history_keeps_paging_when_ezypro_returns_fewer_rows_than_asked():
    def handler(request):
        page = json.loads(request.content)["page"]
        items = [{"id": f"p{page}-{i}"} for i in range(100)] if page <= 3 else []
        return httpx.Response(200, json={"status": True, "data": {"items": items, "totalCount": 300}})

    end = datetime(2026, 12, 1, tzinfo=timezone.utc)
    points = await make_client(handler).get_history("tok", "Acme", "imei", end - timedelta(days=1), end, page_size=500)

    assert len(points) == 300


def test_history_windows_can_be_smaller_but_never_over_31_days():
    end = datetime(2026, 12, 1, tzinfo=timezone.utc)

    daily = history_windows(end - timedelta(days=3), end, window=timedelta(days=1))
    capped = history_windows(end - timedelta(days=40), end, window=timedelta(days=90))

    assert [w_end - w_start for w_start, w_end in daily] == [timedelta(days=1)] * 3
    assert all(w_end - w_start <= timedelta(days=31) for w_start, w_end in capped)


@pytest.mark.asyncio
async def test_an_unreachable_ezypro_raises_a_connection_error():
    from app.actions.client import EzytrackConnectionError

    def handler(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(EzytrackConnectionError):
        await make_client(handler).get_assets("tok", "Acme")



@pytest.mark.asyncio
@pytest.mark.parametrize("response", [
    httpx.Response(200, text="<html>maintenance</html>"),
    httpx.Response(200, json=["not", "an", "object"]),
    httpx.Response(200, json={"status": True}),
    httpx.Response(200, json={"status": True, "data": {"items": "oops", "totalCount": 1}}),
    httpx.Response(200, json={"status": True, "data": {"totalCount": 12}}),
    httpx.Response(200, json={"status": True, "data": {"items": None, "totalCount": 12}}),
])
async def test_an_unreadable_history_answer_is_an_error_not_an_empty_day(response):
    client = make_client(lambda request: response)

    with pytest.raises(EzytrackError):
        await client.get_history(
            "tok", "Acme", "imei1",
            datetime(2026, 11, 1, tzinfo=timezone.utc), datetime(2026, 11, 2, tzinfo=timezone.utc),
        )
