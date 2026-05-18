"""Unit tests for odp_search_applications post-slicing (issue #18)."""

from unittest.mock import AsyncMock, patch

import pytest

from patent_mcp_server.patents import (
    odp_search_applications,
    odp_search_datasets,
)


def _fake_upstream_response(num_records: int) -> dict:
    """Build a fake ODP /applications/search response with N file wrappers."""
    return {
        "count": num_records,
        "patentFileWrapperDataBag": [
            {
                "applicationNumberText": f"1612345{i}",
                "applicationMetaData": {"filingDate": "2020-01-01"},
                "eventDataBag": [{"event": f"e{i}"}],
            }
            for i in range(num_records)
        ],
    }


@pytest.mark.unit
async def test_search_post_slices_to_user_limit():
    """Upstream returns 20 records but caller asked for limit=3 → 3 returned."""
    upstream = _fake_upstream_response(20)
    with patch(
        "patent_mcp_server.patents.api_client.make_request",
        new=AsyncMock(return_value=upstream),
    ):
        result = await odp_search_applications(query="knowledge graph", limit=3)

    assert result["success"] is True
    assert result["count"] == 3
    assert len(result["results"]) == 3
    assert result["limit"] == 3
    # has_more should reflect that more records exist beyond what we returned.
    assert result["total"] == 20
    assert result["has_more"] is True


@pytest.mark.unit
async def test_search_passes_through_when_upstream_under_limit():
    """If upstream already returns ≤ limit, no slicing changes anything."""
    upstream = _fake_upstream_response(2)
    with patch(
        "patent_mcp_server.patents.api_client.make_request",
        new=AsyncMock(return_value=upstream),
    ):
        result = await odp_search_applications(query="anything", limit=10)

    assert result["count"] == 2
    assert len(result["results"]) == 2


@pytest.mark.unit
async def test_search_propagates_upstream_error():
    """When the API client returns an error dict, we don't try to slice it."""
    error = {"error": True, "message": "boom", "error_code": "HTTP_500"}
    with patch(
        "patent_mcp_server.patents.api_client.make_request",
        new=AsyncMock(return_value=error),
    ):
        result = await odp_search_applications(query="anything", limit=3)

    assert result == error


@pytest.mark.unit
async def test_search_handles_empty_databag():
    """No patentFileWrapperDataBag in response shouldn't crash."""
    upstream = {"count": 0}
    with patch(
        "patent_mcp_server.patents.api_client.make_request",
        new=AsyncMock(return_value=upstream),
    ):
        result = await odp_search_applications(query="nothing", limit=3)

    # Without the bag, from_odp falls through to the "direct data" branch.
    assert result["success"] is True


def _captured_request(mock):
    """Return (url, method, body) from a mocked make_request call.

    Tolerates both positional and keyword forms of method/data.
    """
    args, kwargs = mock.call_args
    url = args[0]
    method = kwargs.get("method", args[1] if len(args) > 1 else None)
    body = kwargs.get("data", args[2] if len(args) > 2 else None)
    return url, method, body


@pytest.mark.unit
async def test_search_issues_post_with_structured_body():
    """ODP /applications/search is a POST endpoint that takes a JSON body.

    The query, date range and pagination must travel in that body, not as
    GET query-string params (which ODP silently drops -- the root cause of
    the "search returns date-sorted nonsense" bug).
    """
    mock = AsyncMock(return_value=_fake_upstream_response(2))
    with patch("patent_mcp_server.patents.api_client.make_request", new=mock):
        await odp_search_applications(
            query="neural network",
            assignee_name="Microsoft Technology Licensing, LLC",
            filing_date_from="2020-01-01",
            filing_date_to="2020-12-31",
            offset=10,
            limit=5,
        )

    url, method, body = _captured_request(mock)
    assert url.endswith("/api/v1/patent/applications/search")
    assert "?" not in url, "search params must be in the POST body, not the URL"
    assert str(method).upper() == "POST"
    assert body["q"] == "neural network"
    assert body["pagination"] == {"offset": 10, "limit": 5}
    assert {
        "name": "applicationMetaData.firstApplicantName",
        "value": ["Microsoft Technology Licensing, LLC"],
    } in body["filters"]
    assert {
        "field": "applicationMetaData.filingDate",
        "valueFrom": "2020-01-01",
        "valueTo": "2020-12-31",
    } in body["rangeFilters"]


@pytest.mark.unit
async def test_search_maps_identifier_filters_to_correct_fields():
    """Identifier filters must use the field names ODP actually indexes."""
    mock = AsyncMock(return_value=_fake_upstream_response(1))
    with patch("patent_mcp_server.patents.api_client.make_request", new=mock):
        await odp_search_applications(
            application_number="14412875",
            patent_number="9876543",
            inventor_name="Smith",
        )

    _, _, body = _captured_request(mock)
    by_name = {f["name"]: f["value"] for f in body["filters"]}
    assert by_name["applicationNumberText"] == ["14412875"]
    assert by_name["applicationMetaData.patentNumber"] == ["9876543"]
    assert by_name["applicationMetaData.inventorBag.inventorNameText"] == ["Smith"]


@pytest.mark.unit
async def test_search_datasets_uses_correct_param_names():
    """ODP bulk-data product search indexes on q/offset/limit.

    The old searchText/start/rows names are silently ignored by ODP, so
    every call returned the entire unfiltered product catalogue.
    """
    mock = AsyncMock(return_value={"count": 0})
    with patch("patent_mcp_server.patents.api_client.make_request", new=mock):
        await odp_search_datasets(query="patent assignment", offset=5, limit=3)

    url = mock.call_args.args[0]
    assert "q=patent" in url
    assert "offset=5" in url
    assert "limit=3" in url
    assert "searchText" not in url
    assert "start=" not in url
    assert "rows=" not in url
