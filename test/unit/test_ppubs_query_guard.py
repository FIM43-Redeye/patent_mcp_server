"""Unit tests for the PPUBS BRS query guard (issue #21).

PPUBS silently loose-matches malformed queries (returning millions of
date-sorted hits whose top is always the latest-grants feed), with no
machine-readable error. The guard hard-rejects unambiguously-non-BRS
syntax and warns on broad unfielded queries.
"""

from unittest.mock import AsyncMock, patch

import pytest

from patent_mcp_server.patents import ppubs_search_patents
from patent_mcp_server.util.validation import (
    ppubs_broad_query_warning,
    validate_ppubs_brs_query,
)


# --- hard-reject: unambiguously-non-BRS structured syntax ---

@pytest.mark.unit
@pytest.mark.parametrize(
    "bad",
    [
        "assignee:Microsoft",
        'assigneeName:"Apple Inc."',
        "inventor:Smith",
        "inventor=Smith",
        "assignee=Apple",
        "TTL/neural network",
        "IN/Smith",
        "CPC/G06N",
        "AB/quantum",
    ],
)
def test_non_brs_syntax_is_rejected_with_guidance(bad):
    with pytest.raises(ValueError) as exc:
        validate_ppubs_brs_query(bad)
    msg = str(exc.value)
    # The error must teach the correct BRS form, not just say "invalid".
    assert ".as." in msg or ".ti." in msg or ".in." in msg or "BRS" in msg


# --- valid BRS must pass through untouched ---

@pytest.mark.unit
@pytest.mark.parametrize(
    "good",
    [
        '"neural network".ti.',
        "Smith.in. AND IBM.as.",
        "G06N3/08.cpc.",  # slash INSIDE a classification value is valid
        '("9876543").pn.',
        "machine learning",  # bare terms are valid BRS (warned, not rejected)
        "@pd>=20200101",  # BRS date syntax contains '=' but is valid
        "quantum AND (computing OR computer)",
    ],
)
def test_valid_brs_queries_pass(good):
    assert validate_ppubs_brs_query(good) == good.strip()


# --- soft warning: broad unfielded query that the API loose-matches ---

@pytest.mark.unit
def test_broad_unfielded_query_warns():
    w = ppubs_broad_query_warning("machine learning", 2_904_481)
    assert w and "newest-first" in w and "BRS" in w


@pytest.mark.unit
def test_fielded_query_does_not_warn():
    assert ppubs_broad_query_warning('"neural network".ti.', 9367) is None
    assert ppubs_broad_query_warning("Smith.in. AND IBM.as.", 5) is None


@pytest.mark.unit
def test_narrow_bare_query_below_threshold_does_not_warn():
    assert ppubs_broad_query_warning("crispr cas9", 1200) is None


@pytest.mark.unit
def test_no_warning_when_total_unknown():
    assert ppubs_broad_query_warning("machine learning", None) is None


# --- tool-layer behavior ---

@pytest.mark.unit
async def test_tool_rejects_non_brs_before_calling_api():
    """A non-BRS query must error out WITHOUT hitting the network."""
    rq = AsyncMock()
    with patch("patent_mcp_server.patents.ppubs_client.run_query", new=rq):
        result = await ppubs_search_patents(query="assignee:Microsoft")
    assert result.get("error") is True
    rq.assert_not_awaited()


@pytest.mark.unit
async def test_tool_attaches_warning_for_broad_query():
    raw = {"numFound": 2_904_481, "patents": [{"guid": "US-1-A"}]}
    with patch(
        "patent_mcp_server.patents.ppubs_client.run_query",
        new=AsyncMock(return_value=raw),
    ):
        result = await ppubs_search_patents(query="machine learning")
    assert result["success"] is True
    assert "warning" in result and "newest-first" in result["warning"]


@pytest.mark.unit
async def test_tool_no_warning_for_fielded_query():
    raw = {"numFound": 9367, "patents": [{"guid": "US-1-A"}]}
    with patch(
        "patent_mcp_server.patents.ppubs_client.run_query",
        new=AsyncMock(return_value=raw),
    ):
        result = await ppubs_search_patents(query='"neural network".ti.')
    assert result["success"] is True
    assert "warning" not in result
