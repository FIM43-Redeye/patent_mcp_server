"""
Input validation models for USPTO Patent MCP Server.

This module provides Pydantic models for validating input parameters
to ensure data integrity and provide clear error messages.
"""

import re
from pydantic import BaseModel, Field, field_validator
from typing import Optional


class PatentNumberInput(BaseModel):
    """Validation model for patent numbers."""

    patent_number: str = Field(..., min_length=1, description="Patent number")

    @field_validator('patent_number')
    @classmethod
    def validate_patent_number(cls, v: str) -> str:
        """Validate and clean patent number."""
        # Remove any non-numeric characters
        cleaned = ''.join(c for c in str(v) if c.isdigit())
        if not cleaned:
            raise ValueError("Patent number must contain at least one digit")
        return cleaned


class ApplicationNumberInput(BaseModel):
    """Validation model for application numbers."""

    app_num: str = Field(..., min_length=1, description="Application number")

    @field_validator('app_num')
    @classmethod
    def validate_app_num(cls, v: str) -> str:
        """Validate and clean application number."""
        # Remove slashes, commas, and spaces
        cleaned = ''.join(c for c in str(v) if c.isdigit())
        if not cleaned:
            raise ValueError("Application number must contain at least one digit")
        if len(cleaned) < 6:
            raise ValueError("Application number must be at least 6 digits")
        return cleaned


class SearchQueryInput(BaseModel):
    """Validation model for search queries."""

    query: str = Field(..., min_length=1, description="Search query string")
    start: int = Field(default=0, ge=0, description="Starting position")
    limit: int = Field(default=100, ge=1, le=1000, description="Maximum results")

    @field_validator('query')
    @classmethod
    def validate_query(cls, v: str) -> str:
        """Validate query string."""
        v = v.strip()
        if not v:
            raise ValueError("Query cannot be empty or whitespace only")
        return v


class GuidInput(BaseModel):
    """Validation model for document GUIDs."""

    guid: str = Field(..., min_length=1, description="Document GUID")
    source_type: str = Field(..., min_length=1, description="Source type")

    @field_validator('guid')
    @classmethod
    def validate_guid(cls, v: str) -> str:
        """Validate GUID format."""
        v = v.strip()
        if not v:
            raise ValueError("GUID cannot be empty")
        return v

    @field_validator('source_type')
    @classmethod
    def validate_source_type(cls, v: str) -> str:
        """Validate source type."""
        v = v.strip()
        valid_sources = ["USPAT", "US-PGPUB", "USOCR"]
        if v not in valid_sources:
            raise ValueError(f"Source type must be one of: {', '.join(valid_sources)}")
        return v


class PaginationInput(BaseModel):
    """Validation model for pagination parameters."""

    offset: int = Field(default=0, ge=0, description="Number of records to skip")
    limit: int = Field(default=25, ge=1, le=1000, description="Number of records to return")


def validate_patent_number(patent_number: str) -> str:
    """
    Validate and clean a patent number.

    Args:
        patent_number: Raw patent number input

    Returns:
        Cleaned patent number string

    Raises:
        ValueError: If patent number is invalid
    """
    try:
        validated = PatentNumberInput(patent_number=patent_number)
        return validated.patent_number
    except Exception as e:
        raise ValueError(f"Invalid patent number: {str(e)}")


# Legacy PPUBS field codes used in the old slash-prefix form (e.g. "TTL/x").
# That form is silently loose-matched by PPUBS today (issue #21), not errored,
# so it must be rejected client-side with guidance toward the dot-suffix form.
_LEGACY_SLASH_CODES = (
    "TTL|TI|AB|ABST|ABTX|ABTL|DETD|SPEC|CLM|CLMS|IN|INV|AANM|AN|APN|"
    "AS|ASNM|ASSG|PN|PA|CPC|CPCL|CCL|ICL|IPC|PD|AD|ISD|APD|FD|PRIR|KD|REIS"
)
_RE_QUOTED = re.compile(r'"[^"]*"')
_RE_COLON_FIELD = re.compile(r"\b[A-Za-z][A-Za-z_]*\s*:")
# `=` is valid in BRS date syntax (@pd>=20200101), so only flag `word=`
# when the word is NOT preceded by an '@' date-field marker.
_RE_EQUALS_FIELD = re.compile(r"(?<!@)\b[A-Za-z][A-Za-z_]*\s*=(?![=])")
_RE_LEGACY_SLASH = re.compile(rf"\b(?:{_LEGACY_SLASH_CODES})\s*/", re.IGNORECASE)

_BRS_HELP = (
    "PPUBS uses BRS syntax: a term followed by a dot-suffix field code, "
    "not 'field:value' / 'field=value' / 'FIELD/term'. Examples: "
    "Microsoft.as. (assignee), \"neural network\".ti. (title), Smith.in. "
    "(inventor), (\"9876543\").pn. (patent number), G06N3/08.cpc. (CPC). "
    "Combine with AND / OR / NOT. Bare terms (machine learning) search all "
    "fields. See the tool docstring for the full field-suffix list."
)

# Above this many hits, an unfielded query is almost certainly not doing
# what the caller intended -- PPUBS loose-matched it and is returning the
# newest grants first. Heuristic; non-fatal.
_BROAD_QUERY_HIT_THRESHOLD = 50_000
_RE_BRS_FIELD_SUFFIX = re.compile(r"\.\w{1,6}\.")
_RE_BRS_OPERATOR = re.compile(
    r"\b(AND|OR|NOT|ADJ\d*|NEAR\d*|SAME|WITH)\b", re.IGNORECASE
)


def validate_ppubs_brs_query(query: str) -> str:
    """Reject unambiguously-non-BRS query syntax with actionable guidance.

    PPUBS does not error on malformed BRS; it silently loose-matches it and
    returns millions of date-sorted hits (issue #21). We cannot detect that
    after the fact (the API gives no signal), so we reject the structured
    mistakes an LLM/user most often makes -- Lucene `field:value`,
    `field=value`, and the legacy `FIELD/term` slash-prefix -- before the
    request is sent. Syntactically-valid queries (including broad bare-term
    ones) are passed through unchanged; broad ones are flagged separately by
    ppubs_broad_query_warning.

    Args:
        query: Raw user query string.

    Returns:
        The stripped query, if it is not obviously-non-BRS.

    Raises:
        ValueError: If the query uses a non-BRS syntax we can recognize.
    """
    q = query.strip()
    if not q:
        raise ValueError("Query cannot be empty or whitespace only")

    # Ignore anything inside double quotes (phrases may legitimately contain
    # ':' '=' '/'); only the query structure outside quotes is judged.
    outside = _RE_QUOTED.sub(" ", q)

    if _RE_LEGACY_SLASH.search(outside):
        raise ValueError(
            "Query uses the legacy slash-prefix field form (e.g. 'TTL/...'), "
            f"which PPUBS no longer honors. {_BRS_HELP}"
        )
    if _RE_COLON_FIELD.search(outside):
        raise ValueError(
            "Query uses 'field:value' syntax, which PPUBS does not support "
            f"(it is silently ignored). {_BRS_HELP}"
        )
    if _RE_EQUALS_FIELD.search(outside):
        raise ValueError(
            "Query uses 'field=value' syntax, which PPUBS does not support "
            f"(it is silently ignored). {_BRS_HELP}"
        )
    return q


def ppubs_broad_query_warning(query: str, total: Optional[int]) -> Optional[str]:
    """Non-fatal warning when an unfielded query matched an implausible number.

    A bare query with no field suffix and no boolean operator that matches
    tens of thousands of records was almost certainly loose-matched; PPUBS
    returns those newest-first, so the top results look like "the latest
    patents" regardless of intent (issue #21). Fielded or operator-bearing
    queries, and small result sets, are trusted and return None.

    Args:
        query: The (validated) query string.
        total: Total hit count reported by PPUBS (numFound), or None.

    Returns:
        A warning string, or None if the query/result looks intentional.
    """
    if not total or total < _BROAD_QUERY_HIT_THRESHOLD:
        return None
    if _RE_BRS_FIELD_SUFFIX.search(query) or _RE_BRS_OPERATOR.search(query):
        return None
    return (
        f"Query {query!r} has no BRS field qualifier and matched "
        f"{total:,} records; PPUBS returns these newest-first, so the "
        "results may be the latest grants rather than what you intended. "
        "For a targeted search use BRS dot-suffix syntax, e.g. "
        f'"{query}".ti. (title), .ab. (abstract), .clm. (claims), '
        ".in. (inventor), .as. (assignee). See the tool docstring."
    )


def validate_app_number(app_num: str) -> str:
    """
    Validate and clean an application number.

    Args:
        app_num: Raw application number input

    Returns:
        Cleaned application number string

    Raises:
        ValueError: If application number is invalid
    """
    try:
        validated = ApplicationNumberInput(app_num=app_num)
        return validated.app_num
    except Exception as e:
        raise ValueError(f"Invalid application number: {str(e)}")
