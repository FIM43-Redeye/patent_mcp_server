"""Unit tests for ppubs_download_patent_pdf argument wiring."""

from unittest.mock import AsyncMock, patch

import pytest

from patent_mcp_server.patents import ppubs_download_patent_pdf


@pytest.mark.unit
async def test_download_pdf_passes_all_four_image_args():
    """download_image requires guid, image_location, page_count, document_type.

    Previously only (guid, type) were passed, so the call raised an
    unconditional TypeError and the tool never produced a PDF. The values
    needed are present on the PPUBS search result.
    """
    fake_patent = {
        "guid": "US-9876543-B2",
        "type": "USPAT",
        "imageLocation": "uspat/US/09/876/543",
        "pageCount": 27,
    }
    dl = AsyncMock(return_value={"success": True, "pdf_data": "BASE64"})
    with patch(
        "patent_mcp_server.patents._search_patent_by_number",
        new=AsyncMock(return_value={"patent": fake_patent}),
    ), patch(
        "patent_mcp_server.patents.ppubs_client.download_image", new=dl
    ):
        result = await ppubs_download_patent_pdf("9876543")

    assert result == {"success": True, "pdf_data": "BASE64"}
    dl.assert_awaited_once_with(
        "US-9876543-B2", "uspat/US/09/876/543", 27, "USPAT"
    )
