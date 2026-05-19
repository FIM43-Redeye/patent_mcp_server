"""Unit tests for ppubs_download_patent_pdf argument wiring."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from patent_mcp_server.config import config
from patent_mcp_server.patents import ppubs_download_patent_pdf
from patent_mcp_server.uspto.ppubs_uspto_gov import PpubsClient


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


@pytest.mark.unit
async def test_download_image_save_url_has_no_internal_segment():
    """The PDF save endpoint is /api/print/save/{pdfName}.

    Live ppubs.uspto.gov returns 404 for the legacy
    /api/internal/print/save/{pdfName} path the code used; dropping the
    stale '/internal' segment returns the real PDF (HTTP 200,
    application/pdf). This test pins the corrected URL so the regression
    cannot silently come back.
    """
    client = PpubsClient()
    client.case_id = "CASE123"  # skip get_session()

    def fake_post(url, **kwargs):
        resp = MagicMock()
        resp.status_code = 200
        if url.endswith("/api/print/imageviewer"):
            resp.text = "jobid-1"  # _request_save returns the print job id
        elif url.endswith("/api/print/print-process"):
            resp.json.return_value = [
                {"printStatus": "COMPLETED", "pdfName": "US-9876543-B2_X.pdf"}
            ]
        else:  # pragma: no cover - unexpected endpoint
            raise AssertionError(f"unexpected POST {url}")
        return resp

    captured = {}

    def fake_build_request(method, url, **kwargs):
        captured["method"] = method
        captured["url"] = url
        return MagicMock()

    pdf_resp = MagicMock()
    pdf_resp.status_code = 200
    pdf_resp.aread = AsyncMock(return_value=b"%PDF-1.7 fake")

    client.client = MagicMock()
    client.client.post = AsyncMock(side_effect=fake_post)
    client.client.build_request = MagicMock(side_effect=fake_build_request)
    client.client.send = AsyncMock(return_value=pdf_resp)
    client.client.aclose = AsyncMock()

    result = await client.download_image(
        "US-9876543-B2", "uspat/US/09/876/543", 1, "USPAT"
    )

    assert result["success"] is True
    assert "/api/internal/print/save/" not in captured["url"]
    assert captured["url"] == (
        f"{config.PPUBS_BASE_URL}/api/print/save/US-9876543-B2_X.pdf"
    )
