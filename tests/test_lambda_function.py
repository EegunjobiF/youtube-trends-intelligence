"""Offline unit tests (no network, no AWS). Run from the repo root: pytest"""
import csv
import io
import json
import sys
import urllib.error
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import lambda_function as lf  # noqa: E402

RUN_TIME = datetime(2026, 11, 26, 9, 0, 5, tzinfo=timezone.utc)


def _item(video_id="abc", with_stats=True):
    stats = (
        {"viewCount": "10", "likeCount": "2", "commentCount": "1"}
        if with_stats
        else {"viewCount": "10"}
    )
    return {
        "id": video_id,
        "snippet": {
            "title": "T",
            "channelTitle": "C",
            "categoryId": "10",
            "publishedAt": "2026-11-25T10:00:00Z",
            "tags": ["a", "b"],
            "thumbnails": {"default": {"url": "http://x/default.jpg"}},
            "description": "line1\nline2, with comma",
        },
        "statistics": stats,
    }


def test_record_matches_schema_and_flags():
    rec = lf.to_record(_item(), "2026-11-26")
    assert list(rec) == lf.COLUMNS
    assert rec["tags"] == "a|b" and rec["views"] == 10 and rec["dislikes"] == 0
    assert rec["publish_time"] == "2026-11-25T10:00:00.000Z"
    assert rec["comments_disabled"] is False

    bare = lf.to_record(_item(with_stats=False), "2026-11-26")
    assert bare["comments_disabled"] is True and bare["ratings_disabled"] is True
    assert bare["comment_count"] == 0 and bare["likes"] == 0


def test_csv_header_and_roundtrip():
    text = lf.build_csv([lf.to_record(_item(), "2026-11-26")])
    assert text.splitlines()[0] == ",".join(lf.COLUMNS)
    row = next(csv.DictReader(io.StringIO(text)))
    assert row["description"] == "line1\nline2, with comma"


def test_s3_keys():
    json_key, csv_key = lf.build_s3_keys("raw/youtube/trending", RUN_TIME)
    assert json_key == (
        "raw/youtube/trending/year=2026/month=11/day=26/"
        "trending_2026-11-26T09-00-05Z.json"
    )
    assert csv_key.endswith(".csv")


def test_collect_writes_both_files_with_content_types():
    s3 = MagicMock()
    cfg = lf.Config(api_key="k", bucket="b")
    with patch.object(lf, "fetch_trending", return_value=[_item("1"), _item("2")]):
        out = lf.collect(cfg, run_time=RUN_TIME, s3_client=s3)
    assert out["records"] == 2 and s3.put_object.call_count == 2
    types = {c.kwargs["ContentType"] for c in s3.put_object.call_args_list}
    assert types == {lf.JSON_CONTENT_TYPE, lf.CSV_CONTENT_TYPE}


def test_api_failure_raises_and_writes_nothing():
    s3 = MagicMock()
    body = json.dumps({"error": {"message": "API key not valid"}}).encode()
    err = urllib.error.HTTPError("u", 400, "Bad", {}, io.BytesIO(body))
    with patch.object(lf.urllib.request, "urlopen", side_effect=err):
        with pytest.raises(lf.YouTubeAPIError):
            lf.collect(lf.Config(api_key="k", bucket="b"), s3_client=s3)
    s3.put_object.assert_not_called()


def test_empty_result_writes_nothing():
    s3 = MagicMock()
    with patch.object(lf, "fetch_trending", return_value=[]):
        with pytest.raises(lf.YouTubeAPIError):
            lf.collect(lf.Config(api_key="k", bucket="b"), s3_client=s3)
    s3.put_object.assert_not_called()


def test_missing_env(monkeypatch):
    monkeypatch.delenv("YOUTUBE_API_KEY", raising=False)
    monkeypatch.delenv("S3_BUCKET", raising=False)
    with pytest.raises(lf.ConfigError):
        lf.Config.from_env()
