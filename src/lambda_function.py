"""YouTube trending collector (AWS Lambda).

Fetches the current "most popular" chart from the YouTube Data API v3 and
writes it to S3 as JSON and CSV, partitioned by run date. The CSV schema is
identical to the historical ``USvideos.csv`` dataset (16 columns, same order),
so new files can be appended to the old data without cleaning.

Environment variables
---------------------
YOUTUBE_API_KEY : required. YouTube Data API v3 key.
S3_BUCKET       : required. Destination bucket name.
REGION_CODE     : optional. ISO country code of the chart (default ``US``).
MAX_VIDEOS      : optional. Videos to collect per run (default ``200``).
S3_PREFIX       : optional. Key prefix (default ``raw/youtube/trending``).

Only the Python standard library plus ``boto3`` (bundled with the Lambda
Python runtime) is used, so the deployment zip contains this single file.
"""
from __future__ import annotations

import csv
import io
import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

import boto3

logger = logging.getLogger()
logger.setLevel(logging.INFO)

API_URL = "https://www.googleapis.com/youtube/v3/videos"
PAGE_SIZE = 50  # hard maximum allowed by the API for this endpoint
MAX_ATTEMPTS = 3
REQUEST_TIMEOUT_SECONDS = 15

JSON_CONTENT_TYPE = "application/json"
CSV_CONTENT_TYPE = "text/csv; charset=utf-8"

# Must match USvideos.csv exactly (names and order).
COLUMNS: list[str] = [
    "video_id",
    "trending_date",
    "title",
    "channel_title",
    "category_id",
    "publish_time",
    "tags",
    "views",
    "likes",
    "dislikes",
    "comment_count",
    "thumbnail_link",
    "comments_disabled",
    "ratings_disabled",
    "video_error_or_removed",
    "description",
]


class CollectorError(Exception):
    """Base class for all collector failures."""


class ConfigError(CollectorError):
    """Raised when required configuration is missing or invalid."""


class YouTubeAPIError(CollectorError):
    """Raised when the YouTube Data API call fails or returns bad data."""


@dataclass(frozen=True)
class Config:
    """Runtime configuration, normally read from environment variables."""

    api_key: str
    bucket: str
    region_code: str = "US"
    max_videos: int = 200
    prefix: str = "raw/youtube/trending"

    @classmethod
    def from_env(cls) -> "Config":
        """Build a :class:`Config` from environment variables."""
        api_key = os.environ.get("YOUTUBE_API_KEY", "").strip()
        bucket = os.environ.get("S3_BUCKET", "").strip()
        missing = [
            name
            for name, value in (("YOUTUBE_API_KEY", api_key), ("S3_BUCKET", bucket))
            if not value
        ]
        if missing:
            raise ConfigError(f"Missing environment variables: {', '.join(missing)}")

        # Log shape only, never the key itself.
        if len(api_key) != 39 or not api_key.startswith("AIza"):
            logger.warning(
                "YOUTUBE_API_KEY looks malformed (length=%d); expected 39 chars "
                "starting with 'AIza'.",
                len(api_key),
            )

        try:
            max_videos = int(os.environ.get("MAX_VIDEOS", "200"))
        except ValueError as exc:
            raise ConfigError("MAX_VIDEOS must be an integer") from exc
        if max_videos < 1:
            raise ConfigError("MAX_VIDEOS must be >= 1")

        return cls(
            api_key=api_key,
            bucket=bucket,
            region_code=os.environ.get("REGION_CODE", "US").strip().upper(),
            max_videos=max_videos,
            prefix=os.environ.get("S3_PREFIX", "raw/youtube/trending").strip("/"),
        )


# --------------------------------------------------------------------------- #
# YouTube API
# --------------------------------------------------------------------------- #
def _error_message(exc: urllib.error.HTTPError) -> str:
    """Extract Google's error message from an HTTPError (never includes the key)."""
    try:
        body = json.loads(exc.read().decode("utf-8"))
        return str(body["error"]["message"])
    except (ValueError, KeyError, TypeError, OSError):
        return str(exc.reason)


def _api_get(params: dict[str, str]) -> dict[str, Any]:
    """GET the videos endpoint with retries on 429 / 5xx / network errors."""
    url = f"{API_URL}?{urllib.parse.urlencode(params)}"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(url, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            message = _error_message(exc)
            logger.warning(
                "YouTube API HTTP %s (attempt %d/%d): %s",
                exc.code, attempt, MAX_ATTEMPTS, message,
            )
            retryable = exc.code == 429 or exc.code >= 500
            if not retryable or attempt == MAX_ATTEMPTS:
                raise YouTubeAPIError(f"HTTP {exc.code}: {message}") from None
        except (urllib.error.URLError, TimeoutError) as exc:
            logger.warning(
                "Network error (attempt %d/%d): %s", attempt, MAX_ATTEMPTS, exc
            )
            if attempt == MAX_ATTEMPTS:
                raise YouTubeAPIError(f"Network error: {exc}") from None
        except ValueError:
            raise YouTubeAPIError("API returned invalid JSON") from None
        time.sleep(2 ** attempt)
    raise YouTubeAPIError("Exhausted retries")  # pragma: no cover


def fetch_trending(
    api_key: str, region_code: str = "US", max_videos: int = 200
) -> list[dict[str, Any]]:
    """Fetch up to ``max_videos`` trending videos, following pagination.

    Args:
        api_key: YouTube Data API v3 key.
        region_code: ISO 3166-1 alpha-2 country code of the chart.
        max_videos: Maximum number of unique videos to return.

    Returns:
        Raw ``video`` resources (``snippet`` + ``statistics``), de-duplicated.

    Raises:
        YouTubeAPIError: If the API call fails.
    """
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    page_token: str | None = None

    while len(items) < max_videos:
        params = {
            "part": "snippet,statistics",
            "chart": "mostPopular",
            "regionCode": region_code,
            "maxResults": str(PAGE_SIZE),
            "key": api_key,
        }
        if page_token:
            params["pageToken"] = page_token

        payload = _api_get(params)
        for item in payload.get("items", []):
            video_id = item.get("id")
            if video_id and video_id not in seen:
                seen.add(video_id)
                items.append(item)

        page_token = payload.get("nextPageToken")
        if not page_token:
            break

    logger.info("Fetched %d trending videos for region %s", len(items), region_code)
    return items[:max_videos]


# --------------------------------------------------------------------------- #
# Transformation
# --------------------------------------------------------------------------- #
def _to_int(value: Any, default: int = 0) -> int:
    """Convert ``value`` to int, returning ``default`` when missing/invalid."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _normalise_publish_time(value: str) -> str:
    """Match the historical format ``2017-11-13T17:13:01.000Z``."""
    if value.endswith("Z") and "." not in value:
        return value[:-1] + ".000Z"
    return value


def to_record(item: dict[str, Any], trending_date: str) -> dict[str, Any]:
    """Map one API video resource to the 16-column USvideos schema.

    Args:
        item: Raw video resource from the API.
        trending_date: Run date as ``YYYY-MM-DD`` (not the publish date).
    """
    snippet = item.get("snippet", {})
    stats = item.get("statistics", {})
    return {
        "video_id": item["id"],
        "trending_date": trending_date,
        "title": snippet.get("title", ""),
        "channel_title": snippet.get("channelTitle", ""),
        "category_id": _to_int(snippet.get("categoryId")),
        "publish_time": _normalise_publish_time(snippet.get("publishedAt", "")),
        "tags": "|".join(snippet.get("tags", [])),
        "views": _to_int(stats.get("viewCount")),
        "likes": _to_int(stats.get("likeCount")),
        # YouTube removed public dislike counts in Dec 2021 -> always 0 now.
        "dislikes": _to_int(stats.get("dislikeCount")),
        "comment_count": _to_int(stats.get("commentCount")),
        "thumbnail_link": snippet.get("thumbnails", {}).get("default", {}).get("url", ""),
        "comments_disabled": "commentCount" not in stats,
        "ratings_disabled": "likeCount" not in stats,
        "video_error_or_removed": False,
        "description": snippet.get("description", ""),
    }


def build_json(records: list[dict[str, Any]]) -> str:
    """Serialise records as a pretty-printed UTF-8 JSON array."""
    return json.dumps(records, ensure_ascii=False, indent=2)


def build_csv(records: list[dict[str, Any]]) -> str:
    """Serialise records as CSV with the exact USvideos header and order.

    Booleans are written as ``True``/``False`` (same as USvideos.csv).
    """
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return buffer.getvalue()


# --------------------------------------------------------------------------- #
# S3
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def get_s3_client() -> Any:
    """Return a cached S3 client (reused across warm Lambda invocations)."""
    return boto3.client("s3")


def build_s3_keys(prefix: str, run_time: datetime) -> tuple[str, str]:
    """Return ``(json_key, csv_key)`` for the given UTC run time."""
    stem = f"trending_{run_time.strftime('%Y-%m-%dT%H-%M-%SZ')}"
    folder = (
        f"{prefix.strip('/')}/year={run_time:%Y}/month={run_time:%m}/day={run_time:%d}"
    )
    return f"{folder}/{stem}.json", f"{folder}/{stem}.csv"


def upload_to_s3(
    client: Any, bucket: str, key: str, body: str, content_type: str
) -> None:
    """Put a UTF-8 text object in S3 with the given ContentType."""
    payload = body.encode("utf-8")
    client.put_object(Bucket=bucket, Key=key, Body=payload, ContentType=content_type)
    logger.info("Wrote s3://%s/%s (%d bytes)", bucket, key, len(payload))


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def collect(
    config: Config,
    run_time: datetime | None = None,
    s3_client: Any | None = None,
) -> dict[str, Any]:
    """Fetch trending videos and write JSON + CSV to S3.

    Nothing is written to S3 unless the API call succeeded and returned data.

    Returns:
        Summary with the record count and the S3 keys written.
    """
    run_time = run_time or datetime.now(timezone.utc)
    trending_date = run_time.strftime("%Y-%m-%d")

    items = fetch_trending(config.api_key, config.region_code, config.max_videos)
    if not items:
        raise YouTubeAPIError("API returned zero videos; nothing written to S3")

    records = [to_record(item, trending_date) for item in items]
    json_body, csv_body = build_json(records), build_csv(records)
    json_key, csv_key = build_s3_keys(config.prefix, run_time)

    client = s3_client or get_s3_client()
    upload_to_s3(client, config.bucket, json_key, json_body, JSON_CONTENT_TYPE)
    upload_to_s3(client, config.bucket, csv_key, csv_body, CSV_CONTENT_TYPE)

    return {
        "trending_date": trending_date,
        "records": len(records),
        "bucket": config.bucket,
        "json_key": json_key,
        "csv_key": csv_key,
    }


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """AWS Lambda entry point. Re-raises on failure so the run is marked failed."""
    try:
        result = collect(Config.from_env())
    except Exception:
        logger.exception("Collector run failed")
        raise
    logger.info("Run complete: %s", json.dumps(result))
    return {"statusCode": 200, "body": json.dumps(result)}
