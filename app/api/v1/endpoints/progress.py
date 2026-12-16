"""Admin progress report for the answer-generation pipeline.

Read-only operational view: how much of the bank is answered, today's request usage
per category against the configured cap, whether the deadline is at risk, and
the most recent permanently failed jobs.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from datetime import UTC, datetime, timedelta
from typing import Annotated

import httpx
from fastapi import APIRouter, Query

from app.api.dependencies import AdminOnly, Db, SettingsDep
from app.core.config import Settings
from app.core.logging import NPT
from app.db.schema import (
    JOB_STATUS_PENDING,
    JOB_STATUS_PROCESSING,
    PLAN_DOC_ID,
    QUESTION_STATUS_ANSWERED,
    QUESTION_STATUS_FAILED,
    QUESTION_TYPE_LONG,
    QUESTION_TYPE_SHORT,
)
from app.worker.scheduler import category_limits, compute_day_plan, days_remaining

router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[AdminOnly])

_CATEGORIES = (QUESTION_TYPE_SHORT, QUESTION_TYPE_LONG)


def _count_by(rows: list[dict], category: str, status: str | None = None) -> int:
    return sum(
        int(r["n"])
        for r in rows
        if r["question_type"] == category and (status is None or r["status"] == status)
    )


def _category_report(
    snapshot: dict,
    settings: Settings,
    category: str,
    day: str,
    now: datetime,
    deadline: datetime | None,
) -> dict:
    limits = category_limits(settings)[category]
    q_rows = snapshot["questions"]
    j_rows = snapshot["jobs"]

    total = _count_by(q_rows, category)
    answered = _count_by(q_rows, category, QUESTION_STATUS_ANSWERED)
    failed = _count_by(q_rows, category, QUESTION_STATUS_FAILED)
    pending = _count_by(j_rows, category, JOB_STATUS_PENDING)
    processing = _count_by(j_rows, category, JOB_STATUS_PROCESSING)
    counter = snapshot["counters"].get(category) or {}

    queued = pending + processing
    if deadline is None:
        deadline_block = {
            "days_left": None,
            "projected_days": None,
            "at_risk": None,
        }
    else:
        plan = compute_day_plan(
            category=category,
            remaining=queued,
            done_today=0,
            days_left=days_remaining(deadline, now),
            daily_cap=limits.requests_per_day,
        )
        deadline_block = {
            "days_left": plan.days_left,
            "projected_days": plan.projected_days,
            "at_risk": plan.at_risk,
        }

    return {
        "model": limits.model,
        "questions": {
            "total": total,
            "answered": answered,
            "failed": failed,
        },
        "queue": {
            "pending": pending,
            "processing": processing,
        },
        "today": {
            "date": day,
            "requests": int(counter.get("requests", 0)),
            "succeeded": int(counter.get("succeeded", 0)),
            "failed": int(counter.get("failed", 0)),
            "prompt_tokens": int(counter.get("prompt_tokens", 0)),
            "candidate_tokens": int(counter.get("candidate_tokens", 0)),
            "requests_per_minute": limits.requests_per_minute,
            "daily_cap": limits.requests_per_day,
        },
        "deadline": deadline_block,
    }


@router.get("/progress")
async def generation_progress(
    db: Db,
    settings: SettingsDep,
    failed_limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> dict:
    """Generation progress, per-category daily usage, and recent failed jobs."""
    now = datetime.now(UTC)
    day = now.strftime("%Y-%m-%d")
    plan = await db.get_plan(PLAN_DOC_ID)
    deadline = plan.get("deadline_at") if plan else None
    snapshot = await db.get_progress_snapshot(day)
    failed_jobs = await db.get_failed_jobs(failed_limit)

    categories = {
        category: _category_report(snapshot, settings, category, day, now, deadline)
        for category in _CATEGORIES
    }

    answered = sum(report["questions"]["answered"] for report in categories.values())
    failed = sum(report["questions"]["failed"] for report in categories.values())
    total = sum(report["questions"]["total"] for report in categories.values())
    pending = sum(report["queue"]["pending"] for report in categories.values())
    processing = sum(report["queue"]["processing"] for report in categories.values())

    at_risks = [
        report["deadline"]["at_risk"]
        for report in categories.values()
        if report["deadline"]["at_risk"] is not None
    ]

    return {
        "generated_at": now,
        "deadline": {
            "started_at": plan.get("started_at") if plan else None,
            "deadline_at": deadline,
            "configured_days": settings.answer_deadline_days,
            "days_left": days_remaining(deadline, now) if deadline else None,
            "at_risk": any(at_risks) if at_risks else None,
        },
        "totals": {
            "total_questions": total,
            "answered": answered,
            "failed": failed,
            "pending": pending,
            "processing": processing,
            "percent_complete": round(answered / total * 100, 2) if total else 0.0,
            "answers_stored": int(snapshot.get("answers_stored", 0)),
        },
        "categories": categories,
        "failed_jobs": failed_jobs,
    }


_AGY_CACHE: dict = {"fetched_at": 0.0, "data": None, "task": None}
_AGY_CACHE_TTL_S = 120.0


def _parse_iso(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        return datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None


def _fmt_short_npt(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(NPT).strftime("%b %d %H:%M")


async def _refresh_agy_cache(settings: Settings) -> None:
    try:
        env = os.environ.copy()
        if settings.agy_profile_home:
            env["HOME"] = settings.agy_profile_home
            env["USERPROFILE"] = settings.agy_profile_home
        proc = await asyncio.create_subprocess_exec(
            settings.agy_bin_path,
            "usage",
            "--json",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
        )
        stdout, _stderr = await asyncio.wait_for(proc.communicate(), timeout=20.0)
        payload = json.loads(stdout.decode("utf-8", errors="replace"))
        groups = (payload.get("command") or {}).get("data", {}).get("groups", [])
        weekly_pct = None
        five_hr_pct = None
        weekly_reset = None
        five_hr_reset = None
        for g in groups:
            for b in g.get("buckets", []):
                bid = b.get("id", "")
                frac = b.get("remaining_fraction")
                pct = round(float(frac) * 100) if frac is not None else None
                reset_dt = _parse_iso(b.get("reset_time"))
                if bid == "gemini-weekly" or b.get("window") == "weekly":
                    weekly_pct = pct
                    weekly_reset = reset_dt
                elif "five" in bid or "5" in bid or b.get("window") in ("5h", "five_hour"):
                    five_hr_pct = pct
                    five_hr_reset = reset_dt
        _AGY_CACHE["data"] = {
            "weekly_pct": weekly_pct,
            "five_hr_pct": five_hr_pct,
            "weekly_reset": weekly_reset,
            "five_hr_reset": five_hr_reset,
        }
        _AGY_CACHE["fetched_at"] = time.monotonic()
    except Exception:
        _AGY_CACHE["fetched_at"] = time.monotonic() - (_AGY_CACHE_TTL_S - 30.0)


def _get_agy_quota_cached(settings: Settings) -> dict | None:
    if not settings.agy_profile_home:
        return None
    now_mono = time.monotonic()
    task = _AGY_CACHE.get("task")
    stale = now_mono - float(_AGY_CACHE.get("fetched_at", 0.0)) > _AGY_CACHE_TTL_S
    if stale and (task is None or task.done()):
        _AGY_CACHE["task"] = asyncio.create_task(_refresh_agy_cache(settings))
    return _AGY_CACHE.get("data")


@router.get("/widget")
async def widget_summary(db: Db, settings: SettingsDep) -> dict:
    """Compact status payload for Homepage dashboard customapi widget."""
    now = datetime.now(UTC)
    snap = await db.get_widget_snapshot()
    c = snap["counts"]
    total = int(c.get("total") or 0)
    answered = int(c.get("answered") or 0)
    queued = int(c.get("queued") or 0)
    failed = int(c.get("failed") or 0)
    short_total = int(c.get("short_total") or 0)
    short_answered = int(c.get("short_answered") or 0)
    long_total = int(c.get("long_total") or 0)
    long_answered = int(c.get("long_answered") or 0)
    pct = round((answered / total) * 100, 1) if total else 0.0

    worker = snap.get("worker")
    last_seen = worker.get("last_seen_at") if worker else None
    worker_alive = bool(last_seen and (now - last_seen).total_seconds() <= 120)

    latest_ans = snap.get("latest_answer_at")
    err_info = snap.get("latest_pending_error")
    err_text = (err_info.get("last_error") or "").lower() if err_info else ""
    err_at = err_info.get("updated_at") if err_info else None
    recent_rate_limit = bool(
        err_info
        and ("rate limit" in err_text or "quota" in err_text)
        and (latest_ans is None or (err_at and err_at > latest_ans))
    )

    agy = _get_agy_quota_cached(settings)
    weekly_pct = agy.get("weekly_pct") if agy else None
    five_hr_pct = agy.get("five_hr_pct") if agy else None
    weekly_reset = agy.get("weekly_reset") if agy else None
    five_hr_reset = agy.get("five_hr_reset") if agy else None

    if not worker_alive:
        status_text = "Stopped"
    elif (
        (weekly_pct is not None and weekly_pct <= 0)
        or (five_hr_pct is not None and five_hr_pct <= 0)
        or recent_rate_limit
    ):
        status_text = "Paused (Quota)"
    elif queued == 0:
        status_text = "Completed"
    else:
        status_text = "Running"

    if five_hr_pct is not None and five_hr_pct <= 0 and five_hr_reset is not None:
        reset_display = f"5h reset {_fmt_short_npt(five_hr_reset)}"
    elif weekly_pct is not None and weekly_pct <= 0 and weekly_reset is not None:
        reset_display = f"Reset {_fmt_short_npt(weekly_reset)}"
    elif weekly_pct is not None and five_hr_pct is not None:
        reset_display = f"W:{weekly_pct}% · 5h:{five_hr_pct}%"
    elif weekly_pct is not None:
        reset_display = f"Weekly: {weekly_pct}%"
    elif status_text == "Paused (Quota)":
        reset_display = "Probing 30m"
    else:
        reset_display = "Active"

    return {
        "solved_display": f"{answered}/{total} ({pct}%)",
        "breakdown_display": f"{short_answered}/{short_total}S · {long_answered}/{long_total}L",
        "worker_status": status_text,
        "reset_display": reset_display,
        "answered": answered,
        "total": total,
        "remaining": queued,
        "failed": failed,
        "percent_complete": pct,
        "weekly_remaining_pct": weekly_pct,
        "five_hour_remaining_pct": five_hr_pct,
        "weekly_reset_npt": _fmt_short_npt(weekly_reset),
        "five_hour_reset_npt": _fmt_short_npt(five_hr_reset),
    }


_CF_CACHE: dict = {"fetched_at": 0.0, "data": None}
_CF_CACHE_TTL_S = 300.0
_CF_LOCK: asyncio.Lock | None = None
_CF_GRAPHQL_URL = "https://api.cloudflare.com/client/v4/graphql"
_CF_ANALYTICS_QUERY = """
query(
  $zoneTag: string!,
  $today: Date!,
  $since7dTs: Time!,
  $since24h: Time!,
  $until24h: Time!,
  $host: string!
) {
  viewer {
    zones(filter: { zoneTag: $zoneTag }) {
      today: httpRequests1dGroups(limit: 1, filter: { date_geq: $today, date_leq: $today }) {
        sum { requests pageViews bytes }
        uniq { uniques }
      }
      host7d: httpRequestsAdaptiveGroups(
        limit: 1,
        filter: { datetime_geq: $since7dTs, datetime_leq: $until24h, clientRequestHTTPHost: $host }
      ) {
        count
        sum { edgeResponseBytes }
      }
      hostHtml7d: httpRequestsAdaptiveGroups(
        limit: 1,
        filter: {
          datetime_geq: $since7dTs,
          datetime_leq: $until24h,
          clientRequestHTTPHost: $host,
          edgeResponseContentTypeName: "html",
          edgeResponseStatus: 200
        }
      ) {
        count
      }
      hostIps7d: httpRequestsAdaptiveGroups(
        limit: 5000,
        filter: { datetime_geq: $since7dTs, datetime_leq: $until24h, clientRequestHTTPHost: $host }
      ) {
        dimensions { clientIP }
      }
      zone24h: httpRequestsAdaptiveGroups(
        limit: 1,
        filter: { datetime_geq: $since24h, datetime_leq: $until24h }
      ) {
        count
        sum { edgeResponseBytes }
      }
      byHost24h: httpRequestsAdaptiveGroups(
        limit: 10,
        filter: { datetime_geq: $since24h, datetime_leq: $until24h },
        orderBy: [count_DESC]
      ) {
        count
        dimensions { clientRequestHTTPHost }
        sum { edgeResponseBytes }
      }
      host24h: httpRequestsAdaptiveGroups(
        limit: 1,
        filter: {
          datetime_geq: $since24h,
          datetime_leq: $until24h,
          clientRequestHTTPHost: $host
        }
      ) {
        count
        sum { edgeResponseBytes }
      }
      host5xx24h: httpRequestsAdaptiveGroups(
        limit: 1,
        filter: {
          datetime_geq: $since24h,
          datetime_leq: $until24h,
          clientRequestHTTPHost: $host,
          edgeResponseStatus_geq: 500
        }
      ) {
        count
      }
    }
  }
}
"""


def _fmt_bytes(num_bytes: int) -> str:
    value = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1000.0 or unit == "GB":
            return f"{int(value)} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1000.0
    return f"{value:.1f} GB"


async def _get_cf_analytics_cached(settings: Settings) -> dict | None:
    global _CF_LOCK
    if not settings.cloudflare_api_token or not settings.cloudflare_zone_id:
        return None
    if _CF_LOCK is None:
        _CF_LOCK = asyncio.Lock()

    now_mono = time.monotonic()
    if (
        _CF_CACHE["data"] is not None
        and now_mono - float(_CF_CACHE["fetched_at"]) <= _CF_CACHE_TTL_S
    ):
        return _CF_CACHE["data"]

    async with _CF_LOCK:
        now_mono = time.monotonic()
        if (
            _CF_CACHE["data"] is not None
            and now_mono - float(_CF_CACHE["fetched_at"]) <= _CF_CACHE_TTL_S
        ):
            return _CF_CACHE["data"]

        now_utc = datetime.now(UTC)
        variables = {
            "zoneTag": settings.cloudflare_zone_id,
            "today": now_utc.strftime("%Y-%m-%d"),
            "since7dTs": (now_utc - timedelta(days=6)).strftime("%Y-%m-%dT00:00:00Z"),
            "since24h": (now_utc - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "until24h": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "host": settings.cloudflare_analytics_host,
        }
        headers = {
            "Authorization": f"Bearer {settings.cloudflare_api_token.get_secret_value()}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(
                    _CF_GRAPHQL_URL,
                    json={"query": _CF_ANALYTICS_QUERY, "variables": variables},
                    headers=headers,
                )
                resp.raise_for_status()
                body = resp.json()
            zones = ((body.get("data") or {}).get("viewer") or {}).get("zones") or []
            if not zones or body.get("errors"):
                return _CF_CACHE["data"]
            z = zones[0]
            today_row = (z.get("today") or [{}])[0]
            host7d_row = (z.get("host7d") or [{}])[0]
            host_html7d_row = (z.get("hostHtml7d") or [{}])[0]
            host_ips7d = z.get("hostIps7d") or []
            zone_row = (z.get("zone24h") or [{}])[0]
            host_row = (z.get("host24h") or [{}])[0]
            err_row = (z.get("host5xx24h") or [{}])[0]

            today_sum = today_row.get("sum") or {}
            today_uniq = today_row.get("uniq") or {}
            top_hosts = []
            for idx, row in enumerate((z.get("byHost24h") or [])[:3], start=1):
                hostname = str((row.get("dimensions") or {}).get("clientRequestHTTPHost") or "")
                reqs = int(row.get("count") or 0)
                resp_bytes = int((row.get("sum") or {}).get("edgeResponseBytes") or 0)
                if not hostname:
                    continue
                top_hosts.append(
                    {
                        "rank": idx,
                        "label": f"{idx}. {hostname}",
                        "host": hostname,
                        "requests": reqs,
                        "bytes": resp_bytes,
                        "summary": f"{reqs:,} req · {_fmt_bytes(resp_bytes)}",
                    }
                )
            data = {
                "top_hosts": top_hosts,
                "host_requests_24h": int(host_row.get("count") or 0),
                "host_bytes_24h": int((host_row.get("sum") or {}).get("edgeResponseBytes") or 0),
                "host_5xx_24h": int(err_row.get("count") or 0),
                "zone_requests_24h": int(zone_row.get("count") or 0),
                "zone_bytes_24h": int((zone_row.get("sum") or {}).get("edgeResponseBytes") or 0),
                "today_requests": int(today_sum.get("requests") or 0),
                "today_page_views": int(today_sum.get("pageViews") or 0),
                "today_bytes": int(today_sum.get("bytes") or 0),
                "today_uniques": int(today_uniq.get("uniques") or 0),
                "uniques_7d": len(host_ips7d),
                "requests_7d": int(host7d_row.get("count") or 0),
                "views_7d": int(host_html7d_row.get("count") or 0),
                "bytes_7d": int((host7d_row.get("sum") or {}).get("edgeResponseBytes") or 0),
            }
            _CF_CACHE["data"] = data
            _CF_CACHE["fetched_at"] = time.monotonic()
            return data
        except Exception:
            return _CF_CACHE["data"]


@router.get("/cf-analytics")
async def cloudflare_analytics_summary(settings: SettingsDep) -> dict:
    """Compact Cloudflare GraphQL analytics summary for Homepage widget."""
    data = await _get_cf_analytics_cached(settings)
    if data is None:
        return {
            "top_hosts": [],
            "loksewa_display": "Unavailable",
            "zone_display": "Unavailable",
            "visitors_display": "Unavailable",
            "errors_display": "Unavailable",
            "uniques_7d_display": "Unavailable",
            "requests_7d_display": "Unavailable",
            "views_7d_display": "Unavailable",
            "bandwidth_7d_display": "Unavailable",
        }
    return {
        "loksewa_display": f"{data['host_requests_24h']:,} ({_fmt_bytes(data['host_bytes_24h'])})",
        "zone_display": f"{data['zone_requests_24h']:,} ({_fmt_bytes(data['zone_bytes_24h'])})",
        "visitors_display": f"{data['today_uniques']:,} uniq · {data['today_page_views']:,} pv",
        "errors_display": f"{data['host_5xx_24h']:,} (5xx)",
        "uniques_7d_display": f"{data['uniques_7d']:,}",
        "requests_7d_display": f"{data['requests_7d']:,}",
        "views_7d_display": f"{data['views_7d']:,}",
        "bandwidth_7d_display": _fmt_bytes(data["bytes_7d"]),
        **data,
    }
