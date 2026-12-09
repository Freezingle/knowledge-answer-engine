from datetime import UTC, datetime

from app.core.logging import format_npt
from app.worker.scheduler import next_quota_reset


def test_log_times_are_rendered_in_npt():
    # 08:00 UTC is 13:45 in Nepal (UTC+05:45), no DST.
    assert format_npt(datetime(2026, 12, 9, 8, 0, tzinfo=UTC)) == "2026-12-09 13:45 NPT"


def test_quota_reset_reads_as_early_afternoon_npt():
    reset = next_quota_reset(datetime(2026, 12, 9, 9, 0, tzinfo=UTC))

    assert format_npt(reset) == "2026-12-10 13:45 NPT"
