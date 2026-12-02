import re
from datetime import date, datetime
from zoneinfo import ZoneInfo


def parse_iso_date(value: str) -> date:
    if not isinstance(value, str) or re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", value) is None:
        raise ValueError("날짜는 YYYY-MM-DD 형식이어야 합니다.")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("달력에 존재하는 날짜를 입력해 주세요.") from exc


def days_until(deadline: str, *, today: date | None = None) -> dict:
    """Calculate the signed difference between Korean calendar dates."""
    deadline_date = parse_iso_date(deadline)
    if today is None:
        today = datetime.now(ZoneInfo("Asia/Seoul")).date()
    days = (deadline_date - today).days
    if days == 0:
        status = "today"
    elif days > 0:
        status = "future"
    else:
        status = "past"
    return {"deadline": deadline, "today": today.isoformat(), "days": days, "status": status}
