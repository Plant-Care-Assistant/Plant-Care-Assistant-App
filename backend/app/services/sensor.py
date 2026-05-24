from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from fastapi import Depends
from sqlalchemy import Numeric, func
from sqlalchemy import cast as sa_cast
from sqlmodel import select

from app.db import SessionDep
from app.models.base import SensorData


def _float(val: float | None) -> float | None:
    return float(val) if val is not None else None


class SensorService:
    def __init__(self, session: SessionDep) -> None:
        self.s = session

    def get_latest(self) -> SensorData | None:
        return self.s.exec(
            select(SensorData).order_by(SensorData.measured_at.desc()).limit(1),
        ).first()

    def get_history(self, hours: int = 24) -> list[dict[str, Any]]:
        """Return downsampled readings for the last `hours` hours.

        Returns:
            List of reading dicts, downsampled to at most 720 points.

        """
        since = datetime.now(UTC) - timedelta(hours=hours)
        rows = self.s.exec(
            select(SensorData)
            .where(SensorData.measured_at >= since)
            .order_by(SensorData.measured_at.asc()),
        ).all()

        if not rows:
            return []

        step = max(1, len(rows) // 720)
        return [
            {
                "measured_at": r.measured_at.isoformat(),
                "temperature": _float(r.temperature),
                "humidity": _float(r.humidity),
                "humidity_lvl": r.humidity_lvl,
                "light_lvl": r.light_lvl,
            }
            for r in rows[::step]
        ]

    def get_stats(self, hours: int = 24) -> dict[str, Any]:
        """Return min/max/avg aggregates for the last `hours` hours.

        Returns:
            Dict with temperature and humidity stats, plus latest reading info.

        """
        since = datetime.now(UTC) - timedelta(hours=hours)
        agg = self.s.exec(
            select(
                func.min(SensorData.temperature).label("temp_min"),
                func.max(SensorData.temperature).label("temp_max"),
                func.round(
                    sa_cast(func.avg(SensorData.temperature), Numeric(8, 4)), 2,
                ).label("temp_avg"),
                func.min(SensorData.humidity).label("hum_min"),
                func.max(SensorData.humidity).label("hum_max"),
                func.round(
                    sa_cast(func.avg(SensorData.humidity), Numeric(8, 4)), 2,
                ).label("hum_avg"),
                func.count(SensorData.id).label("count"),
            ).where(SensorData.measured_at >= since),
        ).one()

        latest = self.get_latest()
        return {
            "temperature": {
                "current": _float(latest.temperature) if latest else None,
                "min": _float(agg.temp_min),
                "max": _float(agg.temp_max),
                "avg": _float(agg.temp_avg),
            },
            "humidity": {
                "current": _float(latest.humidity) if latest else None,
                "min": _float(agg.hum_min),
                "max": _float(agg.hum_max),
                "avg": _float(agg.hum_avg),
            },
            "humidity_lvl": latest.humidity_lvl if latest else None,
            "light_lvl": latest.light_lvl if latest else None,
            "reading_count": agg.count,
            "period_hours": hours,
            "last_updated": latest.measured_at.isoformat() if latest else None,
        }


SensorServiceDep = Annotated[SensorService, Depends()]
