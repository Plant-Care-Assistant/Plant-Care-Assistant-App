from typing import Annotated, Any

from fastapi import APIRouter, Query

from app.services.sensor import SensorServiceDep

router = APIRouter(prefix="/sensor", tags=["sensor"])

HoursDep = Annotated[int, Query(gt=0, le=168)]  # max 7 days


@router.get("/latest")
def get_sensor_latest(service: SensorServiceDep) -> dict[str, Any]:
    """Return the most recent sensor reading.

    Returns:
        Dict with temperature, humidity, levels and timestamp, or empty dict.

    """
    row = service.get_latest()
    if row is None:
        return {}
    return {
        "temperature": float(row.temperature) if row.temperature is not None else None,
        "humidity": float(row.humidity) if row.humidity is not None else None,
        "humidity_lvl": row.humidity_lvl,
        "light_lvl": row.light_lvl,
        "measured_at": row.measured_at.isoformat(),
    }


@router.get("/history")
def get_sensor_history(
    service: SensorServiceDep,
    hours: HoursDep = 24,
) -> list[dict[str, Any]]:
    """Return downsampled readings for the past hours (max 168 = 7 days).

    Returns:
        List of reading dicts ordered by time ascending.

    """
    return service.get_history(hours)


@router.get("/stats")
def get_sensor_stats(
    service: SensorServiceDep,
    hours: HoursDep = 24,
) -> dict[str, Any]:
    """Return min/max/avg stats for the past hours.

    Returns:
        Dict with temperature and humidity stats and latest reading info.

    """
    return service.get_stats(hours)
