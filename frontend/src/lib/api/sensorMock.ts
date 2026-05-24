// Local preview mock for IoT sensor endpoints. Enabled via NEXT_PUBLIC_SENSOR_MOCK=true.
// Generates plausible temperature/humidity/light curves so charts render without a live Arduino.

import type {
  LevelValue,
  SensorLatest,
  SensorReading,
  SensorStats,
} from "@/types/sensor";

const MS_PER_HOUR = 60 * 60 * 1000;
const STEP_MS = 15 * 60 * 1000;

function levelFromHumidity(h: number): LevelValue {
  if (h < 55) return "low";
  if (h < 70) return "medium";
  return "high";
}

function levelFromLight(hourOfDay: number): LevelValue {
  // night → low, morning/evening → medium, midday → high
  if (hourOfDay < 7 || hourOfDay > 20) return "low";
  if (hourOfDay >= 10 && hourOfDay <= 16) return "high";
  return "medium";
}

function generateReadings(hours: number, endMs: number): SensorReading[] {
  const points = Math.max(2, Math.floor((hours * MS_PER_HOUR) / STEP_MS));
  const out: SensorReading[] = [];
  for (let i = 0; i < points; i++) {
    const t = endMs - (points - 1 - i) * STEP_MS;
    const d = new Date(t);
    const hourFrac = d.getHours() + d.getMinutes() / 60;
    // daily sinusoid: cooler at night, warmer at noon
    const temp = 21 + 3 * Math.sin(((hourFrac - 9) / 24) * 2 * Math.PI) + (Math.random() - 0.5) * 0.6;
    const hum = 62 + 8 * Math.cos(((hourFrac - 5) / 24) * 2 * Math.PI) + (Math.random() - 0.5) * 2;
    out.push({
      measured_at: d.toISOString(),
      temperature: Number(temp.toFixed(1)),
      humidity: Number(hum.toFixed(1)),
      humidity_lvl: levelFromHumidity(hum),
      light_lvl: levelFromLight(d.getHours()),
    });
  }
  return out;
}

export function mockLatest(): SensorLatest {
  const now = new Date();
  const hourFrac = now.getHours() + now.getMinutes() / 60;
  const temp = 21 + 3 * Math.sin(((hourFrac - 9) / 24) * 2 * Math.PI);
  const hum = 62 + 8 * Math.cos(((hourFrac - 5) / 24) * 2 * Math.PI);
  return {
    temperature: Number(temp.toFixed(1)),
    humidity: Number(hum.toFixed(1)),
    humidity_lvl: levelFromHumidity(hum),
    light_lvl: levelFromLight(now.getHours()),
    measured_at: now.toISOString(),
  };
}

export function mockHistory(hours: number): SensorReading[] {
  return generateReadings(hours, Date.now());
}

export function mockStats(hours: number): SensorStats {
  const readings = generateReadings(hours, Date.now());
  const temps = readings.map((r) => r.temperature).filter((v): v is number => v != null);
  const hums = readings.map((r) => r.humidity).filter((v): v is number => v != null);
  const last = readings[readings.length - 1];
  const avg = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
  return {
    temperature: {
      current: last.temperature,
      min: Number(Math.min(...temps).toFixed(1)),
      max: Number(Math.max(...temps).toFixed(1)),
      avg: Number(avg(temps).toFixed(1)),
    },
    humidity: {
      current: last.humidity,
      min: Number(Math.min(...hums).toFixed(1)),
      max: Number(Math.max(...hums).toFixed(1)),
      avg: Number(avg(hums).toFixed(1)),
    },
    humidity_lvl: last.humidity_lvl,
    light_lvl: last.light_lvl,
    reading_count: readings.length,
    period_hours: hours,
    last_updated: last.measured_at,
  };
}

export function isEmptyLatest(d: SensorLatest | null | undefined): boolean {
  return !d || (d.temperature == null && d.humidity == null && !d.measured_at);
}

export function isEmptyStats(d: SensorStats | null | undefined): boolean {
  return !d || !d.last_updated || d.reading_count === 0;
}
