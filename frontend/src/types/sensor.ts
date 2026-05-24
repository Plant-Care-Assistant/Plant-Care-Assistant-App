export type LevelValue = "low" | "medium" | "high";

export interface SensorLatest {
  temperature: number | null;
  humidity: number | null;
  humidity_lvl: LevelValue | null;
  light_lvl: LevelValue | null;
  measured_at: string;
}

export interface SensorReading {
  measured_at: string;
  temperature: number | null;
  humidity: number | null;
  humidity_lvl: LevelValue | null;
  light_lvl: LevelValue | null;
}

export interface SensorMetric {
  current: number | null;
  min: number | null;
  max: number | null;
  avg: number | null;
}

export interface SensorStats {
  temperature: SensorMetric;
  humidity: SensorMetric;
  humidity_lvl: LevelValue | null;
  light_lvl: LevelValue | null;
  reading_count: number;
  period_hours: number;
  last_updated: string | null;
}
