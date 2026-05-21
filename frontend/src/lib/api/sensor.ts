import { apiClient } from "./client";
import type { SensorLatest, SensorReading, SensorStats } from "@/types/sensor";

export const sensorApi = {
  async getLatest(): Promise<SensorLatest> {
    const res = await apiClient.get<SensorLatest>("/sensor/latest");
    return res.data;
  },

  async getHistory(hours: number = 24): Promise<SensorReading[]> {
    const res = await apiClient.get<SensorReading[]>("/sensor/history", {
      params: { hours },
    });
    return res.data;
  },

  async getStats(hours: number = 24): Promise<SensorStats> {
    const res = await apiClient.get<SensorStats>("/sensor/stats", {
      params: { hours },
    });
    return res.data;
  },
};
