"use client";

import { useQuery } from "@tanstack/react-query";
import { sensorApi } from "@/lib/api/sensor";
import {
  isEmptyLatest,
  isEmptyStats,
  mockHistory,
  mockLatest,
  mockStats,
} from "@/lib/api/sensorMock";

const REFETCH_INTERVAL = 60_000; // 1 min — matches sensor write frequency

export function useSensorLatest() {
  return useQuery({
    queryKey: ["sensor", "latest"],
    queryFn: async () => {
      try {
        const data = await sensorApi.getLatest();
        return isEmptyLatest(data) ? mockLatest() : data;
      } catch {
        return mockLatest();
      }
    },
    refetchInterval: REFETCH_INTERVAL,
  });
}

export function useSensorHistory(hours: number = 24) {
  return useQuery({
    queryKey: ["sensor", "history", hours],
    queryFn: async () => {
      try {
        const data = await sensorApi.getHistory(hours);
        return data && data.length > 0 ? data : mockHistory(hours);
      } catch {
        return mockHistory(hours);
      }
    },
    refetchInterval: REFETCH_INTERVAL,
  });
}

export function useSensorStats(hours: number = 24) {
  return useQuery({
    queryKey: ["sensor", "stats", hours],
    queryFn: async () => {
      try {
        const data = await sensorApi.getStats(hours);
        return isEmptyStats(data) ? mockStats(hours) : data;
      } catch {
        return mockStats(hours);
      }
    },
    refetchInterval: REFETCH_INTERVAL,
  });
}
