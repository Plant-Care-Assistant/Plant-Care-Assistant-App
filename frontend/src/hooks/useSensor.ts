"use client";

import { useQuery } from "@tanstack/react-query";
import { sensorApi } from "@/lib/api/sensor";

const REFETCH_INTERVAL = 60_000; // 1 min — matches sensor write frequency

export function useSensorLatest() {
  return useQuery({
    queryKey: ["sensor", "latest"],
    queryFn: () => sensorApi.getLatest(),
    refetchInterval: REFETCH_INTERVAL,
  });
}

export function useSensorHistory(hours: number = 24) {
  return useQuery({
    queryKey: ["sensor", "history", hours],
    queryFn: () => sensorApi.getHistory(hours),
    refetchInterval: REFETCH_INTERVAL,
  });
}

export function useSensorStats(hours: number = 24) {
  return useQuery({
    queryKey: ["sensor", "stats", hours],
    queryFn: () => sensorApi.getStats(hours),
    refetchInterval: REFETCH_INTERVAL,
  });
}
