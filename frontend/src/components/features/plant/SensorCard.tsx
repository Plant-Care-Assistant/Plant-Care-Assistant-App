'use client';

import { Thermometer, Droplets, Sun, Wifi, WifiOff } from 'lucide-react';
import { useSensorStats } from '@/hooks/useSensor';
import type { LevelValue } from '@/types/sensor';

const LEVEL_LABEL: Record<LevelValue, string> = {
  low: 'Niski',
  medium: 'Średni',
  high: 'Wysoki',
};

const LEVEL_COLOR: Record<LevelValue, string> = {
  low: 'text-blue-500',
  medium: 'text-yellow-500',
  high: 'text-red-500',
};

function MetricTile({
  icon,
  label,
  value,
  unit,
  sub,
  darkMode,
}: {
  icon: React.ReactNode;
  label: string;
  value: string;
  unit?: string;
  sub?: string;
  darkMode: boolean;
}) {
  return (
    <div className={`flex flex-col gap-1 rounded-xl p-3 ${
      darkMode ? 'bg-neutral-800' : 'bg-neutral-100'
    }`}>
      <div className={`flex items-center gap-1.5 text-xs font-medium ${
        darkMode ? 'text-neutral-400' : 'text-neutral-500'
      }`}>
        {icon}
        {label}
      </div>
      <div className="flex items-baseline gap-1">
        <span className={`text-2xl font-bold ${darkMode ? 'text-white' : 'text-neutral-900'}`}>
          {value}
        </span>
        {unit && (
          <span className={`text-sm ${darkMode ? 'text-neutral-400' : 'text-neutral-500'}`}>
            {unit}
          </span>
        )}
      </div>
      {sub && (
        <span className={`text-xs ${darkMode ? 'text-neutral-500' : 'text-neutral-400'}`}>
          {sub}
        </span>
      )}
    </div>
  );
}

interface SensorCardProps {
  darkMode: boolean;
  hours?: number;
}

export function SensorCard({ darkMode, hours = 24 }: SensorCardProps) {
  const { data: stats, isLoading, isError } = useSensorStats(hours);

  const lastUpdated = stats?.last_updated
    ? new Date(stats.last_updated).toLocaleTimeString('pl-PL', {
        hour: '2-digit',
        minute: '2-digit',
      })
    : null;

  const isStale = stats?.last_updated
    ? Date.now() - new Date(stats.last_updated).getTime() > 5 * 60 * 1000
    : true;

  return (
    <div className={`rounded-2xl p-4 border ${
      darkMode ? 'bg-neutral-900 border-neutral-800' : 'bg-white border-neutral-200'
    }`}>
      {/* Header */}
      <div className="flex items-center justify-between mb-3">
        <div>
          <h3 className={`font-semibold text-sm ${darkMode ? 'text-white' : 'text-neutral-900'}`}>
            Czujnik Arduino
          </h3>
          <p className={`text-xs mt-0.5 ${darkMode ? 'text-neutral-500' : 'text-neutral-400'}`}>
            Warunki otoczenia — ostatnie {hours}h
          </p>
        </div>
        <div className="flex items-center gap-1.5">
          {isStale
            ? <WifiOff className="h-4 w-4 text-red-400" />
            : <Wifi className="h-4 w-4 text-green-400" />
          }
          {lastUpdated && (
            <span className={`text-xs ${darkMode ? 'text-neutral-500' : 'text-neutral-400'}`}>
              {lastUpdated}
            </span>
          )}
        </div>
      </div>

      {isLoading && (
        <div className="grid grid-cols-2 gap-2">
          {[0, 1, 2, 3].map(i => (
            <div key={i} className={`h-20 rounded-xl animate-pulse ${
              darkMode ? 'bg-neutral-800' : 'bg-neutral-100'
            }`} />
          ))}
        </div>
      )}

      {isError && (
        <p className={`text-sm text-center py-4 ${darkMode ? 'text-neutral-500' : 'text-neutral-400'}`}>
          Brak danych z czujnika
        </p>
      )}

      {stats && !isLoading && (
        <div className="grid grid-cols-2 gap-2">
          <MetricTile
            darkMode={darkMode}
            icon={<Thermometer className="h-3.5 w-3.5" />}
            label="Temperatura"
            value={stats.temperature.current?.toFixed(1) ?? '—'}
            unit="°C"
            sub={`min ${stats.temperature.min?.toFixed(1) ?? '—'} / max ${stats.temperature.max?.toFixed(1) ?? '—'}`}
          />
          <MetricTile
            darkMode={darkMode}
            icon={<Droplets className="h-3.5 w-3.5" />}
            label="Wilgotność gleby"
            value={stats.humidity.current?.toFixed(1) ?? '—'}
            unit="%"
            sub={`min ${stats.humidity.min?.toFixed(1) ?? '—'} / max ${stats.humidity.max?.toFixed(1) ?? '—'}`}
          />
          <MetricTile
            darkMode={darkMode}
            icon={<Droplets className="h-3.5 w-3.5" />}
            label="Poziom wilg."
            value={stats.humidity_lvl ? LEVEL_LABEL[stats.humidity_lvl] : '—'}
            sub={`średnia ${stats.humidity.avg?.toFixed(1) ?? '—'}%`}
          />
          <MetricTile
            darkMode={darkMode}
            icon={<Sun className="h-3.5 w-3.5" />}
            label="Nasłonecznienie"
            value={stats.light_lvl ? LEVEL_LABEL[stats.light_lvl] : '—'}
            sub={`${stats.reading_count} odczytów`}
          />
        </div>
      )}
    </div>
  );
}
