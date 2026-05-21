'use client';

import { useState } from 'react';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
} from 'recharts';
import { useSensorHistory } from '@/hooks/useSensor';

const PERIOD_OPTIONS = [
  { label: '6h', hours: 6 },
  { label: '24h', hours: 24 },
  { label: '3d', hours: 72 },
  { label: '7d', hours: 168 },
];

function formatTick(iso: string, hours: number): string {
  const d = new Date(iso);
  if (hours <= 24) {
    return d.toLocaleTimeString('pl-PL', { hour: '2-digit', minute: '2-digit' });
  }
  return d.toLocaleDateString('pl-PL', { day: '2-digit', month: '2-digit', hour: '2-digit' });
}

interface SensorChartProps {
  darkMode: boolean;
}

export function SensorChart({ darkMode }: SensorChartProps) {
  const [hours, setHours] = useState(24);
  const { data, isLoading } = useSensorHistory(hours);

  const chartData = (data ?? []).map((r) => ({
    time: r.measured_at,
    temp: r.temperature,
    hum: r.humidity,
  }));

  const gridColor = darkMode ? '#374151' : '#e5e7eb';
  const textColor = darkMode ? '#9ca3af' : '#6b7280';
  const bgTooltip = darkMode ? '#1f2937' : '#ffffff';
  const borderTooltip = darkMode ? '#374151' : '#e5e7eb';

  return (
    <div className={`rounded-2xl p-4 border ${
      darkMode ? 'bg-neutral-900 border-neutral-800' : 'bg-white border-neutral-200'
    }`}>
      {/* Header + period selector */}
      <div className="flex items-center justify-between mb-4">
        <h3 className={`font-semibold text-sm ${darkMode ? 'text-white' : 'text-neutral-900'}`}>
          Historia czujnika
        </h3>
        <div className="flex gap-1">
          {PERIOD_OPTIONS.map((opt) => (
            <button
              key={opt.hours}
              onClick={() => setHours(opt.hours)}
              className={`px-2.5 py-1 rounded-lg text-xs font-medium transition-colors ${
                hours === opt.hours
                  ? 'bg-secondary text-white'
                  : darkMode
                    ? 'bg-neutral-800 text-neutral-400 hover:bg-neutral-700'
                    : 'bg-neutral-100 text-neutral-600 hover:bg-neutral-200'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {isLoading && (
        <div className={`h-52 rounded-xl animate-pulse ${darkMode ? 'bg-neutral-800' : 'bg-neutral-100'}`} />
      )}

      {!isLoading && chartData.length === 0 && (
        <p className={`text-sm text-center py-10 ${darkMode ? 'text-neutral-500' : 'text-neutral-400'}`}>
          Brak danych dla wybranego okresu
        </p>
      )}

      {!isLoading && chartData.length > 0 && (
        <ResponsiveContainer width="100%" height={220}>
          <LineChart data={chartData} margin={{ top: 4, right: 4, left: -16, bottom: 0 }}>
            <CartesianGrid strokeDasharray="3 3" stroke={gridColor} />
            <XAxis
              dataKey="time"
              tickFormatter={(v) => formatTick(v, hours)}
              tick={{ fontSize: 10, fill: textColor }}
              interval="preserveStartEnd"
            />
            <YAxis
              yAxisId="temp"
              domain={['auto', 'auto']}
              tick={{ fontSize: 10, fill: textColor }}
              unit="°"
            />
            <YAxis
              yAxisId="hum"
              orientation="right"
              domain={[0, 100]}
              tick={{ fontSize: 10, fill: textColor }}
              unit="%"
            />
            <Tooltip
              contentStyle={{
                background: bgTooltip,
                border: `1px solid ${borderTooltip}`,
                borderRadius: 8,
                fontSize: 12,
              }}
              labelFormatter={(v) => formatTick(v, hours)}
              formatter={(value: number, name: string) =>
                name === 'temp'
                  ? [`${value?.toFixed(1)}°C`, 'Temperatura']
                  : [`${value?.toFixed(1)}%`, 'Wilgotność']
              }
            />
            <Legend
              formatter={(value) => (value === 'temp' ? 'Temperatura' : 'Wilgotność')}
              wrapperStyle={{ fontSize: 12, color: textColor }}
            />
            <Line
              yAxisId="temp"
              type="monotone"
              dataKey="temp"
              stroke="#f97316"
              dot={false}
              strokeWidth={1.5}
            />
            <Line
              yAxisId="hum"
              type="monotone"
              dataKey="hum"
              stroke="#3b82f6"
              dot={false}
              strokeWidth={1.5}
            />
          </LineChart>
        </ResponsiveContainer>
      )}
    </div>
  );
}
