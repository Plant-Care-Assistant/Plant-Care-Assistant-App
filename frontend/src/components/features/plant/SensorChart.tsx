'use client';

import { useState } from 'react';
import {
  AreaChart,
  Area,
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ReferenceLine,
} from 'recharts';
import { useSensorHistory } from '@/hooks/useSensor';
import type { LevelValue } from '@/types/sensor';

const PERIOD_OPTIONS = [
  { label: '6h', hours: 6 },
  { label: '24h', hours: 24 },
  { label: '3d', hours: 72 },
  { label: '7d', hours: 168 },
];

// Project palette (globals.css): accent2 / accent / nature
const COLOR_TEMP = '#EC8BAE';
const COLOR_HUM = '#87CEEB';
const COLOR_LIGHT = '#9ACD32';

const LEVEL_NUM: Record<LevelValue, number> = { low: 1, medium: 2, high: 3 };
const LEVEL_LABEL: Record<number, string> = { 1: 'Niski', 2: 'Średni', 3: 'Wysoki' };

function formatTick(iso: string, hours: number): string {
  const d = new Date(iso);
  if (hours <= 24) return d.toLocaleTimeString('pl-PL', { hour: '2-digit', minute: '2-digit' });
  return d.toLocaleDateString('pl-PL', { day: '2-digit', month: '2-digit', hour: '2-digit' });
}

// Stepped area gradient — fill color changes by value
function humGradient(id: string) {
  return (
    <defs>
      <linearGradient id={id} x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stopColor={COLOR_HUM} stopOpacity={0.6} />
        <stop offset="100%" stopColor={COLOR_HUM} stopOpacity={0.05} />
      </linearGradient>
    </defs>
  );
}

function lightGradient(id: string) {
  return (
    <defs>
      <linearGradient id={id} x1="0" y1="0" x2="0" y2="1">
        <stop offset="0%" stopColor={COLOR_LIGHT} stopOpacity={0.7} />
        <stop offset="100%" stopColor={COLOR_LIGHT} stopOpacity={0.05} />
      </linearGradient>
    </defs>
  );
}

interface TooltipPayload {
  value: number;
  name: string;
}

function LevelTooltip({
  active, payload, label, hours, type, darkMode,
}: {
  active?: boolean;
  payload?: TooltipPayload[];
  label?: string;
  hours: number;
  type: 'humidity' | 'light';
  darkMode?: boolean;
}) {
  if (!active || !payload?.length || !label) return null;
  const val = payload[0]?.value;
  const levelStr = val ? LEVEL_LABEL[Math.round(val)] : '—';
  const color = type === 'humidity' ? COLOR_HUM : COLOR_LIGHT;
  return (
    <div className={`rounded-lg border px-3 py-2 shadow-md text-xs ${
      darkMode ? 'bg-neutral-800 border-neutral-700' : 'bg-white border-neutral-200'
    }`}>
      <p className={`mb-1 ${darkMode ? 'text-neutral-400' : 'text-neutral-500'}`}>{formatTick(label, hours)}</p>
      <p style={{ color }} className="font-semibold">{levelStr}</p>
    </div>
  );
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
    humLvl: r.humidity_lvl ? LEVEL_NUM[r.humidity_lvl] : null,
    lightLvl: r.light_lvl ? LEVEL_NUM[r.light_lvl] : null,
  }));

  const grid = darkMode ? '#374151' : '#e5e7eb';
  const text = darkMode ? '#9ca3af' : '#6b7280';
  const tooltipBg = darkMode ? '#1f2937' : '#ffffff';
  const tooltipBorder = darkMode ? '#374151' : '#e5e7eb';

  const skeleton = (
    <div className={`h-40 rounded-xl animate-pulse ${darkMode ? 'bg-neutral-800' : 'bg-neutral-100'}`} />
  );

  const empty = (
    <p className={`text-sm text-center py-8 ${darkMode ? 'text-neutral-500' : 'text-neutral-400'}`}>
      Brak danych dla wybranego okresu
    </p>
  );

  return (
    <div className={`rounded-2xl p-4 border space-y-5 ${
      darkMode ? 'bg-neutral-900 border-neutral-800' : 'bg-white border-neutral-200'
    }`}>
      {/* Header + period picker */}
      <div className="flex items-center justify-between">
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

      {/* 1. Temperatura + Wilgotność powietrza (continuous) */}
      <div>
        <p className={`text-xs font-medium mb-2 ${darkMode ? 'text-neutral-400' : 'text-neutral-500'}`}>
          Temperatura & Wilgotność powietrza
        </p>
        {isLoading ? skeleton : chartData.length === 0 ? empty : (
          <ResponsiveContainer width="100%" height={200}>
            <LineChart data={chartData} margin={{ top: 4, right: 4, left: -16, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={grid} />
              <XAxis dataKey="time" tickFormatter={(v) => formatTick(v, hours)}
                tick={{ fontSize: 10, fill: text }} interval="preserveStartEnd" />
              <YAxis yAxisId="temp" domain={['auto', 'auto']}
                tick={{ fontSize: 10, fill: text }} unit="°" />
              <YAxis yAxisId="hum" orientation="right" domain={[0, 100]}
                tick={{ fontSize: 10, fill: text }} unit="%" />
              <Tooltip
                contentStyle={{ background: tooltipBg, border: `1px solid ${tooltipBorder}`, borderRadius: 8, fontSize: 12 }}
                labelFormatter={(v) => formatTick(v, hours)}
                formatter={(value: number, name: string) =>
                  name === 'temp' ? [`${value?.toFixed(1)}°C`, 'Temperatura'] : [`${value?.toFixed(1)}%`, 'Wilgotność powietrza']
                }
              />
              <Legend formatter={(v) => v === 'temp' ? 'Temperatura' : 'Wilgotność powietrza'}
                wrapperStyle={{ fontSize: 12, color: text }} />
              <Line yAxisId="temp" type="monotone" dataKey="temp"
                stroke={COLOR_TEMP} dot={false} strokeWidth={1.5} />
              <Line yAxisId="hum" type="monotone" dataKey="hum"
                stroke={COLOR_HUM} dot={false} strokeWidth={1.5} />
            </LineChart>
          </ResponsiveContainer>
        )}
      </div>

      {/* 2. Poziom wilgotności gleby (stepped area) */}
      <div>
        <p className={`text-xs font-medium mb-2 ${darkMode ? 'text-neutral-400' : 'text-neutral-500'}`}>
          Wilgotność gleby
        </p>
        {isLoading ? skeleton : chartData.length === 0 ? empty : (
          <ResponsiveContainer width="100%" height={110}>
            <AreaChart data={chartData} margin={{ top: 4, right: 4, left: -16, bottom: 0 }}>
              {humGradient('humGrad')}
              <CartesianGrid strokeDasharray="3 3" stroke={grid} vertical={false} />
              <XAxis dataKey="time" tickFormatter={(v) => formatTick(v, hours)}
                tick={{ fontSize: 10, fill: text }} interval="preserveStartEnd" />
              <YAxis domain={[0.5, 3.5]} ticks={[1, 2, 3]}
                tickFormatter={(v) => LEVEL_LABEL[v] ?? ''} tick={{ fontSize: 10, fill: text }} />
              <ReferenceLine y={1.5} stroke={grid} strokeDasharray="2 2" />
              <ReferenceLine y={2.5} stroke={grid} strokeDasharray="2 2" />
              <Tooltip content={<LevelTooltip hours={hours} type="humidity" darkMode={darkMode} />} />
              <Area type="stepAfter" dataKey="humLvl" stroke={COLOR_HUM} strokeWidth={2}
                fill="url(#humGrad)" connectNulls dot={false} name="humLvl" />
            </AreaChart>
          </ResponsiveContainer>
        )}
      </div>

      {/* 3. Poziom nasłonecznienia (stepped area) */}
      <div>
        <p className={`text-xs font-medium mb-2 ${darkMode ? 'text-neutral-400' : 'text-neutral-500'}`}>
          Nasłonecznienie
        </p>
        {isLoading ? skeleton : chartData.length === 0 ? empty : (
          <ResponsiveContainer width="100%" height={110}>
            <AreaChart data={chartData} margin={{ top: 4, right: 4, left: -16, bottom: 0 }}>
              {lightGradient('lightGrad')}
              <CartesianGrid strokeDasharray="3 3" stroke={grid} vertical={false} />
              <XAxis dataKey="time" tickFormatter={(v) => formatTick(v, hours)}
                tick={{ fontSize: 10, fill: text }} interval="preserveStartEnd" />
              <YAxis domain={[0.5, 3.5]} ticks={[1, 2, 3]}
                tickFormatter={(v) => LEVEL_LABEL[v] ?? ''} tick={{ fontSize: 10, fill: text }} />
              <ReferenceLine y={1.5} stroke={grid} strokeDasharray="2 2" />
              <ReferenceLine y={2.5} stroke={grid} strokeDasharray="2 2" />
              <Tooltip content={<LevelTooltip hours={hours} type="light" darkMode={darkMode} />} />
              <Area type="stepAfter" dataKey="lightLvl" stroke={COLOR_LIGHT} strokeWidth={2}
                fill="url(#lightGrad)" connectNulls dot={false} name="lightLvl" />
            </AreaChart>
          </ResponsiveContainer>
        )}
      </div>
    </div>
  );
}
