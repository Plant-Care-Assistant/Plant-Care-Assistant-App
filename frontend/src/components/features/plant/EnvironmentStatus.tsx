'use client';

import { Thermometer, Droplets, Sun, CheckCircle2, AlertTriangle, ArrowUp, ArrowDown } from 'lucide-react';
import { useSensorStats } from '@/hooks/useSensor';
import type { LevelValue } from '@/types/sensor';

type Level = 'low' | 'medium' | 'high';

const LEVEL_ORDER: Record<Level, number> = { low: 0, medium: 1, high: 2 };
const LEVEL_PL: Record<Level, string> = { low: 'niski', medium: 'średni', high: 'wysoki' };

type ConditionStatus = 'ok' | 'too_low' | 'too_high' | 'no_data';

function compareLevel(current: LevelValue | null, preferred: Level | null): ConditionStatus {
  if (!current || !preferred) return 'no_data';
  const diff = LEVEL_ORDER[current] - LEVEL_ORDER[preferred];
  if (diff === 0) return 'ok';
  return diff < 0 ? 'too_low' : 'too_high';
}

function compareTemp(
  current: number | null,
  min: number | null,
  max: number | null,
): ConditionStatus {
  if (current == null || (min == null && max == null)) return 'no_data';
  if (min != null && current < min) return 'too_low';
  if (max != null && current > max) return 'too_high';
  return 'ok';
}

interface RowProps {
  icon: React.ReactNode;
  label: string;
  status: ConditionStatus;
  currentText: string;
  preferredText: string;
  tooLowMsg: string;
  tooHighMsg: string;
  darkMode: boolean;
}

function StatusRow({
  icon, label, status, currentText, preferredText, tooLowMsg, tooHighMsg, darkMode,
}: RowProps) {
  const cfg = {
    ok:       { color: 'text-secondary',   bg: darkMode ? 'bg-secondary/15' : 'bg-secondary/10', border: darkMode ? 'border-secondary/40' : 'border-secondary/30', Icon: CheckCircle2,  msg: 'W normie' },
    too_low:  { color: 'text-accent-dark', bg: darkMode ? 'bg-accent/15'    : 'bg-accent/10',    border: darkMode ? 'border-accent/40'    : 'border-accent/30',    Icon: ArrowDown,     msg: tooLowMsg  },
    too_high: { color: 'text-accent2',     bg: darkMode ? 'bg-accent2/15'   : 'bg-accent2/10',   border: darkMode ? 'border-accent2/40'   : 'border-accent2/30',   Icon: ArrowUp,       msg: tooHighMsg },
    no_data:  { color: 'text-neutral-400', bg: darkMode ? 'bg-neutral-800'  : 'bg-neutral-50',   border: darkMode ? 'border-neutral-700'  : 'border-neutral-200',  Icon: AlertTriangle, msg: 'Brak danych' },
  }[status];

  return (
    <div className={`flex items-center gap-3 rounded-xl px-3 py-2.5 border ${cfg.bg} ${cfg.border}`}>
      <div className={`shrink-0 ${darkMode ? 'text-neutral-400' : 'text-neutral-500'}`}>{icon}</div>
      <div className="flex-1 min-w-0">
        <p className={`text-xs font-medium ${darkMode ? 'text-neutral-300' : 'text-neutral-700'}`}>
          {label}
        </p>
        <p className={`text-xs ${darkMode ? 'text-neutral-500' : 'text-neutral-400'}`}>
          Teraz: <span className={`font-medium ${darkMode ? 'text-neutral-300' : 'text-neutral-600'}`}>{currentText}</span>
          {' · '}Wymagane: <span className={`font-medium ${darkMode ? 'text-neutral-300' : 'text-neutral-600'}`}>{preferredText}</span>
        </p>
      </div>
      <div className={`flex items-center gap-1 shrink-0 ${cfg.color}`}>
        <cfg.Icon className="h-3.5 w-3.5" />
        <span className="text-xs font-semibold">{cfg.msg}</span>
      </div>
    </div>
  );
}

interface EnvironmentStatusProps {
  tempMin?: number | null;
  tempMax?: number | null;
  lightReq?: Level | null;
  airHumReq?: Level | null;
  darkMode: boolean;
}

export function EnvironmentStatus({
  tempMin,
  tempMax,
  lightReq,
  airHumReq,
  darkMode,
}: EnvironmentStatusProps) {
  const { data: stats, isLoading } = useSensorStats(24);

  const tempStatus = compareTemp(stats?.temperature.current ?? null, tempMin ?? null, tempMax ?? null);
  const lightStatus = compareLevel(stats?.light_lvl ?? null, lightReq ?? null);
  const airStatus = compareLevel(stats?.humidity_lvl ?? null, airHumReq ?? null);

  const hasAny = tempMin != null || tempMax != null || lightReq != null || airHumReq != null;
  if (!hasAny) return null;

  const okCount = [tempStatus, lightStatus, airStatus].filter((s) => s === 'ok').length;
  const totalChecked = [
    tempStatus, lightStatus, airStatus,
  ].filter((s) => s !== 'no_data').length;

  const allOk = okCount === totalChecked && totalChecked > 0;
  const tempCurrent = stats?.temperature.current != null
    ? `${stats.temperature.current.toFixed(1)}°C`
    : '—';
  const tempPreferred = tempMin != null && tempMax != null
    ? `${tempMin}–${tempMax}°C`
    : tempMin != null ? `min ${tempMin}°C` : tempMax != null ? `max ${tempMax}°C` : '—';

  return (
    <div className={`rounded-2xl p-4 border ${
      darkMode ? 'bg-neutral-900 border-neutral-800' : 'bg-white border-neutral-200'
    }`}>
      {/* Header */}
      <div className="flex items-center justify-between mb-3">
        <h3 className={`font-semibold text-sm ${darkMode ? 'text-white' : 'text-neutral-900'}`}>
          Warunki środowiska
        </h3>
        {!isLoading && totalChecked > 0 && (
          <span className={`text-xs font-semibold px-2 py-0.5 rounded-full ${
            allOk
              ? darkMode ? 'bg-secondary/25 text-secondary' : 'bg-secondary/15 text-secondary'
              : darkMode ? 'bg-accent2/25 text-accent2'    : 'bg-accent2/15 text-accent2'
          }`}>
            {okCount}/{totalChecked} w normie
          </span>
        )}
      </div>

      {isLoading && (
        <div className="space-y-2">
          {[0, 1, 2].map((i) => (
            <div key={i} className={`h-12 rounded-xl animate-pulse ${darkMode ? 'bg-neutral-800' : 'bg-neutral-100'}`} />
          ))}
        </div>
      )}

      {!isLoading && (
        <div className="space-y-2">
          {(tempMin != null || tempMax != null) && (
            <StatusRow
              darkMode={darkMode}
              icon={<Thermometer className="h-4 w-4" />}
              label="Temperatura"
              status={tempStatus}
              currentText={tempCurrent}
              preferredText={tempPreferred}
              tooLowMsg="Za zimno"
              tooHighMsg="Za gorąco"
            />
          )}
          {lightReq != null && (
            <StatusRow
              darkMode={darkMode}
              icon={<Sun className="h-4 w-4" />}
              label="Nasłonecznienie"
              status={lightStatus}
              currentText={stats?.light_lvl ? LEVEL_PL[stats.light_lvl] : '—'}
              preferredText={LEVEL_PL[lightReq]}
              tooLowMsg="Za ciemno"
              tooHighMsg="Za jasno"
            />
          )}
          {airHumReq != null && (
            <StatusRow
              darkMode={darkMode}
              icon={<Droplets className="h-4 w-4" />}
              label="Wilgotność powietrza"
              status={airStatus}
              currentText={stats?.humidity_lvl ? LEVEL_PL[stats.humidity_lvl] : '—'}
              preferredText={LEVEL_PL[airHumReq]}
              tooLowMsg="Za sucho"
              tooHighMsg="Za wilgotno"
            />
          )}
        </div>
      )}

      <p className={`text-xs mt-3 ${darkMode ? 'text-neutral-600' : 'text-neutral-400'}`}>
        Na podstawie średniej z ostatnich 24h
      </p>
    </div>
  );
}
