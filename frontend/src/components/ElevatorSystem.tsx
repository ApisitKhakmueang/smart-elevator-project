'use client';

import React, { useState } from 'react';
import { LOADS, Load, useElevatorWebsocket } from '../hook/useElevatorWebsocket';

const NUM_ELEVATORS = 6;
const TOTAL_FLOORS = 10;
const ROW_H = 50; // px per floor row on small screens; on lg+ rows share the viewport height
const CAR_INSET = 5; // px gap between car and row edge
// Backend sends one step per second (STEP_DELAY); a bit shorter so cars settle before the next step
const CAR_MOVE_MS = 800;

type Dir = 'up' | 'down' | 'idle';

type Car = {
  id: number;
  short: string;
  floor: number; // 1-based
  dir: Dir;
  pax: number;
  // 1-based destination floors with passenger counts
  dests: { floor: number; count: number }[];
};

/* ---------- small icons ---------- */

function PersonIcon({ size = 12, strokeWidth = 2.4 }: { size?: number; strokeWidth?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={strokeWidth} strokeLinecap="round" aria-hidden="true">
      <circle cx="12" cy="7" r="4" />
      <path d="M4 21c0-4 4-6 8-6s8 2 8 6" />
    </svg>
  );
}

function ArrowIcon({ dir, size = 12 }: { dir: 'up' | 'down'; size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={3} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
      {dir === 'up' ? <path d="M12 19V5M6 11l6-6 6 6" /> : <path d="M12 5v14M6 13l6 6 6-6" />}
    </svg>
  );
}

function fmtSigned(n: number) {
  return (n < 0 ? '−' : '') + Math.abs(n).toFixed(3);
}

/* ---------- pieces ---------- */

function HeaderStat({ label, value, tone }: { label: string; value: string; tone?: 'bad' | 'good' }) {
  const color = tone === 'bad' ? 'text-bad' : tone === 'good' ? 'text-accent' : 'text-ink';
  return (
    <div>
      <div className="font-sans text-xs uppercase tracking-[0.08em] text-muted">{label}</div>
      <div className={`font-mono text-2xl font-semibold tabular-nums ${color}`}>{value}</div>
    </div>
  );
}

function MetricCard({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="rounded-[14px] border border-line bg-panel px-[18px] py-4">
      <div className="text-[13px] text-muted">{label}</div>
      <div className="mt-2">{children}</div>
    </div>
  );
}

function Unit({ children }: { children: React.ReactNode }) {
  return <span className="ml-1.5 text-[13px] font-normal text-muted">{children}</span>;
}

function Pill({ tone, children }: { tone: 'warn' | 'accent'; children: React.ReactNode }) {
  const cls = tone === 'warn' ? 'bg-warn-bg text-warn' : 'bg-accent-bg text-accent';
  return (
    <div className={`flex h-[30px] items-center gap-2 rounded-full px-3 text-[13px] font-semibold ${cls}`}>
      {children}
    </div>
  );
}

function LegendSwatch({ kind }: { kind: 'moving' | 'idle' | 'dest' | 'hall' }) {
  if (kind === 'hall') return <span className="h-2 w-2 rounded-full bg-warn" />;
  const cls =
    kind === 'moving'
      ? 'bg-accent'
      : kind === 'idle'
        ? 'border-[1.5px] border-solid border-accent'
        : 'border-[1.5px] border-dashed border-accent';
  return <span className={`box-border h-2.5 w-3.5 rounded-[3px] ${cls}`} />;
}

function DestCell({ car, floor }: { car: Car; floor: number }) {
  const dest = car.floor !== floor && car.dests.some((d) => d.floor === floor);
  return (
    <div className="box-border flex bg-cell px-1 py-[5px]">
      {dest && (
        <div className="flex flex-1 items-center justify-center rounded-lg border-[1.5px] border-dashed border-accent font-mono text-xs text-accent">
          {car.short} stop
        </div>
      )}
    </div>
  );
}

/** One car, absolutely placed in its shaft column; `top` animates so it glides between floors. */
function MovingCar({ car }: { car: Car }) {
  const moving = car.dir !== 'idle';
  return (
    <div
      className="absolute inset-x-1 transition-[top] ease-in-out motion-reduce:transition-none"
      // % of the shaft height, so it works whether rows are fixed (mobile) or stretched (lg+)
      style={{
        top: `calc(${((TOTAL_FLOORS - car.floor) * 100) / TOTAL_FLOORS}% + ${CAR_INSET + 1}px)`,
        height: `calc(${100 / TOTAL_FLOORS}% - ${1 + CAR_INSET * 2}px)`,
        transitionDuration: `${CAR_MOVE_MS}ms`,
      }}
    >
      {moving ? (
        <div className="flex h-full items-center justify-center gap-1.5 rounded-lg bg-accent font-mono text-[13px] font-semibold text-bg">
          <ArrowIcon dir={car.dir as 'up' | 'down'} />
          {car.short}
          <span className="flex items-center gap-[3px] rounded-md bg-[rgba(14,17,19,0.16)] px-1.5 py-0.5">
            <PersonIcon strokeWidth={2.6} />
            {car.pax}
          </span>
        </div>
      ) : (
        <div className="box-border flex h-full items-center justify-center gap-2 rounded-lg border-[1.5px] border-accent bg-accent-bg font-mono text-[13px] text-accent-soft">
          {car.short}
          <span className="flex items-center gap-[3px] text-muted">
            <PersonIcon />
            {car.pax}
          </span>
        </div>
      )}
    </div>
  );
}

/** Segmented 1× / 2× / 4× traffic switch; picking one restarts the simulation at that load. */
function LoadSwitch({ value, onChange }: { value: Load; onChange: (load: Load) => void }) {
  return (
    <div
      role="group"
      aria-label="Passenger arrival rate"
      title="Passenger arrival rate (1× = 0.2 per step)"
      className="flex h-11 overflow-hidden rounded-[10px] border border-[#2E353B] font-mono text-[13px]"
    >
      {LOADS.map((l) => {
        const active = l === value;
        return (
          <button
            key={l}
            type="button"
            aria-pressed={active}
            onClick={() => onChange(l)}
            className={`cursor-pointer border-0 px-3.5 ${
              active ? 'bg-accent font-semibold text-bg' : 'bg-panel text-ink-2 hover:bg-chip'
            }`}
          >
            {l}×
          </button>
        );
      })}
    </div>
  );
}

const GRID_COLS = { gridTemplateColumns: `52px 104px repeat(${NUM_ELEVATORS}, minmax(0, 1fr))` };

/* ---------- dashboard ---------- */

export default function ElevatorDashboard() {
  const [load, setLoad] = useState<Load>(1);
  const { data, isConnected } = useElevatorWebsocket(load);

  const step = data?.step ?? 0;
  const totalScore = data?.total_score ?? 0;
  const currentReward = data?.reward ?? 0;

  const positions = data?.elevators ?? Array(NUM_ELEVATORS).fill(0);
  const directions = data?.directions ?? Array(NUM_ELEVATORS).fill(0);
  const hallCalls = data?.hall_calls ?? Array(TOTAL_FLOORS * 2).fill(0);
  const carCalls: number[][] =
    data?.car_calls ?? Array.from({ length: NUM_ELEVATORS }, () => Array(TOTAL_FLOORS).fill(0));

  const cars: Car[] = positions.map((pos, i) => {
    const calls = carCalls[i] ?? [];
    const d = directions[i] ?? 0;
    return {
      id: i + 1,
      short: `E${i + 1}`,
      floor: pos + 1,
      dir: d > 0 ? 'up' : d < 0 ? 'down' : 'idle',
      pax: calls.reduce((s, c) => s + c, 0),
      dests: calls
        .map((count, f) => ({ floor: f + 1, count }))
        .filter((x) => x.count > 0),
    };
  });

  const floors = Array.from({ length: TOTAL_FLOORS }, (_, i) => {
    const n = TOTAL_FLOORS - i; // 10 → 1
    const up = hallCalls[n - 1] ?? 0;
    const down = hallCalls[n - 1 + TOTAL_FLOORS] ?? 0;
    return { n, up, down, waiting: up + down };
  });

  const m = data?.metrics;
  const hallTotal = m?.waiting_hall ?? floors.reduce((s, f) => s + f.waiting, 0);
  const carTotal = m?.waiting_car ?? cars.reduce((s, c) => s + c.pax, 0);
  const deliveredPct = m && m.total_arrivals > 0 ? (m.total_delivered / m.total_arrivals) * 100 : 0;

  const transit = cars.flatMap((c) => c.dests.map((d) => ({ car: c, to: d.floor, count: d.count })));

  const scoreTone = (n: number) => (n < 0 ? 'bad' : 'good') as 'bad' | 'good';

  return (
    <div className="min-h-screen bg-bg px-4 py-6 font-sans text-ink sm:px-8 sm:py-7 lg:h-screen lg:overflow-hidden lg:py-5">
      <div className="mx-auto flex max-w-[1376px] flex-col gap-5 lg:h-full lg:gap-4">
        {/* Header */}
        <header className="flex flex-wrap items-center justify-between gap-x-8 gap-y-4 border-b border-line pb-5 lg:pb-4">
          <div className="flex items-center gap-3.5">
            <div className="flex h-10 w-10 items-center justify-center rounded-[10px] bg-accent">
              <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#0E1113" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <rect x="5" y="3" width="14" height="18" rx="2" />
                <path d="M9 10l3-3 3 3M9 14l3 3 3-3" />
              </svg>
            </div>
            <div>
              <h1 className="m-0 text-[22px] font-bold tracking-[-0.01em]">Smart Elevator</h1>
              <div className="mt-0.5 text-[13px] text-muted">
                Policy <span className="font-mono text-ink-2">{data?.policy ?? '–'}</span> · 1 step = 1 floor
              </div>
            </div>
          </div>

          <div className="flex gap-7">
            <HeaderStat label="Step" value={String(step)} />
            <HeaderStat label="Total score" value={fmtSigned(totalScore)} tone={scoreTone(totalScore)} />
            <HeaderStat label="Step reward" value={fmtSigned(currentReward)} tone={scoreTone(currentReward)} />
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <div
              className={`flex h-9 items-center gap-2 rounded-full px-3 text-[13px] font-semibold ${
                isConnected ? 'bg-accent-bg text-accent' : 'bg-[#2A1616] text-bad'
              }`}
              role="status"
            >
              <span className={`h-2 w-2 rounded-full ${isConnected ? 'animate-pulse bg-accent' : 'bg-bad'}`} />
              {isConnected ? 'Live · connected' : 'Disconnected'}
            </div>
            <LoadSwitch value={load} onChange={setLoad} />
          </div>
        </header>

        {/* Key metrics */}
        <section aria-label="Key metrics" className="grid grid-cols-[repeat(auto-fit,minmax(190px,1fr))] gap-3">
          <MetricCard label="Avg hall wait">
            <div className="font-mono text-[30px] font-semibold tabular-nums">
              {m ? m.avg_hall_wait.toFixed(2) : '–'}
              <Unit>steps</Unit>
            </div>
          </MetricCard>
          <MetricCard label="Avg ride">
            <div className="font-mono text-[30px] font-semibold tabular-nums">
              {m ? m.avg_ride_time.toFixed(2) : '–'}
              <Unit>steps</Unit>
            </div>
          </MetricCard>
          <MetricCard label="Avg journey">
            <div className="font-mono text-[30px] font-semibold tabular-nums">
              {m ? m.avg_journey_time.toFixed(2) : '–'}
              <Unit>steps</Unit>
            </div>
          </MetricCard>
          <MetricCard label="Longest wait">
            <div className="font-mono text-[30px] font-semibold tabular-nums text-warn">
              {m ? m.max_hall_wait : '–'}
              <Unit>steps</Unit>
            </div>
          </MetricCard>
          <MetricCard label="Delivered">
            <div className="font-mono text-[30px] font-semibold tabular-nums">
              {m ? m.total_delivered : '–'}
              <span className="text-muted">/{m ? m.total_arrivals : '–'}</span>
            </div>
            <div className="mt-2 h-1 rounded-sm bg-line">
              <div className="h-1 rounded-sm bg-accent transition-[width]" style={{ width: `${deliveredPct}%` }} />
            </div>
          </MetricCard>
          <MetricCard label="Waiting now">
            <div className="flex gap-4 font-mono">
              <div className="text-[30px] font-semibold tabular-nums text-warn">
                {hallTotal}
                <Unit>in hall</Unit>
              </div>
              <div className="text-[30px] font-semibold tabular-nums text-accent">
                {carTotal}
                <Unit>in cars</Unit>
              </div>
            </div>
          </MetricCard>
        </section>

        <div className="flex flex-wrap items-start gap-5 lg:min-h-0 lg:flex-1 lg:flex-nowrap lg:items-stretch">
          {/* Building */}
          <section
            aria-label="Building"
            className="flex min-w-0 flex-[999_1_640px] flex-col overflow-x-auto rounded-2xl border border-line bg-panel px-5 pb-5 pt-[18px] lg:min-h-0"
          >
            <div className="mb-3.5 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-3">
                <h2 className="m-0 text-base font-semibold">
                  Building · {TOTAL_FLOORS} floors · {NUM_ELEVATORS} cars
                </h2>
                <Pill tone="warn">
                  <PersonIcon size={14} />
                  <span>Waiting in hall</span>
                  <span className="font-mono">{hallTotal}</span>
                </Pill>
                <Pill tone="accent">
                  <PersonIcon size={14} />
                  <span>Riding in cars</span>
                  <span className="font-mono">{carTotal}</span>
                </Pill>
              </div>
              <div className="flex flex-wrap gap-4 text-xs text-[#A3ADB5]">
                <span className="flex items-center gap-1.5"><LegendSwatch kind="moving" />Moving</span>
                <span className="flex items-center gap-1.5"><LegendSwatch kind="idle" />Idle</span>
                <span className="flex items-center gap-1.5"><LegendSwatch kind="dest" />Destination</span>
                <span className="flex items-center gap-1.5"><LegendSwatch kind="hall" />Hall call</span>
              </div>
            </div>

            <div className="flex min-w-[640px] flex-col lg:min-h-0 lg:flex-1">
              <div
                className="grid items-end gap-x-1.5 pb-2 text-xs uppercase tracking-[0.08em] text-muted"
                style={GRID_COLS}
              >
                <div>Floor</div>
                <div>Hall · waiting</div>
                {cars.map((c) => (
                  <div key={c.id} className="flex flex-col items-center gap-1 text-center">
                    <span>Elevator {c.id}</span>
                    <span
                      className={`flex items-center gap-1 font-mono text-xs tracking-normal ${
                        c.pax ? 'text-accent' : 'text-faint'
                      }`}
                    >
                      <PersonIcon />
                      {c.pax} inside
                    </span>
                  </div>
                ))}
              </div>

              <div className="relative flex flex-col lg:min-h-0 lg:flex-1">
                {floors.map((f) => (
                  <div key={f.n} className="grid h-[var(--row-h)] gap-x-1.5 border-t border-line-soft lg:h-auto lg:min-h-0 lg:flex-1"
                    style={{ ...GRID_COLS, ['--row-h' as string]: `${ROW_H}px` }}>
                    <div className="flex items-center font-mono text-[17px] font-semibold text-ink-2">{f.n}</div>
                    <div className="flex items-center gap-1.5">
                      <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-label={`Up calls: ${f.up}`} role="img" className={f.up ? 'text-warn' : 'text-off'}>
                        <path d="M12 5l8 12H4z" />
                      </svg>
                      <svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor" aria-label={`Down calls: ${f.down}`} role="img" className={f.down ? 'text-warn' : 'text-off'}>
                        <path d="M12 19L4 7h16z" />
                      </svg>
                      {f.waiting > 0 ? (
                        <span className="flex h-[26px] items-center gap-1 rounded-full bg-warn-bg px-2 font-mono text-[13px] font-semibold text-warn">
                          <PersonIcon />
                          {f.waiting}
                        </span>
                      ) : (
                        <span className="flex items-center gap-1 px-2 font-mono text-[13px] text-faint">
                          <PersonIcon />0
                        </span>
                      )}
                    </div>
                    {cars.map((c) => (
                      <DestCell key={c.id} car={c} floor={f.n} />
                    ))}
                  </div>
                ))}

                {/* Car layer: same columns as the rows, cars slide on top of the cells */}
                <div className="pointer-events-none absolute inset-0 grid gap-x-1.5" style={GRID_COLS}>
                  <div />
                  <div />
                  {cars.map((c) => (
                    <div key={c.id} className="relative">
                      <MovingCar car={c} />
                    </div>
                  ))}
                </div>
              </div>
            </div>
          </section>

          {/* Fleet + transit */}
          <aside aria-label="Fleet" className="flex flex-[1_1_320px] flex-col gap-4 lg:min-h-0 lg:w-[320px] lg:flex-none">
            <section className="rounded-2xl border border-line bg-panel px-5 py-[18px] scroll-thin lg:min-h-0 lg:overflow-y-auto">
              <h2 className="mb-3 mt-0 text-base font-semibold">Fleet</h2>
              {cars.map((c) => {
                const next = c.dests.length
                  ? c.dir === 'down'
                    ? [...c.dests].reverse().find((d) => d.floor < c.floor) ?? c.dests[0]
                    : c.dests.find((d) => d.floor > c.floor) ?? c.dests[c.dests.length - 1]
                  : null;
                return (
                  <div key={c.id} className="flex items-center gap-3 border-t border-line-soft py-2.5">
                    <div className="flex h-10 w-10 items-center justify-center rounded-[10px] bg-chip font-mono text-sm font-semibold">
                      {c.short}
                    </div>
                    <div className="min-w-0 flex-1">
                      <div className="text-sm font-semibold">
                        Floor {c.floor}
                        {next && next.floor !== c.floor ? ` → ${next.floor}` : ''}
                      </div>
                      <div className="mt-0.5 text-xs text-muted">
                        {c.pax ? `${c.pax} passenger${c.pax > 1 ? 's' : ''} inside` : 'Empty'}
                      </div>
                    </div>
                    {c.dir === 'idle' ? (
                      <span className="rounded-full bg-[#22282D] px-2.5 py-1 text-xs font-semibold text-[#A3ADB5]">Idle</span>
                    ) : (
                      <span className="rounded-full bg-accent px-2.5 py-1 text-xs font-semibold text-bg">
                        {c.dir === 'up' ? 'Up' : 'Down'}
                      </span>
                    )}
                  </div>
                );
              })}
            </section>

            <section className="flex flex-col rounded-2xl border border-line bg-panel px-5 py-[18px] lg:min-h-[120px] lg:flex-1">
              <h2 className="mb-3 mt-0 text-base font-semibold">Passengers in transit</h2>
              {transit.length === 0 ? (
                <div className="text-[13px] text-faint">No passengers riding right now</div>
              ) : (
                <div className="flex flex-col gap-2.5 lg:-mr-2 scroll-thin lg:min-h-0 lg:overflow-y-auto lg:pr-2">
                  {transit.map((t) => (
                    <div key={`${t.car.id}-${t.to}`} className="flex items-center gap-2.5 font-mono text-[13px]">
                      <span className="rounded-md bg-chip px-2 py-1">{t.car.short}</span>
                      <span className="text-muted">Fl {t.car.floor}</span>
                      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#3DDC97" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                        <path d="M5 12h14M13 6l6 6-6 6" />
                      </svg>
                      <span className="font-semibold text-accent">Fl {t.to}</span>
                      <span className="ml-auto text-muted">{t.count} pax</span>
                    </div>
                  ))}
                </div>
              )}
            </section>
          </aside>
        </div>
      </div>
    </div>
  );
}
