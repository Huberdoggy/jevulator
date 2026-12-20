import React from 'react';
import { GitCompare, Play, Pause, SkipBack, SkipForward } from 'lucide-react';
import type { JevTrace, TraceDiff, TraceSummary } from '../types/telemetry';

interface TraceScrubberBarProps {
  traces: TraceSummary[];
  activeTrace: JevTrace | null;
  scrubSeq: number;
  isPlayingReplay: boolean;
  onSelectTrace: (traceId: string) => void;
  onScrubSeq: (seq: number) => void;
  onToggleReplay: () => void;
  diffTraceBId: string;
  onChangeDiffTraceB: (id: string) => void;
  activeDiff: TraceDiff | null;
  onClearDiff: () => void;
}

export const TraceScrubberBar: React.FC<TraceScrubberBarProps> = ({
  traces,
  activeTrace,
  scrubSeq,
  isPlayingReplay,
  onSelectTrace,
  onScrubSeq,
  onToggleReplay,
  diffTraceBId,
  onChangeDiffTraceB,
  activeDiff,
  onClearDiff,
}) => {
  const maxSeq = activeTrace?.events.length ? activeTrace.events[activeTrace.events.length - 1].seq : 0;
  const currentEvent = activeTrace?.events.find((e) => e.seq === scrubSeq);

  return (
    <footer className="glass-panel bottom-scrubber">
      <div className="scrubber-top-row">
        <div className="scrubber-controls">
          <select
            className="dark-input compact trace-select"
            value={activeTrace?.trace_id ?? ''}
            onChange={(e) => e.target.value && onSelectTrace(e.target.value)}
          >
            <option value="">Select .jevtrace bundle...</option>
            {traces.map((t) => (
              <option key={t.trace_id} value={t.trace_id}>
                {t.trace_id} · {t.execution_mode} · {t.ctx_checkpoints ? 'chk:ON' : 'chk:OFF'}
              </option>
            ))}
          </select>

          <button
            type="button"
            className="icon-btn"
            disabled={!activeTrace}
            onClick={() => onScrubSeq(0)}
            title="Jump to start"
          >
            <SkipBack size={14} />
          </button>
          <button
            type="button"
            className="icon-btn"
            disabled={!activeTrace}
            onClick={onToggleReplay}
            title="Play / Pause replay"
          >
            {isPlayingReplay ? <Pause size={14} /> : <Play size={14} />}
          </button>
          <button
            type="button"
            className="icon-btn"
            disabled={!activeTrace}
            onClick={() => onScrubSeq(maxSeq)}
            title="Jump to end"
          >
            <SkipForward size={14} />
          </button>
        </div>

        <div className="scrubber-slider-wrap">
          <input
            type="range"
            className="scrubber-range"
            min={0}
            max={Math.max(0, maxSeq)}
            value={Math.min(scrubSeq, maxSeq)}
            disabled={!activeTrace}
            onChange={(e) => onScrubSeq(Number(e.target.value))}
          />
          <div className="scrubber-meta">
            <span>
              Event {scrubSeq}/{maxSeq}
              {currentEvent ? ` · ${currentEvent.kind} (${currentEvent.timestamp_ms.toFixed(0)}ms)` : ''}
            </span>
          </div>
        </div>

        <div className="diff-controls">
          <GitCompare size={14} />
          <select
            className="dark-input compact"
            disabled={!activeTrace}
            value={diffTraceBId}
            onChange={(e) => onChangeDiffTraceB(e.target.value)}
          >
            <option value="">A/B Diff vs Trace B...</option>
            {traces
              .filter((t) => t.trace_id !== activeTrace?.trace_id)
              .map((t) => (
                <option key={t.trace_id} value={t.trace_id}>
                  vs {t.trace_id} ({t.ctx_checkpoints ? 'chk:ON' : 'chk:OFF'})
                </option>
              ))}
          </select>
          {activeDiff && (
            <button type="button" className="btn-secondary compact" onClick={onClearDiff}>
              Clear
            </button>
          )}
        </div>
      </div>

      {activeDiff && (
        <div className="diff-summary-strip">
          <span className="diff-chip">
            ΔPrefill: <strong>{activeDiff.prefill_ms_delta.toFixed(1)} ms</strong>
          </span>
          <span className="diff-chip">
            ΔTotal: <strong>{activeDiff.total_ms_delta.toFixed(1)} ms</strong>
          </span>
          <span className="diff-chip">
            ΔReused Tokens: <strong>{activeDiff.reused_tokens_delta}</strong>
          </span>
          {Object.entries(activeDiff.questions).map(([k, qd]) => (
            <span key={k} className={`diff-chip ${qd.winner_changed ? 'warn' : ''}`}>
              {k}: Δconf {((qd.confidence_delta ?? 0) * 100).toFixed(1)}%
              {qd.winner_changed ? ` (${qd.winner_a}→${qd.winner_b})` : ''}
            </span>
          ))}
        </div>
      )}
    </footer>
  );
};
