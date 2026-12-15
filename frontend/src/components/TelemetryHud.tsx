import React from 'react';
import { Activity, Terminal, CheckCircle2 } from 'lucide-react';
import type { ForwardPassEvent } from '../types/telemetry';

interface TelemetryHudProps {
  events: ForwardPassEvent[];
  selectedFocus: string | null;
}

interface BranchSnapshot {
  key: string;
  qtype: string;
  probabilities: Record<string, number>;
  confidence: number;
  selectedKey?: string;
  expectedScore?: number;
}

export const TelemetryHud: React.FC<TelemetryHudProps> = ({ events, selectedFocus }) => {
  const stdoutLines: Array<{ seq: number; kind: string; raw: string }> = [];
  const branches = new Map<string, BranchSnapshot>();
  const decodeTokens: string[] = [];
  let inputTokens = 0;
  let checkpointStatus = 'idle';
  let tokPerSec = 0;

  for (const ev of events) {
    if (ev.kind === 'run_started') {
      inputTokens = Number(ev.data.input_tokens ?? ev.data.prompt_tokens ?? 0);
    } else if (ev.kind === 'stdout_line') {
      const lineText = String(ev.data.line ?? ev.data.raw_line ?? '');
      const kind =
        lineText.includes('ctx_checkpoints') ||
        lineText.includes('restore_ckpt') ||
        lineText.includes('checkpoint miss')
          ? 'ctx_checkpoint'
          : lineText.includes('prompt eval')
            ? 'prompt_eval'
            : String(ev.data.level ?? 'info');
      stdoutLines.push({ seq: ev.seq, kind, raw: lineText });
    } else if (ev.kind === 'checkpoint_event') {
      checkpointStatus = String(ev.data.action ?? 'save');
    } else if (ev.kind === 'branch_probe') {
      const key = String(ev.data.question_key ?? 'q');
      const qtype = String(ev.data.question_type ?? ev.data.qtype ?? 'choice');
      const rawProbs = (ev.data.probabilities as Record<string, number>) ?? {};
      const labelToKey = (ev.data.label_to_key as Record<string, string>) ?? {};
      const mappedProbs: Record<string, number> = {};
      for (const [lab, p] of Object.entries(rawProbs)) {
        const displayLab = qtype === 'choice' && labelToKey[lab] ? labelToKey[lab] : lab;
        mappedProbs[displayLab] = p;
      }
      const answer = (ev.data.answer as Record<string, unknown> | undefined) ?? {};
      branches.set(key, {
        key,
        qtype,
        probabilities: mappedProbs,
        confidence: Number(ev.data.confidence ?? 0),
        selectedKey:
          qtype === 'choice' && answer.choice
            ? String(answer.choice)
            : qtype === 'noul' && answer.noul !== undefined
              ? `P(yes)=${(Number(answer.noul) * 100).toFixed(1)}%`
              : undefined,
        expectedScore:
          qtype === 'score' && answer.score !== undefined ? Number(answer.score) : undefined,
      });
    } else if (ev.kind === 'decode_token') {
      decodeTokens.push(String(ev.data.token ?? ev.data.token_text ?? ''));
      const ms = Number(ev.data.decode_ms ?? 0);
      if (ms > 0) tokPerSec = 1000 / ms;
    } else if (ev.kind === 'run_completed') {
      const timings = ev.data.timings as Record<string, unknown> | undefined;
      const usage = ev.data.usage as Record<string, unknown> | undefined;
      const totalMs = Number(timings?.total_ms ?? 0);
      const tokens = Number(usage?.input_tokens ?? 0) + Number(usage?.output_tokens ?? 0);
      if (totalMs > 0 && tokens > 0) {
        tokPerSec = (tokens / totalMs) * 1000;
      }
    }
  }

  return (
    <aside className="glass-panel right-drawer">
      <div className="panel-header">
        <span className="panel-title">
          <Activity size={14} /> Telemetry &amp; Stdout Parity
        </span>
        {selectedFocus && <span className="focus-pill">{selectedFocus}</span>}
      </div>

      <div className="panel-scroll">
        <div className="metrics-grid">
          <div className="metric-box">
            <span className="metric-label">Input Tokens</span>
            <span className="metric-val">{inputTokens || '—'}</span>
          </div>
          <div className="metric-box">
            <span className="metric-label">Throughput</span>
            <span className="metric-val">{tokPerSec ? `${tokPerSec.toFixed(1)} t/s` : '—'}</span>
          </div>
          <div className="metric-box">
            <span className="metric-label">Checkpoint</span>
            <span className={`metric-val ck-${checkpointStatus}`}>{checkpointStatus}</span>
          </div>
        </div>

        <div className="field-group">
          <label className="field-label">
            <Terminal size={12} /> llama-server Stdout Stream ({stdoutLines.length})
          </label>
          <div className="stdout-box">
            {stdoutLines.length === 0 ? (
              <div className="muted-empty">Run a forward pass or scrub a trace...</div>
            ) : (
              stdoutLines.slice(-18).map((line) => (
                <div key={line.seq} className={`stdout-row kind-${line.kind}`}>
                  <span className="stdout-tag">{line.kind}</span>
                  <span className="stdout-text">{line.raw}</span>
                </div>
              ))
            )}
          </div>
        </div>

        {branches.size > 0 && (
          <div className="field-group">
            <label className="field-label">
              <CheckCircle2 size={12} /> Calibrated Branch Readouts
            </label>
            <div className="branch-results">
              {Array.from(branches.values()).map((b) => (
                <div key={b.key} className="result-card">
                  <div className="result-head">
                    <span className="q-key">{b.key}</span>
                    <span className={`q-badge q-${b.qtype}`}>{b.qtype}</span>
                    <span className="conf-tag">conf {(b.confidence * 100).toFixed(0)}%</span>
                  </div>
                  {b.selectedKey && (
                    <div className="winner-line">
                      Result: <strong>{b.selectedKey}</strong>
                    </div>
                  )}
                  {b.expectedScore !== undefined && (
                    <div className="winner-line">
                      Expected Score: <strong>{b.expectedScore.toFixed(3)}</strong>
                    </div>
                  )}
                  <div className="prob-bars">
                    {Object.entries(b.probabilities).map(([lab, p]) => (
                      <div key={lab} className="prob-row">
                        <span className="prob-lab">{lab}</span>
                        <div className="prob-track">
                          <div className="prob-fill" style={{ width: `${Math.round(p * 100)}%` }} />
                        </div>
                        <span className="prob-num">{(p * 100).toFixed(1)}%</span>
                      </div>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {decodeTokens.length > 0 && (
          <div className="field-group">
            <label className="field-label">Decoded Token Stream</label>
            <div className="decode-stream-box">{decodeTokens.join('')}</div>
          </div>
        )}
      </div>
    </aside>
  );
};
