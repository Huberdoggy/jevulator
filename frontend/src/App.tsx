import { useEffect, useRef, useState } from 'react';
import { Eye, Layers, PanelLeft, PanelRight } from 'lucide-react';
import { NeuralSpindleScene, type HoverInfo } from './engine/NeuralSpindleScene';
import { FixtureStudio } from './components/FixtureStudio';
import { TelemetryHud } from './components/TelemetryHud';
import { TraceScrubberBar } from './components/TraceScrubberBar';
import type {
  CameraPreset,
  FixturePayload,
  ForwardPassEvent,
  JevTrace,
  TraceDiff,
  TraceSummary,
} from './types/telemetry';

const FALLBACK_FIXTURE: FixturePayload = {
  id: 'opengl_benchmark_triage',
  name: 'opengl_benchmark_triage',
  state:
    'NVIDIA GPU raytracing showcase, 3 stress stages (~10 sec each) at 720p/1080p/4K. 720p avg 508.76 fps (baseline 520.33, Δ -2.22%)',
  questions: {
    regression: {
      type: 'noul',
      instructions: 'Does this data show a frame-rate (fps) delta against baseline?',
    },
    likely_cause: {
      type: 'choice',
      instructions: 'What best explains the observed delta against baseline?',
      criteria: {
        driver_stutter: 'Driver-level shader compilation stutter',
        thermal_throttle: 'GPU clock throttling from sustained thermal load',
        measurement_noise: 'Run-to-run variance within normal spread',
      },
    },
    severity: {
      type: 'score',
      instructions: 'How severe is the observed delta for a shipping build?',
      criteria: ['Negligible', 'Noticeable', 'Blocking'],
    },
  },
};

export function App() {
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const sceneRef = useRef<NeuralSpindleScene | null>(null);
  const wsRef = useRef<WebSocket | null>(null);

  const [fixtures, setFixtures] = useState<FixturePayload[]>([FALLBACK_FIXTURE]);
  const [activeFixtureId, setActiveFixtureId] = useState('opengl_benchmark_triage');
  const [draft, setDraft] = useState<FixturePayload>(FALLBACK_FIXTURE);
  const [executionMode, setExecutionMode] = useState<'jevulator' | 'decode'>('jevulator');
  const [decodePrompt, setDecodePrompt] = useState(
    'Trace the hybrid Gated DeltaNet and full-attention forward pass from prefill through checkpoint reuse.',
  );
  const [ctxCheckpoints, setCtxCheckpoints] = useState(true);
  const [isRunning, setIsRunning] = useState(false);

  const [events, setEvents] = useState<ForwardPassEvent[]>([]);
  const [traces, setTraces] = useState<TraceSummary[]>([]);
  const [activeTrace, setActiveTrace] = useState<JevTrace | null>(null);
  const [scrubSeq, setScrubSeq] = useState(0);
  const [isPlayingReplay, setIsPlayingReplay] = useState(false);

  const [diffTraceBId, setDiffTraceBId] = useState('');
  const [activeDiff, setActiveDiff] = useState<TraceDiff | null>(null);

  const [hoverInfo, setHoverInfo] = useState<HoverInfo | null>(null);
  const [selectedFocus, setSelectedFocus] = useState<string | null>(null);
  const [showLeft, setShowLeft] = useState(true);
  const [showRight, setShowRight] = useState(true);
  const [backendMode, setBackendMode] = useState('mock');

  const refreshTraces = async () => {
    try {
      const res = await fetch('/api/traces');
      if (res.ok) {
        const body = (await res.json()) as { traces?: TraceSummary[] };
        setTraces(body.traces ?? []);
      }
    } catch {
      // ignore during offline startup
    }
  };

  useEffect(() => {
    if (!viewportRef.current) return;
    const engine = new NeuralSpindleScene(viewportRef.current);
    engine.onHover = (info) => setHoverInfo(info);
    engine.onSelect = (_id, label) => setSelectedFocus(label);
    sceneRef.current = engine;

    const bootstrap = async () => {
      try {
        const [hRes, fRes] = await Promise.all([fetch('/api/health'), fetch('/api/fixtures')]);
        if (hRes.ok) {
          const health = (await hRes.json()) as { mode?: string };
          setBackendMode(health.mode ?? 'mock');
        }
        if (fRes.ok) {
          const body = (await fRes.json()) as { fixtures?: FixturePayload[] };
          const list = body.fixtures ?? [];
          if (list.length > 0) {
            setFixtures(list);
            setActiveFixtureId(list[0].id ?? 'opengl_benchmark_triage');
            setDraft(list[0]);
          }
        }
      } catch {
        // fallback fixture remains active
      }
      await refreshTraces();
    };
    void bootstrap();

    return () => {
      wsRef.current?.close();
      engine.dispose();
      sceneRef.current = null;
    };
  }, []);

  useEffect(() => {
    if (!isPlayingReplay || !activeTrace) return;
    const maxSeq = activeTrace.events.length
      ? activeTrace.events[activeTrace.events.length - 1].seq
      : 0;
    if (scrubSeq >= maxSeq) {
      setIsPlayingReplay(false);
      return;
    }
    const timer = window.setTimeout(() => {
      const next = scrubSeq + 1;
      setScrubSeq(next);
      const sliced = activeTrace.events.filter((e) => e.seq <= next);
      setEvents(sliced);
      sceneRef.current?.replayUpTo(activeTrace.events, next, Object.keys(draft.questions).length);
    }, 110);
    return () => window.clearTimeout(timer);
  }, [isPlayingReplay, scrubSeq, activeTrace, draft.questions]);

  const handleSelectFixture = (id: string) => {
    setActiveFixtureId(id);
    const found = fixtures.find((f) => f.id === id);
    if (found) setDraft(found);
  };

  const handleSaveFixture = async (name: string) => {
    const res = await fetch('/api/fixtures', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ ...draft, id: name, name }),
    });
    if (!res.ok) {
      const err = await res.text();
      throw new Error(err || 'Failed to save fixture');
    }
    const saved = (await res.json()) as { id: string; fixture: FixturePayload };
    const entry: FixturePayload = {
      ...saved.fixture,
      id: saved.id,
      name: saved.fixture.name ?? saved.id,
    };
    setFixtures((prev) => [...prev.filter((f) => f.id !== entry.id), entry]);
    setActiveFixtureId(entry.id ?? name);
  };

  const handleRunForwardPass = () => {
    wsRef.current?.close();
    setIsPlayingReplay(false);
    setActiveDiff(null);
    setDiffTraceBId('');
    setEvents([]);
    setIsRunning(true);
    sceneRef.current?.setDiffOverlay(null);
    sceneRef.current?.resetSimulation();

    const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const ws = new WebSocket(`${proto}//${window.location.host}/ws/forward-pass`);
    wsRef.current = ws;

    const branchCount = Object.keys(draft.questions).length || 3;
    ws.onopen = () => {
      const payload =
        executionMode === 'jevulator'
          ? {
              execution_mode: 'jevulator',
              state: draft.state,
              questions: draft.questions,
              ctx_checkpoints: ctxCheckpoints,
              step_delay_ms: 28,
            }
          : {
              execution_mode: 'decode',
              prompt: decodePrompt,
              max_tokens: 24,
              ctx_checkpoints: ctxCheckpoints,
              step_delay_ms: 30,
            };
      ws.send(JSON.stringify(payload));
    };

    ws.onmessage = (msg) => {
      const ev = JSON.parse(msg.data) as ForwardPassEvent;
      if (!ev.kind) return;
      setEvents((prev) => [...prev, ev]);
      setScrubSeq(ev.seq);
      sceneRef.current?.applyEvent(ev, branchCount);

      if (ev.kind === 'run_completed') {
        setIsRunning(false);
        const traceId = ev.data.trace_id ? String(ev.data.trace_id) : '';
        if (traceId) {
          void fetch(`/api/traces/${encodeURIComponent(traceId)}`)
            .then((r) => (r.ok ? (r.json() as Promise<JevTrace>) : null))
            .then((trace) => {
              if (trace) setActiveTrace(trace);
            });
        }
        void refreshTraces();
      } else if (ev.kind === 'run_error') {
        setIsRunning(false);
      }
    };

    ws.onerror = () => setIsRunning(false);
    ws.onclose = () => setIsRunning(false);
  };

  const handleSelectTrace = async (traceId: string) => {
    setIsPlayingReplay(false);
    const res = await fetch(`/api/traces/${encodeURIComponent(traceId)}`);
    if (!res.ok) return;
    const loaded = (await res.json()) as JevTrace;
    setActiveTrace(loaded);
    const maxSeq = loaded.events.length ? loaded.events[loaded.events.length - 1].seq : 0;
    setScrubSeq(maxSeq);
    setEvents(loaded.events);
    sceneRef.current?.replayUpTo(loaded.events, maxSeq);
  };

  const handleScrubSeq = (seq: number) => {
    setIsPlayingReplay(false);
    setScrubSeq(seq);
    if (!activeTrace) return;
    setEvents(activeTrace.events.filter((e) => e.seq <= seq));
    sceneRef.current?.replayUpTo(activeTrace.events, seq);
  };

  const handleDiffChange = async (traceBId: string) => {
    setDiffTraceBId(traceBId);
    if (!traceBId || !activeTrace) {
      setActiveDiff(null);
      sceneRef.current?.setDiffOverlay(null);
      return;
    }
    const res = await fetch('/api/traces/diff', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ trace_a_id: activeTrace.trace_id, trace_b_id: traceBId }),
    });
    if (!res.ok) return;
    const diff = (await res.json()) as TraceDiff;
    setActiveDiff(diff);
    sceneRef.current?.setDiffOverlay(diff);
    sceneRef.current?.replayUpTo(activeTrace.events, scrubSeq);
  };

  const presets: Array<{ id: CameraPreset; label: string }> = [
    { id: 'panorama', label: 'Panorama' },
    { id: 'prefill', label: 'Prefill' },
    { id: 'nucleus', label: 'Nucleus' },
    { id: 'branches', label: 'Branches' },
    { id: 'decode', label: 'Decode' },
    { id: 'micro', label: 'Macro' },
  ];

  return (
    <div className="app-shell">
      <div ref={viewportRef} className="viewport-canvas" />

      {hoverInfo && (
        <div className="hover-tooltip" style={{ left: hoverInfo.x + 14, top: hoverInfo.y + 14 }}>
          <span className="hover-kind">{hoverInfo.kind}</span>
          <span>{hoverInfo.label}</span>
        </div>
      )}

      <header className="glass-panel top-bar">
        <div className="brand-block">
          <Layers size={16} className="brand-icon" />
          <span className="brand-name">JEVULATOR</span>
          <span className="mode-pill">{backendMode.toUpperCase()} PARITY</span>
        </div>

        <div className="camera-presets">
          <Eye size={13} className="cam-icon" />
          {presets.map((p) => (
            <button
              key={p.id}
              type="button"
              className="preset-btn"
              onClick={() => sceneRef.current?.setCameraPreset(p.id)}
            >
              {p.label}
            </button>
          ))}
        </div>

        <div className="drawer-toggles">
          <button
            type="button"
            className={`icon-btn ${showLeft ? 'active' : ''}`}
            onClick={() => setShowLeft((v) => !v)}
            title="Toggle Fixture Studio"
          >
            <PanelLeft size={15} />
          </button>
          <button
            type="button"
            className={`icon-btn ${showRight ? 'active' : ''}`}
            onClick={() => setShowRight((v) => !v)}
            title="Toggle Telemetry HUD"
          >
            <PanelRight size={15} />
          </button>
        </div>
      </header>

      {showLeft && (
        <FixtureStudio
          fixtures={fixtures}
          activeFixtureId={activeFixtureId}
          onSelectFixture={handleSelectFixture}
          draft={draft}
          onChangeDraft={setDraft}
          executionMode={executionMode}
          onChangeMode={setExecutionMode}
          decodePrompt={decodePrompt}
          onChangeDecodePrompt={setDecodePrompt}
          ctxCheckpoints={ctxCheckpoints}
          onToggleCheckpoints={setCtxCheckpoints}
          isRunning={isRunning}
          onRun={handleRunForwardPass}
          onSaveFixture={handleSaveFixture}
        />
      )}

      {showRight && <TelemetryHud events={events} selectedFocus={selectedFocus} />}

      <TraceScrubberBar
        traces={traces}
        activeTrace={activeTrace}
        scrubSeq={scrubSeq}
        isPlayingReplay={isPlayingReplay}
        onSelectTrace={(id) => void handleSelectTrace(id)}
        onScrubSeq={handleScrubSeq}
        onToggleReplay={() => setIsPlayingReplay((v) => !v)}
        diffTraceBId={diffTraceBId}
        onChangeDiffTraceB={(id) => void handleDiffChange(id)}
        activeDiff={activeDiff}
        onClearDiff={() => {
          setDiffTraceBId('');
          setActiveDiff(null);
          sceneRef.current?.setDiffOverlay(null);
        }}
      />
    </div>
  );
}

export default App;
