import React, { useState } from 'react';
import { Play, Plus, Save, Trash2, Cpu, Sparkles } from 'lucide-react';
import type { FixturePayload, QuestionSpec, QuestionType } from '../types/telemetry';

interface FixtureStudioProps {
  fixtures: FixturePayload[];
  activeFixtureId: string;
  onSelectFixture: (id: string) => void;
  draft: FixturePayload;
  onChangeDraft: (next: FixturePayload) => void;
  executionMode: 'jevulator' | 'decode';
  onChangeMode: (mode: 'jevulator' | 'decode') => void;
  decodePrompt: string;
  onChangeDecodePrompt: (val: string) => void;
  ctxCheckpoints: boolean;
  onToggleCheckpoints: (val: boolean) => void;
  isRunning: boolean;
  onRun: () => void;
  onSaveFixture: (name: string) => Promise<void>;
}

export const FixtureStudio: React.FC<FixtureStudioProps> = ({
  fixtures,
  activeFixtureId,
  onSelectFixture,
  draft,
  onChangeDraft,
  executionMode,
  onChangeMode,
  decodePrompt,
  onChangeDecodePrompt,
  ctxCheckpoints,
  onToggleCheckpoints,
  isRunning,
  onRun,
  onSaveFixture,
}) => {
  const [newKey, setNewKey] = useState('');
  const [newType, setNewType] = useState<QuestionType>('noul');
  const [saveName, setSaveName] = useState('');
  const [saveStatus, setSaveStatus] = useState<string | null>(null);

  const stateText =
    typeof draft.state === 'string' ? draft.state : JSON.stringify(draft.state, null, 2);

  const handleStateChange = (raw: string) => {
    let parsed: FixturePayload['state'] = raw;
    if (raw.trim().startsWith('{') || raw.trim().startsWith('[')) {
      try {
        parsed = JSON.parse(raw) as FixturePayload['state'];
      } catch {
        parsed = raw;
      }
    }
    onChangeDraft({ ...draft, state: parsed });
  };

  const handleAddQuestion = () => {
    const key = newKey.trim().replace(/\s+/g, '_');
    if (!key || draft.questions[key]) return;
    let spec: QuestionSpec;
    if (newType === 'noul') {
      spec = { type: 'noul', instructions: 'Does this payload indicate an anomaly?' };
    } else if (newType === 'choice') {
      spec = {
        type: 'choice',
        instructions: 'Which category fits best?',
        criteria: { primary: 'Primary factor', secondary: 'Secondary variance' },
      };
    } else {
      spec = {
        type: 'score',
        instructions: 'Rate severity across ordered levels.',
        criteria: ['Low', 'Moderate', 'Critical'],
      };
    }
    onChangeDraft({
      ...draft,
      questions: { ...draft.questions, [key]: spec },
    });
    setNewKey('');
  };

  const handleRemoveQuestion = (key: string) => {
    const next = { ...draft.questions };
    delete next[key];
    onChangeDraft({ ...draft, questions: next });
  };

  const handleQuestionInstructions = (key: string, instructions: string) => {
    const q = draft.questions[key];
    if (!q) return;
    onChangeDraft({
      ...draft,
      questions: { ...draft.questions, [key]: { ...q, instructions } },
    });
  };

  const handleQuestionCriteriaText = (key: string, raw: string) => {
    const q = draft.questions[key];
    if (!q) return;
    try {
      const parsed = JSON.parse(raw) as QuestionSpec['criteria'];
      onChangeDraft({
        ...draft,
        questions: { ...draft.questions, [key]: { ...q, criteria: parsed } },
      });
    } catch {
      // ignore partial JSON while typing
    }
  };

  const handleSave = async () => {
    const name = saveName.trim() || `custom_${Date.now()}`;
    try {
      await onSaveFixture(name);
      setSaveStatus(`Saved "${name}"`);
      setSaveName('');
      setTimeout(() => setSaveStatus(null), 2500);
    } catch (err) {
      setSaveStatus(err instanceof Error ? err.message : 'Save failed');
    }
  };

  return (
    <aside className="glass-panel left-drawer">
      <div className="panel-header">
        <span className="panel-title">
          <Sparkles size={14} /> Dynamic Fixture &amp; Prompt Studio
        </span>
      </div>

      <div className="panel-scroll">
        <div className="field-group">
          <label className="field-label">Execution Pipeline</label>
          <div className="segmented-row">
            <button
              type="button"
              className={`seg-btn ${executionMode === 'jevulator' ? 'active' : ''}`}
              onClick={() => onChangeMode('jevulator')}
            >
              Jevulator Decision
            </button>
            <button
              type="button"
              className={`seg-btn ${executionMode === 'decode' ? 'active' : ''}`}
              onClick={() => onChangeMode('decode')}
            >
              Streaming Decode
            </button>
          </div>
        </div>

        <div className="field-group toggle-row">
          <label className="field-label" htmlFor="chk-toggle">
            <Cpu size={13} /> <code>--ctx-checkpoints</code> Prefix Reuse
          </label>
          <input
            id="chk-toggle"
            type="checkbox"
            checked={ctxCheckpoints}
            onChange={(e) => onToggleCheckpoints(e.target.checked)}
          />
        </div>

        {executionMode === 'jevulator' ? (
          <>
            <div className="field-group">
              <label className="field-label">Loaded Fixture</label>
              <select
                className="dark-input"
                value={activeFixtureId}
                onChange={(e) => onSelectFixture(e.target.value)}
              >
                {fixtures.map((f) => (
                  <option key={f.id ?? f.name} value={f.id ?? ''}>
                    {f.name ?? f.id}
                  </option>
                ))}
              </select>
            </div>

            <div className="field-group">
              <label className="field-label">State Context (Prefix)</label>
              <textarea
                className="dark-textarea"
                rows={4}
                value={stateText}
                onChange={(e) => handleStateChange(e.target.value)}
              />
            </div>

            <div className="field-group">
              <div className="field-header-row">
                <label className="field-label">
                  Branch Questions ({Object.keys(draft.questions).length})
                </label>
              </div>
              <div className="question-list">
                {Object.entries(draft.questions).map(([key, q]) => (
                  <div key={key} className="question-card">
                    <div className="question-card-head">
                      <span className="q-key">{key}</span>
                      <span className={`q-badge q-${q.type}`}>{q.type}</span>
                      <button
                        type="button"
                        className="icon-btn"
                        title="Remove question"
                        onClick={() => handleRemoveQuestion(key)}
                      >
                        <Trash2 size={12} />
                      </button>
                    </div>
                    <input
                      className="dark-input compact"
                      value={q.instructions}
                      onChange={(e) => handleQuestionInstructions(key, e.target.value)}
                    />
                    {q.type !== 'noul' && (
                      <textarea
                        className="dark-textarea compact mono"
                        rows={2}
                        defaultValue={JSON.stringify(q.criteria ?? {})}
                        onBlur={(e) => handleQuestionCriteriaText(key, e.target.value)}
                      />
                    )}
                  </div>
                ))}
              </div>

              <div className="add-question-row">
                <input
                  className="dark-input compact"
                  placeholder="new_question_key"
                  value={newKey}
                  onChange={(e) => setNewKey(e.target.value)}
                />
                <select
                  className="dark-input compact"
                  value={newType}
                  onChange={(e) => setNewType(e.target.value as QuestionType)}
                >
                  <option value="noul">noul</option>
                  <option value="choice">choice</option>
                  <option value="score">score</option>
                </select>
                <button type="button" className="btn-secondary" onClick={handleAddQuestion}>
                  <Plus size={13} />
                </button>
              </div>
            </div>

            <div className="field-group save-row">
              <input
                className="dark-input compact"
                placeholder="Save fixture name..."
                value={saveName}
                onChange={(e) => setSaveName(e.target.value)}
              />
              <button type="button" className="btn-secondary" onClick={() => void handleSave()}>
                <Save size={13} /> Save
              </button>
            </div>
            {saveStatus && <div className="status-hint">{saveStatus}</div>}
          </>
        ) : (
          <div className="field-group">
            <label className="field-label">Decode Prompt</label>
            <textarea
              className="dark-textarea"
              rows={6}
              value={decodePrompt}
              onChange={(e) => onChangeDecodePrompt(e.target.value)}
            />
          </div>
        )}
      </div>

      <div className="panel-footer">
        <button
          type="button"
          className="btn-primary full-width"
          disabled={isRunning}
          onClick={onRun}
        >
          <Play size={14} />
          {isRunning ? 'Streaming Forward Pass...' : 'Run Forward Pass'}
        </button>
      </div>
    </aside>
  );
};
