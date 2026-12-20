export type QuestionType = 'noul' | 'choice' | 'score';

export interface QuestionSpec {
  type: QuestionType;
  instructions: string;
  criteria?: Record<string, string> | string[];
}

export interface FixturePayload {
  id?: string;
  name?: string;
  description?: string;
  state: string | Array<Record<string, unknown>> | Record<string, unknown>;
  questions: Record<string, QuestionSpec>;
}

export type ForwardPassEventKind =
  | 'run_started'
  | 'stdout_line'
  | 'prefill_chunk'
  | 'checkpoint_event'
  | 'branch_probe'
  | 'decode_token'
  | 'run_completed'
  | 'run_error';

export interface ForwardPassEvent {
  seq: number;
  timestamp_ms: number;
  kind: ForwardPassEventKind;
  data: Record<string, unknown>;
}

export interface JevTrace {
  trace_id: string;
  created_at: string;
  source_mode: 'mock' | 'live';
  execution_mode: 'jevulator' | 'decode';
  ctx_checkpoints: boolean;
  model_meta: Record<string, unknown>;
  request: Record<string, unknown>;
  events: ForwardPassEvent[];
  result: Record<string, unknown>;
}

export interface TraceSummary {
  trace_id: string;
  created_at: string;
  source_mode: string;
  execution_mode: string;
  ctx_checkpoints: boolean;
  event_count: number;
  total_ms?: number;
}

export interface QuestionDiff {
  type: string | null;
  prob_deltas: Record<string, number>;
  confidence_a?: number | null;
  confidence_b?: number | null;
  confidence_delta?: number | null;
  score_a?: number | null;
  score_b?: number | null;
  score_delta?: number | null;
  winner_a?: string | null;
  winner_b?: string | null;
  winner_changed: boolean;
}

export interface TraceDiff {
  trace_a_id: string;
  trace_b_id: string;
  prefill_ms_delta: number;
  total_ms_delta: number;
  reused_tokens_delta: number;
  questions: Record<string, QuestionDiff>;
}

export type CameraPreset =
  | 'panorama'
  | 'prefill'
  | 'nucleus'
  | 'branches'
  | 'decode'
  | 'micro';
