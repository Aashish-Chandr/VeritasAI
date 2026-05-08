export interface DetectionResult {
  confidence_score: number;
  label: 'real' | 'deepfake';
  duration_ms: number;
}

export interface LoopState {
  state: 'idle' | 'retraining' | 'canary' | 'failed';
  updated_at: string;
  details?: string | null;
}

export interface HealthResponse {
  status: string;
  loop_state: LoopState;
}

export interface MetricSample {
  time: string;
  value: number;
}
