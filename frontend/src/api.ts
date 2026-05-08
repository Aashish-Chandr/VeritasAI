import type { DetectionResult, HealthResponse } from './types';

const BASE = '/api';

export async function detectMedia(file: File): Promise<DetectionResult> {
  const form = new FormData();
  form.append('file', file);
  const res = await fetch(`${BASE}/detect`, { method: 'POST', body: form });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status}: ${text}`);
  }
  return res.json();
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${BASE}/health`);
  if (!res.ok) throw new Error('Health check failed');
  return res.json();
}

// Mock metrics since Prometheus scraping requires a separate setup
export function generateMockTimeSeries(points = 20, base = 50, variance = 20) {
  return Array.from({ length: points }, (_, i) => ({
    time: new Date(Date.now() - (points - i) * 15000).toLocaleTimeString(),
    value: Math.max(0, base + (Math.random() - 0.5) * variance * 2),
  }));
}
