import { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { RefreshCw, AlertTriangle, CheckCircle2, Loader2, XCircle, ArrowRight, Bell } from 'lucide-react';
import { fetchHealth } from '../api';
import type { LoopState } from '../types';

const STATE_CONFIG = {
  idle:        { color: 'emerald', label: 'Idle',        desc: 'System is healthy, monitoring for drift.',       icon: CheckCircle2 },
  retraining:  { color: 'blue',    label: 'Retraining',  desc: 'Drift detected — retraining pipeline running.',  icon: Loader2 },
  canary:      { color: 'amber',   label: 'Canary',      desc: 'New model under canary evaluation.',             icon: AlertTriangle },
  failed:      { color: 'rose',    label: 'Failed',      desc: 'A stage failed — human review required.',        icon: XCircle },
} as const;

const TRANSITIONS = [
  { from: 'idle',       to: 'retraining', event: 'DriftAlert',        label: 'Drift detected' },
  { from: 'retraining', to: 'canary',     event: 'StagingPromotion',  label: 'Model promoted to Staging' },
  { from: 'canary',     to: 'idle',       event: 'CanaryPromotion',   label: 'Canary promoted to Production' },
  { from: 'any',        to: 'failed',     event: 'StageError',        label: 'Stage error' },
];

const MOCK_ALERTS = [
  { id: 1, time: '14:32:01', type: 'drift',    msg: 'PSI exceeded threshold (0.28 > 0.20)' },
  { id: 2, time: '14:31:45', type: 'info',     msg: 'Drift window evaluated — 1000 samples' },
  { id: 3, time: '14:30:12', type: 'success',  msg: 'Canary promoted — error rate 0.3%' },
  { id: 4, time: '14:28:55', type: 'info',     msg: 'Retraining pipeline completed (AUC 0.93)' },
  { id: 5, time: '14:15:00', type: 'drift',    msg: 'JS divergence spike detected (0.19)' },
];

export default function MLOpsPage() {
  const [loopState, setLoopState] = useState<LoopState>({ state: 'idle', updated_at: new Date().toISOString() });
  const [loading, setLoading] = useState(false);
  const [lastFetch, setLastFetch] = useState<Date | null>(null);

  const refresh = async () => {
    setLoading(true);
    try {
      const h = await fetchHealth();
      setLoopState(h.loop_state);
      setLastFetch(new Date());
    } catch {
      // keep previous state
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { refresh(); const id = setInterval(refresh, 10000); return () => clearInterval(id); }, []);

  const cfg = STATE_CONFIG[loopState.state];
  const Icon = cfg.icon;

  const colorClasses = {
    emerald: { ring: 'ring-emerald-200', bg: 'bg-emerald-50', text: 'text-emerald-700', dot: 'bg-emerald-400', badge: 'bg-emerald-100 text-emerald-700' },
    blue:    { ring: 'ring-blue-200',    bg: 'bg-blue-50',    text: 'text-blue-700',    dot: 'bg-blue-400',    badge: 'bg-blue-100 text-blue-700' },
    amber:   { ring: 'ring-amber-200',   bg: 'bg-amber-50',   text: 'text-amber-700',   dot: 'bg-amber-400',   badge: 'bg-amber-100 text-amber-700' },
    rose:    { ring: 'ring-rose-200',    bg: 'bg-rose-50',    text: 'text-rose-700',    dot: 'bg-rose-400',    badge: 'bg-rose-100 text-rose-700' },
  }[cfg.color];

  return (
    <div className="max-w-7xl mx-auto px-6 py-10">
      <div className="flex items-start justify-between mb-8">
        <div>
          <h1 className="text-3xl font-bold text-gray-900 mb-2">MLOps Self-Healing Loop</h1>
          <p className="text-gray-500">Autonomous drift detection → retraining → canary deployment pipeline.</p>
        </div>
        <button
          onClick={refresh}
          disabled={loading}
          className="flex items-center gap-2 px-4 py-2 rounded-xl border border-gray-200 bg-white text-sm font-medium text-gray-600 hover:bg-gray-50 transition-colors disabled:opacity-50"
        >
          <RefreshCw size={14} className={loading ? 'animate-spin' : ''} />
          Refresh
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        {/* Current state */}
        <div className="lg:col-span-1">
          <AnimatePresence mode="wait">
            <motion.div
              key={loopState.state}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -8 }}
              className={`rounded-2xl border ring-2 ${colorClasses.ring} ${colorClasses.bg} p-6`}
            >
              <div className="flex items-center gap-3 mb-4">
                <div className={`w-3 h-3 rounded-full ${colorClasses.dot} ${loopState.state === 'retraining' ? 'animate-pulse' : ''}`} />
                <span className={`text-xs font-semibold uppercase tracking-wider ${colorClasses.text}`}>Current State</span>
              </div>
              <div className="flex items-center gap-3 mb-3">
                <Icon size={28} className={`${colorClasses.text} ${loopState.state === 'retraining' ? 'animate-spin' : ''}`} />
                <h2 className={`text-2xl font-bold ${colorClasses.text}`}>{cfg.label}</h2>
              </div>
              <p className="text-sm text-gray-600 mb-4">{cfg.desc}</p>
              <div className="text-xs text-gray-400">
                Updated: {new Date(loopState.updated_at).toLocaleTimeString()}
              </div>
              {lastFetch && (
                <div className="text-xs text-gray-400 mt-1">
                  Fetched: {lastFetch.toLocaleTimeString()}
                </div>
              )}
            </motion.div>
          </AnimatePresence>

          {/* State machine diagram */}
          <div className="mt-4 bg-white rounded-2xl border border-gray-200 p-5 shadow-sm">
            <h3 className="text-sm font-semibold text-gray-700 mb-4">State Transitions</h3>
            <div className="space-y-2">
              {TRANSITIONS.map((t, i) => (
                <div key={i} className="flex items-center gap-2 text-xs text-gray-500">
                  <span className="font-medium text-gray-700 w-20 shrink-0 capitalize">{t.from}</span>
                  <ArrowRight size={12} className="text-gray-300 shrink-0" />
                  <span className="font-medium text-gray-700 w-20 shrink-0 capitalize">{t.to}</span>
                  <span className="text-gray-400 truncate">{t.label}</span>
                </div>
              ))}
            </div>
          </div>
        </div>

        {/* Alert feed */}
        <div className="lg:col-span-2">
          <div className="bg-white rounded-2xl border border-gray-200 shadow-sm overflow-hidden">
            <div className="flex items-center justify-between px-6 py-4 border-b border-gray-100">
              <div className="flex items-center gap-2">
                <Bell size={16} className="text-gray-500" />
                <h2 className="font-semibold text-gray-900">Alert Feed</h2>
              </div>
              <span className="text-xs bg-gray-100 text-gray-500 px-2.5 py-1 rounded-full">Last 5 events</span>
            </div>
            <div className="divide-y divide-gray-50">
              {MOCK_ALERTS.map((alert) => (
                <div key={alert.id} className="flex items-start gap-4 px-6 py-4 hover:bg-gray-50/50 transition-colors">
                  <div className={`mt-0.5 w-2 h-2 rounded-full shrink-0 ${
                    alert.type === 'drift' ? 'bg-amber-400' :
                    alert.type === 'success' ? 'bg-emerald-400' : 'bg-blue-400'
                  }`} />
                  <div className="flex-1 min-w-0">
                    <p className="text-sm text-gray-700">{alert.msg}</p>
                    <p className="text-xs text-gray-400 mt-0.5">{alert.time}</p>
                  </div>
                  <span className={`text-xs px-2 py-0.5 rounded-full font-medium shrink-0 ${
                    alert.type === 'drift' ? 'bg-amber-100 text-amber-700' :
                    alert.type === 'success' ? 'bg-emerald-100 text-emerald-700' : 'bg-blue-100 text-blue-700'
                  }`}>
                    {alert.type}
                  </span>
                </div>
              ))}
            </div>
          </div>

          {/* Pipeline stages */}
          <div className="mt-4 bg-white rounded-2xl border border-gray-200 p-6 shadow-sm">
            <h3 className="font-semibold text-gray-900 mb-4">Pipeline Stages</h3>
            <div className="flex items-center gap-2">
              {['Drift Monitor', 'Alert Manager', 'Retraining', 'Evaluation', 'Canary Deploy', 'Production'].map((stage, i, arr) => (
                <div key={stage} className="flex items-center gap-2">
                  <div className={`px-3 py-1.5 rounded-lg text-xs font-medium border ${
                    i < 2 ? 'bg-emerald-50 border-emerald-200 text-emerald-700' :
                    i === 2 && loopState.state === 'retraining' ? 'bg-blue-50 border-blue-200 text-blue-700' :
                    i === 4 && loopState.state === 'canary' ? 'bg-amber-50 border-amber-200 text-amber-700' :
                    'bg-gray-50 border-gray-200 text-gray-500'
                  }`}>
                    {stage}
                  </div>
                  {i < arr.length - 1 && <ArrowRight size={12} className="text-gray-300 shrink-0" />}
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
