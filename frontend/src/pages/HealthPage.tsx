import { useState, useEffect } from 'react';
import { motion } from 'framer-motion';
import { RefreshCw, Server, Database, Activity, Cpu, CheckCircle2, XCircle, AlertTriangle } from 'lucide-react';
import { fetchHealth } from '../api';
import type { HealthResponse } from '../types';

interface ServiceStatus {
  name: string;
  status: 'healthy' | 'degraded' | 'down';
  latency?: string;
  icon: typeof Server;
}

const MOCK_SERVICES: ServiceStatus[] = [
  { name: 'Inference API',    status: 'healthy',  latency: '12 ms',  icon: Server },
  { name: 'MLflow Registry',  status: 'healthy',  latency: '45 ms',  icon: Database },
  { name: 'Drift Monitor',    status: 'healthy',  latency: '8 ms',   icon: Activity },
  { name: 'Redis (Idempotency)', status: 'healthy', latency: '2 ms', icon: Cpu },
  { name: 'Prometheus',       status: 'healthy',  latency: '15 ms',  icon: Activity },
  { name: 'Airflow',          status: 'degraded', latency: '—',      icon: Server },
];

function StatusBadge({ status }: { status: ServiceStatus['status'] }) {
  const map = {
    healthy:  { icon: CheckCircle2, cls: 'text-emerald-600 bg-emerald-50 border-emerald-200' },
    degraded: { icon: AlertTriangle, cls: 'text-amber-600 bg-amber-50 border-amber-200' },
    down:     { icon: XCircle, cls: 'text-rose-600 bg-rose-50 border-rose-200' },
  };
  const { icon: Icon, cls } = map[status];
  return (
    <span className={`inline-flex items-center gap-1.5 text-xs font-medium px-2.5 py-1 rounded-full border ${cls}`}>
      <Icon size={11} />
      {status.charAt(0).toUpperCase() + status.slice(1)}
    </span>
  );
}

export default function HealthPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [lastCheck, setLastCheck] = useState<Date | null>(null);

  const check = async () => {
    setLoading(true);
    try {
      const h = await fetchHealth();
      setHealth(h);
      setLastCheck(new Date());
    } catch {
      // API unreachable — not a hard error, just show offline state
      setHealth(null);
      setLastCheck(new Date());
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { check(); const id = setInterval(check, 15000); return () => clearInterval(id); }, []);

  const healthy = MOCK_SERVICES.filter(s => s.status === 'healthy').length;
  const total = MOCK_SERVICES.length;
  const apiOnline = health !== null;

  return (
    <div className="max-w-7xl mx-auto px-6 py-10">
      <div className="flex items-start justify-between mb-8">
        <div>
          <h1 className="text-3xl font-bold text-gray-900 mb-2">System Health</h1>
          <p className="text-gray-500">Live status of all platform services and components.</p>
        </div>
        <button
          onClick={check}
          disabled={loading}
          className="flex items-center gap-2 px-4 py-2 rounded-xl border border-gray-200 bg-white text-sm font-medium text-gray-600 hover:bg-gray-50 transition-colors disabled:opacity-50"
        >
          <RefreshCw size={14} className={loading ? 'animate-spin' : ''} />
          Check Now
        </button>
      </div>

      {/* Overall status banner */}
      <motion.div
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        className={`rounded-2xl border p-5 mb-6 flex items-center gap-4 ${
          !apiOnline
            ? 'bg-gray-50 border-gray-200'
            : healthy === total
              ? 'bg-emerald-50 border-emerald-200'
              : 'bg-amber-50 border-amber-200'
        }`}
      >
        {!apiOnline
          ? <Server size={24} className="text-gray-400 shrink-0" />
          : healthy === total
            ? <CheckCircle2 size={24} className="text-emerald-500 shrink-0" />
            : <AlertTriangle size={24} className="text-amber-500 shrink-0" />
        }
        <div>
          <p className={`font-semibold ${!apiOnline ? 'text-gray-600' : healthy === total ? 'text-emerald-700' : 'text-amber-700'}`}>
            {!apiOnline
              ? 'Backend Offline — Start the API server to see live data'
              : healthy === total
                ? 'All Systems Operational'
                : `${total - healthy} Service(s) Degraded`}
          </p>
          <p className="text-xs text-gray-400 mt-0.5">
            {lastCheck
              ? `Last checked: ${lastCheck.toLocaleTimeString()} · Service grid shows expected configuration`
              : 'Checking…'}
            {health && ` · Loop state: ${health.loop_state.state}`}
          </p>
        </div>
        <div className="ml-auto text-right">
          <p className="text-2xl font-bold text-gray-900">{apiOnline ? `${healthy}/${total}` : '—'}</p>
          <p className="text-xs text-gray-400">services healthy</p>
        </div>
      </motion.div>

      {/* API health card */}
      {health && (
        <div className="bg-white rounded-2xl border border-gray-200 p-6 shadow-sm mb-6">
          <h2 className="font-semibold text-gray-900 mb-4">API Health Response</h2>
          <div className="grid grid-cols-2 gap-4">
            <div className="bg-gray-50 rounded-xl p-4">
              <p className="text-xs text-gray-400 mb-1">Status</p>
              <p className="font-semibold text-gray-800 capitalize">{health.status}</p>
            </div>
            <div className="bg-gray-50 rounded-xl p-4">
              <p className="text-xs text-gray-400 mb-1">Loop State</p>
              <p className="font-semibold text-gray-800 capitalize">{health.loop_state.state}</p>
            </div>
            <div className="bg-gray-50 rounded-xl p-4 col-span-2">
              <p className="text-xs text-gray-400 mb-1">Last Updated</p>
              <p className="font-semibold text-gray-800">{new Date(health.loop_state.updated_at).toLocaleString()}</p>
            </div>
          </div>
        </div>
      )}

      {/* Services grid */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
        {MOCK_SERVICES.map((svc, i) => (
          <motion.div
            key={svc.name}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: i * 0.05 }}
            className="bg-white rounded-2xl border border-gray-200 p-5 shadow-sm hover:shadow-md transition-shadow"
          >
            <div className="flex items-start justify-between mb-3">
              <div className="w-9 h-9 rounded-xl bg-gray-100 flex items-center justify-center">
                <svc.icon size={16} className="text-gray-500" />
              </div>
              <StatusBadge status={svc.status} />
            </div>
            <p className="font-semibold text-gray-900 text-sm">{svc.name}</p>
            {svc.latency && (
              <p className="text-xs text-gray-400 mt-1">Response: {svc.latency}</p>
            )}
          </motion.div>
        ))}
      </div>
    </div>
  );
}
