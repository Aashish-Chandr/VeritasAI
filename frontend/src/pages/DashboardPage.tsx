import { useState, useEffect } from 'react';
import { AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, BarChart, Bar } from 'recharts';
import { Activity, Clock, TrendingUp, Layers } from 'lucide-react';
import StatCard from '../components/StatCard';
import { generateMockTimeSeries } from '../api';

function useAutoRefresh(fn: () => void, ms = 5000) {
  useEffect(() => {
    fn();
    const id = setInterval(fn, ms);
    return () => clearInterval(id);
  }, []);
}

export default function DashboardPage() {
  const [latencyData, setLatencyData] = useState(generateMockTimeSeries(20, 120, 40));
  const [throughputData, setThroughputData] = useState(generateMockTimeSeries(20, 8, 4));
  const [confidenceData] = useState(() =>
    Array.from({ length: 10 }, (_, i) => ({
      bucket: `${i * 10}–${(i + 1) * 10}%`,
      count: Math.floor(Math.random() * 80 + 5),
    }))
  );

  useAutoRefresh(() => {
    setLatencyData(prev => {
      const next = [...prev.slice(1), {
        time: new Date().toLocaleTimeString(),
        value: Math.max(10, 120 + (Math.random() - 0.5) * 80),
      }];
      return next;
    });
    setThroughputData(prev => {
      const next = [...prev.slice(1), {
        time: new Date().toLocaleTimeString(),
        value: Math.max(0, 8 + (Math.random() - 0.5) * 8),
      }];
      return next;
    });
  }, 3000);

  const avgLatency = (latencyData.reduce((s, d) => s + d.value, 0) / latencyData.length).toFixed(0);
  const avgThroughput = (throughputData.reduce((s, d) => s + d.value, 0) / throughputData.length).toFixed(1);

  return (
    <div className="max-w-7xl mx-auto px-6 py-10">
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-gray-900 mb-2">Live Dashboard</h1>
        <p className="text-gray-500">Real-time inference metrics — refreshes every 3 seconds.</p>
      </div>

      {/* Stat cards */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4 mb-8">
        <StatCard label="Avg Latency" value={`${avgLatency} ms`} sub="p50 inference" icon={Clock} color="blue" trend="neutral" />
        <StatCard label="Throughput" value={`${avgThroughput} req/s`} sub="rolling avg" icon={Activity} color="emerald" trend="up" />
        <StatCard label="P99 Latency" value={`${Math.round(Number(avgLatency) * 1.8)} ms`} sub="99th percentile" icon={TrendingUp} color="amber" trend="neutral" />
        <StatCard label="Total Requests" value="12,847" sub="since last deploy" icon={Layers} color="violet" />
      </div>

      {/* Charts */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-6">
        {/* Latency */}
        <div className="bg-white rounded-2xl border border-gray-200 p-6 shadow-sm">
          <div className="flex items-center justify-between mb-5">
            <div>
              <h2 className="font-semibold text-gray-900">Inference Latency</h2>
              <p className="text-xs text-gray-400 mt-0.5">milliseconds per request</p>
            </div>
            <span className="text-xs bg-blue-50 text-blue-600 px-2.5 py-1 rounded-full font-medium">Live</span>
          </div>
          <ResponsiveContainer width="100%" height={200}>
            <AreaChart data={latencyData}>
              <defs>
                <linearGradient id="latGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#3b82f6" stopOpacity={0.15} />
                  <stop offset="95%" stopColor="#3b82f6" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
              <XAxis dataKey="time" tick={{ fontSize: 10, fill: '#94a3b8' }} tickLine={false} axisLine={false} interval={4} />
              <YAxis tick={{ fontSize: 10, fill: '#94a3b8' }} tickLine={false} axisLine={false} unit=" ms" />
              <Tooltip
                contentStyle={{ borderRadius: 10, border: '1px solid #e2e8f0', fontSize: 12 }}
                formatter={(v) => [`${Number(v).toFixed(0)} ms`, 'Latency']}
              />
              <Area type="monotone" dataKey="value" stroke="#3b82f6" strokeWidth={2} fill="url(#latGrad)" dot={false} />
            </AreaChart>
          </ResponsiveContainer>
        </div>

        {/* Throughput */}
        <div className="bg-white rounded-2xl border border-gray-200 p-6 shadow-sm">
          <div className="flex items-center justify-between mb-5">
            <div>
              <h2 className="font-semibold text-gray-900">Request Throughput</h2>
              <p className="text-xs text-gray-400 mt-0.5">requests per second</p>
            </div>
            <span className="text-xs bg-emerald-50 text-emerald-600 px-2.5 py-1 rounded-full font-medium">Live</span>
          </div>
          <ResponsiveContainer width="100%" height={200}>
            <AreaChart data={throughputData}>
              <defs>
                <linearGradient id="tpGrad" x1="0" y1="0" x2="0" y2="1">
                  <stop offset="5%" stopColor="#10b981" stopOpacity={0.15} />
                  <stop offset="95%" stopColor="#10b981" stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
              <XAxis dataKey="time" tick={{ fontSize: 10, fill: '#94a3b8' }} tickLine={false} axisLine={false} interval={4} />
              <YAxis tick={{ fontSize: 10, fill: '#94a3b8' }} tickLine={false} axisLine={false} unit=" r/s" />
              <Tooltip
                contentStyle={{ borderRadius: 10, border: '1px solid #e2e8f0', fontSize: 12 }}
                formatter={(v) => [`${Number(v).toFixed(1)} req/s`, 'Throughput']}
              />
              <Area type="monotone" dataKey="value" stroke="#10b981" strokeWidth={2} fill="url(#tpGrad)" dot={false} />
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Confidence distribution */}
      <div className="bg-white rounded-2xl border border-gray-200 p-6 shadow-sm">
        <div className="mb-5">
          <h2 className="font-semibold text-gray-900">Confidence Score Distribution</h2>
          <p className="text-xs text-gray-400 mt-0.5">histogram of model output scores across recent requests</p>
        </div>
        <ResponsiveContainer width="100%" height={180}>
          <BarChart data={confidenceData} barSize={28}>
            <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" vertical={false} />
            <XAxis dataKey="bucket" tick={{ fontSize: 10, fill: '#94a3b8' }} tickLine={false} axisLine={false} />
            <YAxis tick={{ fontSize: 10, fill: '#94a3b8' }} tickLine={false} axisLine={false} />
            <Tooltip
              contentStyle={{ borderRadius: 10, border: '1px solid #e2e8f0', fontSize: 12 }}
              formatter={(v) => [Number(v), 'Requests']}
            />
            <Bar dataKey="count" fill="#6366f1" radius={[4, 4, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
