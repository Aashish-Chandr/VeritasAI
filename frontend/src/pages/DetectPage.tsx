import { useState, useCallback, useRef } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Upload, FileVideo, Image, AlertTriangle, CheckCircle2, Clock, Zap, X } from 'lucide-react';
import { detectMedia } from '../api';
import type { DetectionResult } from '../types';

export default function DetectPage() {
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [dragging, setDragging] = useState(false);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<DetectionResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFile = (f: File) => {
    setFile(f);
    setResult(null);
    setError(null);
    if (f.type.startsWith('image/')) {
      setPreview(URL.createObjectURL(f));
    } else {
      setPreview(null);
    }
  };

  const onDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const f = e.dataTransfer.files[0];
    if (f) handleFile(f);
  }, []);

  const onSubmit = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    try {
      const res = await detectMedia(file);
      setResult(res);
    } catch (err: unknown) {
      const raw = err instanceof Error ? err.message : 'Detection failed';
      // Translate network/proxy errors into a friendly message
      const isNetworkError =
        raw.includes('502') ||
        raw.includes('503') ||
        raw.includes('Failed to fetch') ||
        raw.includes('NetworkError') ||
        raw.includes('ERR_');
      setError(
        isNetworkError
          ? 'Backend server is not running. Start the API with: uvicorn src.api.app:app --port 8000'
          : raw
      );
    } finally {
      setLoading(false);
    }
  };

  const reset = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
    setError(null);
  };

  const isDeepfake = result?.label === 'deepfake';
  const score = result ? Math.round(result.confidence_score * 100) : 0;

  return (
    <div className="max-w-4xl mx-auto px-6 py-10">
      {/* Header */}
      <div className="mb-8">
        <h1 className="text-3xl font-bold text-gray-900 mb-2">Deepfake Detection</h1>
        <p className="text-gray-500">Upload an image or video to analyze it with our AI model.</p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Upload zone */}
        <div>
          <div
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={onDrop}
            onClick={() => !file && inputRef.current?.click()}
            className={`relative rounded-2xl border-2 border-dashed transition-all duration-200 cursor-pointer overflow-hidden
              ${dragging ? 'border-blue-400 bg-blue-50' : file ? 'border-gray-200 bg-gray-50 cursor-default' : 'border-gray-300 bg-white hover:border-blue-400 hover:bg-blue-50/30'}
            `}
            style={{ minHeight: 280 }}
          >
            <input
              ref={inputRef}
              type="file"
              accept="image/*,video/*"
              className="hidden"
              onChange={(e) => e.target.files?.[0] && handleFile(e.target.files[0])}
            />

            {!file ? (
              <div className="flex flex-col items-center justify-center h-full py-16 px-6 text-center">
                <div className="w-14 h-14 rounded-2xl bg-blue-100 flex items-center justify-center mb-4">
                  <Upload size={24} className="text-blue-600" />
                </div>
                <p className="font-semibold text-gray-700 mb-1">Drop your file here</p>
                <p className="text-sm text-gray-400">or click to browse</p>
                <div className="flex gap-3 mt-5">
                  {[['image/*', 'Images', Image], ['video/*', 'Videos', FileVideo]].map(([, label, Icon]) => (
                    <span key={label as string} className="flex items-center gap-1.5 text-xs text-gray-400 bg-gray-100 px-3 py-1.5 rounded-full">
                      {/* eslint-disable-next-line @typescript-eslint/no-explicit-any */}
                      {(() => { const I = Icon as any; return <I size={12} />; })()}
                      {label as string}
                    </span>
                  ))}
                </div>
              </div>
            ) : (
              <div className="relative">
                {preview ? (
                  <img src={preview} alt="preview" className="w-full object-cover rounded-2xl" style={{ maxHeight: 280 }} />
                ) : (
                  <div className="flex flex-col items-center justify-center py-16">
                    <FileVideo size={40} className="text-blue-500 mb-3" />
                    <p className="font-medium text-gray-700 text-sm">{file.name}</p>
                    <p className="text-xs text-gray-400 mt-1">{(file.size / 1024 / 1024).toFixed(2)} MB</p>
                  </div>
                )}
                <button
                  onClick={(e) => { e.stopPropagation(); reset(); }}
                  className="absolute top-3 right-3 w-7 h-7 rounded-full bg-white/90 shadow flex items-center justify-center hover:bg-white transition-colors"
                >
                  <X size={14} className="text-gray-600" />
                </button>
              </div>
            )}
          </div>

          {file && !result && (
            <motion.button
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              onClick={onSubmit}
              disabled={loading}
              className="mt-4 w-full py-3 rounded-xl bg-blue-600 text-white font-semibold text-sm hover:bg-blue-700 disabled:opacity-60 disabled:cursor-not-allowed transition-colors flex items-center justify-center gap-2"
            >
              {loading ? (
                <>
                  <span className="w-4 h-4 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                  Analyzing…
                </>
              ) : (
                <>
                  <Zap size={16} />
                  Run Detection
                </>
              )}
            </motion.button>
          )}
        </div>

        {/* Result panel */}
        <div>
          <AnimatePresence mode="wait">
            {!result && !error && (
              <motion.div
                key="empty"
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                exit={{ opacity: 0 }}
                className="h-full rounded-2xl border border-gray-200 bg-gray-50 flex flex-col items-center justify-center py-16 text-center px-6"
              >
                <div className="w-12 h-12 rounded-2xl bg-gray-200 flex items-center justify-center mb-3">
                  <Zap size={20} className="text-gray-400" />
                </div>
                <p className="text-sm font-medium text-gray-500">Results will appear here</p>
                <p className="text-xs text-gray-400 mt-1">Upload a file and run detection</p>
              </motion.div>
            )}

            {error && (
              <motion.div
                key="error"
                initial={{ opacity: 0, scale: 0.97 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0 }}
                className="rounded-2xl border border-amber-200 bg-amber-50 p-6"
              >
                <div className="flex items-center gap-3 mb-2">
                  <AlertTriangle size={20} className="text-amber-500" />
                  <p className="font-semibold text-amber-700">Cannot Reach Backend</p>
                </div>
                <p className="text-sm text-amber-700 mb-3">{error}</p>
                <button
                  onClick={() => { setError(null); }}
                  className="text-xs text-amber-600 underline underline-offset-2 hover:text-amber-800"
                >
                  Dismiss
                </button>
              </motion.div>
            )}

            {result && (
              <motion.div
                key="result"
                initial={{ opacity: 0, scale: 0.97 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0 }}
                className={`rounded-2xl border p-6 ${isDeepfake ? 'border-rose-200 bg-rose-50' : 'border-emerald-200 bg-emerald-50'}`}
              >
                {/* Verdict */}
                <div className="flex items-center gap-3 mb-5">
                  {isDeepfake
                    ? <AlertTriangle size={22} className="text-rose-500" />
                    : <CheckCircle2 size={22} className="text-emerald-500" />
                  }
                  <div>
                    <p className={`text-lg font-bold ${isDeepfake ? 'text-rose-700' : 'text-emerald-700'}`}>
                      {isDeepfake ? 'Deepfake Detected' : 'Authentic Media'}
                    </p>
                    <p className="text-xs text-gray-500">Classification result</p>
                  </div>
                </div>

                {/* Confidence meter */}
                <div className="mb-5">
                  <div className="flex justify-between text-xs text-gray-500 mb-1.5">
                    <span>Confidence Score</span>
                    <span className="font-semibold text-gray-700">{score}%</span>
                  </div>
                  <div className="h-3 rounded-full bg-gray-200 overflow-hidden">
                    <motion.div
                      initial={{ width: 0 }}
                      animate={{ width: `${score}%` }}
                      transition={{ duration: 0.8, ease: 'easeOut' }}
                      className={`h-full rounded-full ${isDeepfake ? 'bg-rose-500' : 'bg-emerald-500'}`}
                    />
                  </div>
                  <div className="flex justify-between text-xs text-gray-400 mt-1">
                    <span>Real</span>
                    <span>Deepfake</span>
                  </div>
                </div>

                {/* Meta */}
                <div className="grid grid-cols-2 gap-3">
                  <div className="bg-white/70 rounded-xl p-3">
                    <p className="text-xs text-gray-400 mb-0.5">Label</p>
                    <p className="text-sm font-semibold text-gray-800 capitalize">{result.label}</p>
                  </div>
                  <div className="bg-white/70 rounded-xl p-3">
                    <div className="flex items-center gap-1 text-xs text-gray-400 mb-0.5">
                      <Clock size={11} /> Inference time
                    </div>
                    <p className="text-sm font-semibold text-gray-800">{result.duration_ms.toFixed(1)} ms</p>
                  </div>
                </div>

                <button
                  onClick={reset}
                  className="mt-4 w-full py-2.5 rounded-xl border border-gray-300 bg-white text-sm font-medium text-gray-600 hover:bg-gray-50 transition-colors"
                >
                  Analyze Another File
                </button>
              </motion.div>
            )}
          </AnimatePresence>
        </div>
      </div>
    </div>
  );
}
