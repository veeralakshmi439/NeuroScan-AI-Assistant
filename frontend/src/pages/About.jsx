import React, { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AlertTriangle, ShieldCheck } from 'lucide-react';
import { api } from '../services/api';

export function AboutPage() {
  const [info, setInfo] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    api
      .getModelInfo()
      .then(setInfo)
      .catch((err) => setError(err.message));
  }, []);

  if (error) {
    return <div className="banner banner-danger">Failed to load model information: {error}</div>;
  }

  if (!info) {
    return (
      <div className="card" style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <span className="spinner" /> Loading model &amp; dataset metadata...
      </div>
    );
  }

  const classDist = Object.entries(info.dataset_info.classes || {}).map(([name, count]) => ({
    name,
    count,
  }));
  const ev = info.evaluation;

  return (
    <div className="stack">
      <div className="card">
        <h2 className="card-title" style={{ marginBottom: 8 }}>
          Project Objective
        </h2>
        <p style={{ margin: 0, fontSize: 13.5, color: '#475569' }}>
          <strong>Neuro Scan AI</strong> supports radiologists in triaging and
          reviewing 2D brain MRI scans using a reproducible PyTorch transfer-learning pipeline
          trained in Google Colab and served via FastAPI.
        </p>
      </div>

      <div className="grid-2">
        <div className="card">
          <h2 className="card-title" style={{ marginBottom: 12 }}>
            Model Architecture
          </h2>
          <div className="kv-grid">
            <div className="kv-item">
              <div className="kv-label">Checkpoint Loaded</div>
              <div className="kv-value">{info.model_ready ? 'Yes' : 'No (Pending Training)'}</div>
            </div>
            <div className="kv-item">
              <div className="kv-label">Architecture</div>
              <div className="kv-value">{info.architecture || 'ResNet18 (default)'}</div>
            </div>
            <div className="kv-item">
              <div className="kv-label">Supported Task</div>
              <div className="kv-value" style={{ fontSize: 12.5 }}>
                4-Class Classification
              </div>
            </div>
            <div className="kv-item">
              <div className="kv-label">Classes</div>
              <div className="kv-value" style={{ fontSize: 12.5 }}>
                {info.classes.join(', ')}
              </div>
            </div>
          </div>
        </div>

        <div className="card">
          <h2 className="card-title" style={{ marginBottom: 12 }}>
            Dataset Summary (Inspected)
          </h2>
          <div style={{ width: '100%', height: 185 }}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={classDist} margin={{ top: 4, right: 12, left: 0, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" vertical={false} />
                <XAxis dataKey="name" fontSize={11} interval={0} />
                <YAxis fontSize={12} />
                <Tooltip />
                <Bar dataKey="count" fill="#1d4ed8" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
          <p style={{ margin: '8px 0 0', fontSize: 12, color: 'var(--text-muted)' }}>
            Total: <strong>{info.dataset_info.total_images.toLocaleString()}</strong> 2D JPEG images
            &middot; Patient IDs: <strong>None</strong> &middot; Segmentation masks:{' '}
            <strong>None</strong> &middot; License: {info.dataset_info.license}.
          </p>
        </div>
      </div>

      <div className="card">
        <h2 className="card-title" style={{ marginBottom: 10 }}>
          Test-Set Evaluation Metrics
        </h2>
        {!info.evaluation_available || !ev ? (
          <div className="banner banner-warning">
            <AlertTriangle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>
              No real evaluation metrics are present yet (<code>results/model_evaluation.json</code>{' '}
              not found). Run <code>ai/notebooks/03_model_training.ipynb</code> and{' '}
              <code>ai/notebooks/04_model_evaluation.ipynb</code> in Google Colab, then place the
              exported JSON in <code>results/</code>. Fabricated metrics are never displayed.
            </div>
          </div>
        ) : (
          <div className="stack">
            <div className="grid-4">
              <div className="kv-item">
                <div className="kv-label">Accuracy</div>
                <div className="kv-value">{(ev.accuracy * 100).toFixed(2)}%</div>
              </div>
              <div className="kv-item">
                <div className="kv-label">Macro Precision</div>
                <div className="kv-value">{(ev.precision_macro * 100).toFixed(2)}%</div>
              </div>
              <div className="kv-item">
                <div className="kv-label">Macro Recall</div>
                <div className="kv-value">{(ev.recall_macro * 100).toFixed(2)}%</div>
              </div>
              <div className="kv-item">
                <div className="kv-label">Macro F1</div>
                <div className="kv-value">{(ev.f1_macro * 100).toFixed(2)}%</div>
              </div>
            </div>
            <p style={{ margin: 0, fontSize: 12.5, color: 'var(--text-muted)' }}>
              Evaluated on {ev.test_samples} held-out test images ({ev.architecture}, epoch{' '}
              {ev.checkpoint_epoch ?? 'N/A'}). Note: {ev.split_note}
            </p>
          </div>
        )}
      </div>

      <div className="card">
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 10 }}>
          <ShieldCheck size={18} color="#047857" />
          <h2 className="card-title">Limitations &amp; Human Oversight</h2>
        </div>
        <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13, color: '#475569' }}>
          {info.limitations.map((lim, i) => (
            <li key={i} style={{ marginBottom: 5 }}>
              {lim}
            </li>
          ))}
        </ul>
        <p style={{ margin: '12px 0 0', fontSize: 13, color: '#0f172a', fontWeight: 500 }}>
          This assistant does not replace radiologist judgement. Model outputs are decision-support
          signals only and must never be treated as confirmed medical diagnoses.
        </p>
      </div>
    </div>
  );
}
