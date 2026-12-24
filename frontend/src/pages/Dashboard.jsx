import React from 'react';
import {
  AlertTriangle,
  ArrowRight,
  FileSearch,
  RefreshCw,
  Upload,
} from 'lucide-react';
import { EmptyState } from '../components/EmptyState';
import { ReviewStatusBadge } from '../components/StatusBadge';

export function DashboardPage({
  health,
  healthError,
  onRefreshHealth,
  history,
  onNavigate,
  onOpenResult,
}) {
  const flaggedCount = history.filter((h) => h.status === 'flagged_for_review').length;

  return (
    <div className="stack">
      {healthError && (
        <div className="banner banner-danger">
          <AlertTriangle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
          <div style={{ flex: 1 }}>
            <strong>Cannot reach FastAPI backend.</strong> {healthError} Ensure the backend is
            running on port 8000.
          </div>
          <button type="button" className="btn btn-secondary btn-sm" onClick={onRefreshHealth}>
            <RefreshCw size={14} /> Retry
          </button>
        </div>
      )}

      {!healthError && health && !health.model_ready && (
        <div className="banner banner-warning">
          <AlertTriangle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
          <div style={{ flex: 1 }}>
            <strong>Model weights not loaded.</strong> {health.model_error} Upload validation is
            available, but real AI inference requires placing <code>best_model.pt</code> in{' '}
            <code>model_weights/</code>.
          </div>
          <button type="button" className="btn btn-secondary btn-sm" onClick={onRefreshHealth}>
            <RefreshCw size={14} /> Recheck
          </button>
        </div>
      )}

      <div className="grid-3">
        <div className="card stat-card">
          <div className="stat-label">Total Scans Analyzed</div>
          <div className="stat-value">{history.length}</div>
          <div className="stat-meta">Recorded in local history</div>
        </div>
        <div className="card stat-card">
          <div className="stat-label">Flagged for Review</div>
          <div className="stat-value">{flaggedCount}</div>
          <div className="stat-meta">Non-normal classification flag</div>
        </div>
        <div className="card stat-card">
          <div className="stat-label">Supported Classes</div>
          <div className="stat-value">4</div>
          <div className="stat-meta">Glioma, Meningioma, Notumor, Pituitary</div>
        </div>
      </div>

      <div className="card">
        <div className="card-header" style={{ marginBottom: 0, flexWrap: 'wrap' }}>
          <div>
            <h2 className="card-title">Quick Scan Review</h2>
            <p className="card-subtitle">
              Upload a brain MRI image to validate, run inference, and generate a review summary.
            </p>
          </div>
          <button type="button" className="btn btn-primary" onClick={() => onNavigate('upload')}>
            <Upload size={16} /> Upload MRI Scan
          </button>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Recent Scan History</h2>
            <p className="card-subtitle">Latest analyses stored by the backend service.</p>
          </div>
          {history.length > 0 && (
            <button type="button" className="btn btn-secondary btn-sm" onClick={() => onNavigate('history')}>
              View All <ArrowRight size={14} />
            </button>
          )}
        </div>

        {history.length === 0 ? (
          <EmptyState
            icon={FileSearch}
            title="No scans analyzed yet"
            description="Upload a brain MRI scan and run analysis with a trained model checkpoint to see real results here."
            action={
              <button type="button" className="btn btn-primary" onClick={() => onNavigate('upload')}>
                <Upload size={15} /> Upload First Scan
              </button>
            }
          />
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Scan ID</th>
                  <th>File</th>
                  <th>Prediction</th>
                  <th>Confidence</th>
                  <th>Slices Flagged</th>
                  <th>Status</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {history.slice(0, 5).map((item) => (
                  <tr key={item.id}>
                    <td style={{ fontWeight: 600 }}>{item.id}</td>
                    <td>{item.filename}</td>
                    <td style={{ textTransform: 'capitalize' }}>{item.overall_prediction}</td>
                    <td>{(item.overall_confidence * 100).toFixed(1)}%</td>
                    <td>
                      {item.flagged_slices_count} / {item.slices_analyzed}
                    </td>
                    <td>
                      <ReviewStatusBadge status={item.status} />
                    </td>
                    <td style={{ textAlign: 'right' }}>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => onOpenResult(item.id)}
                      >
                        View
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
