import React from 'react';
import { useTranslation } from 'react-i18next';
import { History as HistoryIcon, RefreshCw, Trash2, Upload } from 'lucide-react';
import { EmptyState } from '../components/EmptyState';
import { ReviewStatusBadge } from '../components/StatusBadge';

export function HistoryPage({
  history,
  loading,
  error,
  onRefresh,
  onOpenResult,
  onDeleteResult,
  onNavigate,
}) {
  const { t } = useTranslation(['doctor', 'reports', 'common']);

  return (
    <div className="card">
      <div className="card-header">
        <div>
          <h2 className="card-title">{t('doctor:historyTitle')}</h2>
          <p className="card-subtitle">{t('doctor:historySubtitle')}</p>
        </div>
        <button type="button" className="btn btn-secondary btn-sm" onClick={onRefresh} disabled={loading}>
          <RefreshCw size={14} /> {t('common:actions.refresh')}
        </button>
      </div>

      {error && (
        <div className="banner banner-danger" style={{ marginBottom: 14 }}>
          {error}
        </div>
      )}

      {!loading && history.length === 0 ? (
        <EmptyState
          icon={HistoryIcon}
          title={t('doctor:noHistory')}
          description={t('doctor:noHistoryDesc')}
          action={
            <button type="button" className="btn btn-primary" onClick={() => onNavigate('upload')}>
              <Upload size={15} /> {t('common:sidebar.uploadMri')}
            </button>
          }
        />
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>{t('reports:scanId')}</th>
                <th>Filename</th>
                <th>{t('reports:examinationDate')}</th>
                <th>{t('reports:predictedClass')}</th>
                <th>{t('reports:confidence')}</th>
                <th>{t('reports:flagged')}</th>
                <th>{t('reports:currentStatus')}</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {history.map((item) => (
                <tr key={item.id}>
                  <td style={{ fontWeight: 600 }}>{item.id}</td>
                  <td>{item.filename}</td>
                  <td>{new Date(item.analyzed_at).toLocaleString()}</td>
                  <td style={{ textTransform: 'capitalize' }}>{item.overall_prediction}</td>
                  <td>{(item.overall_confidence * 100).toFixed(1)}%</td>
                  <td>
                    {item.flagged_slices_count} / {item.slices_analyzed}
                  </td>
                  <td>
                    <ReviewStatusBadge status={item.status} />
                  </td>
                  <td>
                    <div style={{ display: 'flex', gap: 6 }}>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => onOpenResult(item.id)}
                      >
                        {t('common:actions.viewReport')}
                      </button>
                      <button
                        type="button"
                        className="btn btn-danger-ghost"
                        onClick={() => onDeleteResult(item.id)}
                        title={t('common:actions.delete')}
                        aria-label={`${t('common:actions.delete')} ${item.id}`}
                      >
                        <Trash2 size={15} />
                      </button>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
