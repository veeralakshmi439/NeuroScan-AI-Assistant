import React, { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ArrowRight, FileSearch, Upload, UserPlus, Users } from 'lucide-react';
import { EmptyState } from '../components/EmptyState';
import { ReviewStatusBadge } from '../components/StatusBadge';
import { api } from '../services/api';

export function DoctorDashboardPage({ onNavigate, onOpenPatient, onOpenResult }) {
  const { t } = useTranslation(['dashboard', 'common']);
  const [stats, setStats] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    api
      .getDoctorDashboard()
      .then(setStats)
      .catch((err) => setError(err.message || t('dashboard:loading')));
  }, [t]);

  if (error) {
    return <div className="banner banner-danger">{error}</div>;
  }

  if (!stats) {
    return (
      <div className="card" style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <span className="spinner" /> {t('dashboard:loading')}
      </div>
    );
  }

  return (
    <div className="stack">
      <div className="grid-4">
        <div className="card stat-card">
          <div className="stat-label">{t('dashboard:registeredPatients')}</div>
          <div className="stat-value">{stats.total_patients}</div>
        </div>
        <div className="card stat-card">
          <div className="stat-label">{t('dashboard:totalScans')}</div>
          <div className="stat-value">{stats.total_scans}</div>
        </div>
        <div className="card stat-card">
          <div className="stat-label">{t('dashboard:completedAnalyses')}</div>
          <div className="stat-value">{stats.completed_analyses}</div>
        </div>
        <div className="card stat-card">
          <div className="stat-label">{t('dashboard:pendingReviews')}</div>
          <div className="stat-value">{stats.pending_reviews}</div>
        </div>
      </div>

      <div className="card">
        <div className="card-header" style={{ marginBottom: 0, flexWrap: 'wrap' }}>
          <div>
            <h2 className="card-title">{t('dashboard:quickActions')}</h2>
            <p className="card-subtitle">{t('dashboard:quickActionsSubtitle')}</p>
          </div>
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
            <button type="button" className="btn btn-primary" onClick={() => onNavigate('register-patient')}>
              <UserPlus size={15} /> {t('common:sidebar.registerPatient')}
            </button>
            <button type="button" className="btn btn-secondary" onClick={() => onNavigate('upload')}>
              <Upload size={15} /> {t('common:sidebar.uploadMri')}
            </button>
          </div>
        </div>
      </div>

      <div className="grid-2">
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">{t('dashboard:recentPatients')}</h2>
            {stats.recent_patients.length > 0 && (
              <button type="button" className="btn btn-secondary btn-sm" onClick={() => onNavigate('patients')}>
                {t('common:actions.viewAll')} <ArrowRight size={14} />
              </button>
            )}
          </div>
          {stats.recent_patients.length === 0 ? (
            <EmptyState
              icon={Users}
              title={t('dashboard:noPatientsTitle')}
              description={t('dashboard:noPatientsDesc')}
            />
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>{t('dashboard:patientId')}</th>
                    <th>{t('dashboard:name')}</th>
                    <th>{t('dashboard:age')}</th>
                    <th></th>
                  </tr>
                </thead>
                <tbody>
                  {stats.recent_patients.map((p) => (
                    <tr key={p.patient_id}>
                      <td style={{ fontWeight: 600 }}>{p.patient_id}</td>
                      <td>{p.full_name}</td>
                      <td>{p.age ?? 'N/A'}</td>
                      <td style={{ textAlign: 'right' }}>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => onOpenPatient(p.patient_id)}
                        >
                          {t('common:actions.profile')}
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>

        <div className="card">
          <div className="card-header">
            <h2 className="card-title">{t('dashboard:recentScans')}</h2>
            {stats.recent_scans.length > 0 && (
              <button type="button" className="btn btn-secondary btn-sm" onClick={() => onNavigate('history')}>
                {t('common:actions.history')} <ArrowRight size={14} />
              </button>
            )}
          </div>
          {stats.recent_scans.length === 0 ? (
            <EmptyState
              icon={FileSearch}
              title={t('dashboard:noScansTitle')}
              description={t('dashboard:noScansDesc')}
            />
          ) : (
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>{t('dashboard:scanId')}</th>
                    <th>{t('dashboard:patient')}</th>
                    <th>{t('dashboard:prediction')}</th>
                    <th>{t('dashboard:status')}</th>
                    <th></th>
                  </tr>
                </thead>
                <tbody>
                  {stats.recent_scans.map((s) => (
                    <tr key={s.scan_id}>
                      <td style={{ fontWeight: 600 }}>{s.scan_id}</td>
                      <td>{s.patient_name}</td>
                      <td style={{ textTransform: 'capitalize' }}>{s.predicted_class}</td>
                      <td><ReviewStatusBadge status={s.status} /></td>
                      <td style={{ textAlign: 'right' }}>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => onOpenResult(s.scan_id)}
                        >
                          {t('common:actions.open')}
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
    </div>
  );
}
