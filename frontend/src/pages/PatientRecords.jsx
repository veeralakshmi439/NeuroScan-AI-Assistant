import React, { useCallback, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Edit3, Eye, Search, Upload, UserPlus, Users } from 'lucide-react';
import { EmptyState } from '../components/EmptyState';
import { api } from '../services/api';

export function PatientRecordsPage({ onOpenPatient, onEditPatient, onUploadForPatient, onNavigate }) {
  const { t } = useTranslation(['doctor', 'dashboard', 'common']);
  const [patients, setPatients] = useState([]);
  const [query, setQuery] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const rows = await api.getPatients(query, statusFilter);
      setPatients(rows);
    } catch (err) {
      setError(err.message || 'Failed to load patient records.');
    } finally {
      setLoading(false);
    }
  }, [query, statusFilter]);

  useEffect(() => {
    const timer = setTimeout(load, 150);
    return () => clearTimeout(timer);
  }, [load]);

  const statusBadge = (st) => {
    if (st === 'flagged_for_review') return <span className="badge badge-danger">{t('common:status.flagged')}</span>;
    if (st === 'no_flag_detected') return <span className="badge badge-success">{t('common:status.noFlag')}</span>;
    return <span className="badge badge-neutral">{t('common:status.noScansYet')}</span>;
  };

  return (
    <div className="card stack" style={{ gap: 16 }}>
      <div className="card-header" style={{ marginBottom: 0, flexWrap: 'wrap' }}>
        <div>
          <h2 className="card-title">{t('doctor:recordsTitle')}</h2>
          <p className="card-subtitle">{t('doctor:recordsSubtitle')}</p>
        </div>
        <button type="button" className="btn btn-primary" onClick={() => onNavigate('register-patient')}>
          <UserPlus size={15} /> {t('common:sidebar.registerPatient')}
        </button>
      </div>

      <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
        <div style={{ position: 'relative', flex: 1, minWidth: 220 }}>
          <Search
            size={15}
            color="var(--text-muted)"
            style={{ position: 'absolute', left: 10, top: '50%', transform: 'translateY(-50%)' }}
          />
          <input
            type="text"
            placeholder={t('doctor:searchPlaceholder')}
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            style={{
              width: '100%',
              padding: '8px 12px 8px 32px',
              border: '1px solid var(--border-strong)',
              borderRadius: 6,
            }}
          />
        </div>
        <select
          value={statusFilter}
          onChange={(e) => setStatusFilter(e.target.value)}
          style={{ padding: '8px 12px', border: '1px solid var(--border-strong)', borderRadius: 6 }}
          aria-label={t('common:status.allStatuses')}
        >
          <option value="">{t('common:status.allStatuses')}</option>
          <option value="flagged">{t('common:status.latestFlagged')}</option>
          <option value="no_flag">{t('common:status.latestNoFlag')}</option>
          <option value="pending_review">{t('common:status.pendingFilter')}</option>
          <option value="no_scans">{t('common:status.noScansYet')}</option>
        </select>
      </div>

      {error && <div className="banner banner-danger">{error}</div>}

      {!loading && patients.length === 0 ? (
        <EmptyState
          icon={Users}
          title={t('doctor:noPatientsFound')}
          description={
            query || statusFilter
              ? t('doctor:tryClearingFilter')
              : t('doctor:registerFirstHint')
          }
          action={
            !query && !statusFilter ? (
              <button type="button" className="btn btn-primary" onClick={() => onNavigate('register-patient')}>
                <UserPlus size={15} /> {t('common:sidebar.registerPatient')}
              </button>
            ) : null
          }
        />
      ) : (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>{t('dashboard:patientId')}</th>
                <th>{t('dashboard:name')}</th>
                <th>{t('dashboard:age')}</th>
                <th>{t('doctor:contactNumber')}</th>
                <th>{t('doctor:checkupDate')}</th>
                <th>{t('doctor:totalMriScans')}</th>
                <th>{t('dashboard:status')}</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {patients.map((p) => (
                <tr key={p.patient_id}>
                  <td style={{ fontWeight: 600 }}>{p.patient_id}</td>
                  <td>{p.full_name}</td>
                  <td>{p.age ?? 'N/A'}</td>
                  <td>{p.contact_number || '—'}</td>
                  <td>{p.visit_date || new Date(p.created_at).toLocaleDateString()}</td>
                  <td>{p.scan_count}</td>
                  <td>{statusBadge(p.latest_status)}</td>
                  <td>
                    <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => onOpenPatient(p.patient_id)}
                        title="View Profile & MRI History"
                      >
                        <Eye size={13} /> {t('common:actions.profile')}
                      </button>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        onClick={() => onEditPatient(p)}
                        title={t('doctor:editPatientDetails')}
                      >
                        <Edit3 size={13} /> {t('common:actions.edit')}
                      </button>
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        onClick={() => onUploadForPatient(p)}
                        title="Upload MRI Scan"
                      >
                        <Upload size={13} /> MRI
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
