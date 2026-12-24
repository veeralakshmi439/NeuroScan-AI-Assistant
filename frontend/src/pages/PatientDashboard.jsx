import React, { useCallback, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Download, FileSearch, KeyRound, Upload } from 'lucide-react';
import { EmptyState } from '../components/EmptyState';
import { ReviewStatusBadge } from '../components/StatusBadge';
import { api } from '../services/api';

export function PatientDashboardPage({ user, history, onOpenResult, onNavigate }) {
  const { t } = useTranslation(['patient', 'dashboard', 'common']);
  const [profile, setProfile] = useState(null);
  const [linkCode, setLinkCode] = useState('');
  const [linking, setLinking] = useState(false);
  const [linkError, setLinkError] = useState(null);
  const [linkSuccess, setLinkSuccess] = useState(null);

  const loadProfile = useCallback(async () => {
    try {
      const data = await api.getMyPatientProfile();
      setProfile(data);
    } catch {
      setProfile({ linked: false, patient: null, scans: [] });
    }
  }, []);

  useEffect(() => {
    loadProfile();
  }, [loadProfile]);

  const handleLink = async (e) => {
    e.preventDefault();
    if (!linkCode.trim()) return;
    setLinking(true);
    setLinkError(null);
    setLinkSuccess(null);
    try {
      const res = await api.linkPatientAccount(linkCode.trim());
      setLinkSuccess(`${res.patient.patient_id}`);
      setLinkCode('');
      loadProfile();
    } catch (err) {
      setLinkError(err.message || 'Could not link account.');
    } finally {
      setLinking(false);
    }
  };

  const scanMap = new Map();
  for (const s of profile?.scans || []) {
    scanMap.set(s.scan_id, {
      id: s.scan_id,
      date: s.upload_date,
      type: s.scan_type || 'Brain MRI',
      status: s.status,
      reviewStatus: s.clinical_review_status,
      prediction: s.predicted_class,
    });
  }
  for (const h of history || []) {
    if (!scanMap.has(h.id)) {
      scanMap.set(h.id, {
        id: h.id,
        date: h.analyzed_at,
        type: 'Brain MRI',
        status: h.status,
        reviewStatus: t('common:status.pendingDoctorReview'),
        prediction: h.overall_prediction,
      });
    }
  }
  const scans = Array.from(scanMap.values()).sort((a, b) => (b.date || '').localeCompare(a.date || ''));

  return (
    <div className="stack">
      <div className="card" style={{ borderLeft: '4px solid var(--primary)' }}>
        <div className="card-header" style={{ marginBottom: 0, flexWrap: 'wrap' }}>
          <div>
            <h2 className="card-title" style={{ fontSize: 18 }}>
              {t('dashboard:welcome', { name: user.name })}
            </h2>
            <p className="card-subtitle">
              {profile?.linked
                ? t('dashboard:linkedRecord', { id: profile.patient.patient_id })
                : t('dashboard:patientSubtitle')}
            </p>
          </div>
          <button type="button" className="btn btn-primary" onClick={() => onNavigate('upload')}>
            <Upload size={15} /> {t('common:sidebar.uploadMri')}
          </button>
        </div>
      </div>

      {profile && !profile.linked && (
        <div className="card">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
            <KeyRound size={18} color="var(--primary)" />
            <h3 className="card-title">{t('patient:linkTitle')}</h3>
          </div>
          <p style={{ margin: '0 0 12px', fontSize: 13, color: 'var(--text-secondary)' }}>
            {t('patient:linkDesc')}
          </p>
          <form onSubmit={handleLink} style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
            <input
              type="text"
              placeholder={t('patient:linkPlaceholder')}
              value={linkCode}
              onChange={(e) => setLinkCode(e.target.value)}
              style={{
                flex: 1,
                minWidth: 200,
                padding: '8px 12px',
                border: '1px solid var(--border-strong)',
                borderRadius: 6,
              }}
            />
            <button type="submit" className="btn btn-primary" disabled={linking || !linkCode.trim()}>
              {linking ? t('patient:linking') : t('patient:linkAccount')}
            </button>
          </form>
          {linkError && <div className="banner banner-danger" style={{ marginTop: 10 }}>{linkError}</div>}
          {linkSuccess && (
            <div className="banner banner-success" style={{ marginTop: 10 }}>
              {t('dashboard:linkedRecord', { id: linkSuccess })}
            </div>
          )}
        </div>
      )}

      {profile?.linked && (
        <div className="card">
          <h3 className="card-title" style={{ marginBottom: 10 }}>{t('patient:myDetails')}</h3>
          <div className="grid-4">
            <div className="kv-item"><div className="kv-label">{t('dashboard:patientId')}</div><div className="kv-value">{profile.patient.patient_id}</div></div>
            <div className="kv-item"><div className="kv-label">{t('dashboard:name')}</div><div className="kv-value">{profile.patient.full_name}</div></div>
            <div className="kv-item"><div className="kv-label">{t('patient:scanDate')}</div><div className="kv-value">{profile.patient.date_of_birth}</div></div>
            <div className="kv-item"><div className="kv-label">{t('dashboard:age')}</div><div className="kv-value">{profile.patient.age ?? 'N/A'}</div></div>
          </div>
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <h3 className="card-title">{t('patient:myScansTitle', { count: scans.length })}</h3>
        </div>
        {scans.length === 0 ? (
          <EmptyState
            icon={FileSearch}
            title={t('patient:noScansTitle')}
            description={t('patient:noScansDesc')}
          />
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>{t('patient:scanId')}</th>
                  <th>{t('patient:scanDate')}</th>
                  <th>{t('patient:scanType')}</th>
                  <th>{t('patient:analysisStatus')}</th>
                  <th>{t('dashboard:status')}</th>
                  <th></th>
                </tr>
              </thead>
              <tbody>
                {scans.map((s) => (
                  <tr key={s.id}>
                    <td style={{ fontWeight: 600 }}>{s.id}</td>
                    <td>{new Date(s.date).toLocaleString()}</td>
                    <td>{s.type}</td>
                    <td>{s.reviewStatus}</td>
                    <td><ReviewStatusBadge status={s.status} /></td>
                    <td>
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          onClick={() => onOpenResult(s.id)}
                        >
                          {t('patient:viewMyReport')}
                        </button>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={async () => {
                            try {
                              await api.downloadPatientReportPdf(s.id);
                            } catch (err) {
                              setLinkError(err.message || 'Failed to download PDF report.');
                            }
                          }}
                        >
                          <Download size={13} /> {t('common:actions.downloadPdf')}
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
    </div>
  );
}
