import React, { useCallback, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import {
  Activity,
  ArrowLeft,
  Check,
  Copy,
  Download,
  Edit3,
  Eye,
  FileSearch,
  FolderClock,
  KeyRound,
  Upload,
  X,
} from 'lucide-react';
import { EmptyState } from '../components/EmptyState';
import { ReviewStatusBadge } from '../components/StatusBadge';
import { api } from '../services/api';

export function PatientProfilePage({
  patientId,
  flashMessage,
  onClearFlash,
  onBack,
  onEditPatient,
  onUploadForPatient,
  onOpenResult,
}) {
  const { t } = useTranslation(['doctor', 'reports', 'common']);
  const [data, setData] = useState(null);
  const [historicalScans, setHistoricalScans] = useState([]);
  const [previewHist, setPreviewHist] = useState(null);
  const [previewHistUrl, setPreviewHistUrl] = useState(null);
  const [error, setError] = useState(null);
  const [linkCode, setLinkCode] = useState(null);
  const [generatingCode, setGeneratingCode] = useState(false);
  const [copiedCode, setCopiedCode] = useState(false);

  const load = useCallback(async () => {
    if (!patientId) return;
    setError(null);
    try {
      const res = await api.getPatientProfile(patientId);
      setData(res);
      api
        .getHistoricalScans(patientId)
        .then((rows) => setHistoricalScans(Array.isArray(rows) ? rows : []))
        .catch(() => setHistoricalScans([]));
    } catch (err) {
      setError(err.message || 'Could not load patient profile.');
    }
  }, [patientId]);

  useEffect(() => {
    setLinkCode(null);
    load();
  }, [load]);

  const handleGenerateInvite = async () => {
    setGeneratingCode(true);
    setError(null);
    try {
      const res = await api.createPatientInvite(patientId);
      setLinkCode(res.link_code);
    } catch (err) {
      setError(err.message || 'Failed to generate patient link code.');
    } finally {
      setGeneratingCode(false);
    }
  };

  const handleCopyCode = async () => {
    if (!linkCode) return;
    try {
      await navigator.clipboard.writeText(linkCode);
      setCopiedCode(true);
      setTimeout(() => setCopiedCode(false), 1800);
    } catch {
      setCopiedCode(false);
    }
  };

  if (error && !data) {
    return (
      <div className="stack">
        <button type="button" className="btn btn-secondary btn-sm" style={{ alignSelf: 'flex-start' }} onClick={onBack}>
          <ArrowLeft size={14} /> {t('doctor:recordsTitle')}
        </button>
        <div className="banner banner-danger">{error}</div>
      </div>
    );
  }

  if (!data) {
    return (
      <div className="card" style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <span className="spinner" /> Loading patient profile...
      </div>
    );
  }

  const { patient, scans } = data;

  return (
    <div className="stack">
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10 }}>
        <button type="button" className="btn btn-secondary btn-sm" onClick={onBack}>
          <ArrowLeft size={14} /> {t('doctor:recordsTitle')}
        </button>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button type="button" className="btn btn-secondary btn-sm" onClick={() => onEditPatient(patient)}>
            <Edit3 size={14} /> {t('doctor:editPatientDetails')}
          </button>
          <button type="button" className="btn btn-primary btn-sm" onClick={() => onUploadForPatient(patient)}>
            <Upload size={14} /> {t('doctor:uploadNewMri')}
          </button>
        </div>
      </div>

      {flashMessage && (
        <div className="banner banner-success" style={{ justifyContent: 'space-between' }}>
          <span>{flashMessage}</span>
          {onClearFlash && (
            <button type="button" className="link-btn" onClick={onClearFlash} style={{ color: 'var(--primary)' }}>
              Dismiss
            </button>
          )}
        </div>
      )}

      {error && <div className="banner banner-danger">{error}</div>}

      {/* A. Patient Information */}
      <section className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title" style={{ fontSize: 18 }}>{patient.full_name}</h2>
            <p className="card-subtitle">
              Patient ID: <strong>{patient.patient_id}</strong> &middot; Checkup Date:{' '}
              <strong>{patient.visit_date || 'Not recorded'}</strong> &middot; Registered{' '}
              {new Date(patient.created_at).toLocaleDateString()}
            </p>
          </div>
          {patient.account_linked ? (
            <span className="badge badge-success">{t('doctor:accountLinked')}</span>
          ) : (
            <span className="badge badge-warning">{t('doctor:accountNotLinked')}</span>
          )}
        </div>

        <div className="grid-4" style={{ marginBottom: 14 }}>
          <div className="kv-item">
            <div className="kv-label">{t('doctor:dob')}</div>
            <div className="kv-value">{patient.date_of_birth}</div>
          </div>
          <div className="kv-item">
            <div className="kv-label">{t('doctor:ageAuto')}</div>
            <div className="kv-value">{patient.age ?? t('common:status.notAvailable')}</div>
          </div>
          <div className="kv-item">
            <div className="kv-label">{t('doctor:gender')}</div>
            <div className="kv-value">{patient.gender || t('common:status.notProvided')}</div>
          </div>
          <div className="kv-item">
            <div className="kv-label">{t('doctor:contactNumber')}</div>
            <div className="kv-value">{patient.contact_number || t('common:status.notProvided')}</div>
          </div>
          <div className="kv-item">
            <div className="kv-label">{t('doctor:email')}</div>
            <div className="kv-value" style={{ fontSize: 12.5 }}>{patient.email || t('common:status.notProvided')}</div>
          </div>
          <div className="kv-item">
            <div className="kv-label">{t('doctor:address')}</div>
            <div className="kv-value" style={{ fontSize: 12.5 }}>{patient.address || t('common:status.notProvided')}</div>
          </div>
          <div className="kv-item">
            <div className="kv-label">{t('doctor:referringDoctor')}</div>
            <div className="kv-value">{patient.referring_doctor || t('common:status.notProvided')}</div>
          </div>
          <div className="kv-item">
            <div className="kv-label">{t('doctor:totalMriScans')}</div>
            <div className="kv-value">{scans.length}</div>
          </div>
        </div>

        <div className="grid-3">
          <div className="kv-item">
            <div className="kv-label">{t('doctor:clinicalHistory')}</div>
            <div className="kv-value" style={{ fontWeight: 400, fontSize: 13 }}>
              {patient.clinical_history || t('common:status.notProvided')}
            </div>
          </div>
          <div className="kv-item">
            <div className="kv-label">{t('doctor:symptoms')}</div>
            <div className="kv-value" style={{ fontWeight: 400, fontSize: 13 }}>
              {patient.symptoms || t('common:status.notProvided')}
            </div>
          </div>
          <div className="kv-item">
            <div className="kv-label">{t('doctor:previousMri')}</div>
            <div className="kv-value" style={{ fontWeight: 400, fontSize: 13 }}>
              {patient.previous_mri_details || t('common:status.notProvided')}
            </div>
          </div>
        </div>

        {!patient.account_linked && (
          <div
            style={{
              marginTop: 16,
              paddingTop: 14,
              borderTop: '1px solid var(--border)',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              flexWrap: 'wrap',
              gap: 12,
            }}
          >
            <div style={{ fontSize: 13, color: 'var(--text-secondary)' }}>
              <strong>{t('doctor:portalLinking')}</strong> {t('doctor:portalLinkingDesc')}
            </div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              {linkCode && (
                <>
                  <code
                    style={{
                      padding: '6px 10px',
                      background: 'var(--primary-soft)',
                      border: '1px solid var(--primary-border)',
                      borderRadius: 6,
                      fontWeight: 700,
                      color: 'var(--primary)',
                    }}
                  >
                    {linkCode}
                  </code>
                  <button type="button" className="btn btn-secondary btn-sm" onClick={handleCopyCode}>
                    {copiedCode ? <Check size={14} /> : <Copy size={14} />}
                    {copiedCode ? 'Copied' : 'Copy'}
                  </button>
                </>
              )}
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={handleGenerateInvite}
                disabled={generatingCode}
              >
                <KeyRound size={14} />
                {linkCode ? t('doctor:regenerateCode') : t('doctor:generateLinkCode')}
              </button>
            </div>
          </div>
        )}
      </section>

      {/* B. MRI Scan History */}
      <section className="card">
        <div className="card-header">
          <div>
            <h3 className="card-title">{t('doctor:mriScanHistory')}</h3>
            <p className="card-subtitle">{t('doctor:mriScanHistoryDesc', { id: patient.patient_id })}</p>
          </div>
          <button type="button" className="btn btn-primary btn-sm" onClick={() => onUploadForPatient(patient)}>
            <Upload size={14} /> {t('doctor:uploadNewMri')}
          </button>
        </div>

        {scans.length === 0 ? (
          <EmptyState
            icon={FileSearch}
            title={t('doctor:noScansForPatient')}
            description={t('doctor:mriScanHistoryDesc', { id: patient.patient_id })}
            action={
              <button type="button" className="btn btn-primary" onClick={() => onUploadForPatient(patient)}>
                <Upload size={15} /> {t('doctor:uploadFirstScan')}
              </button>
            }
          />
        ) : (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Scan ID</th>
                  <th>Upload Date</th>
                  <th>Modality / Type</th>
                  <th>AI Prediction</th>
                  <th>Confidence</th>
                  <th>Flagged Slices</th>
                  <th>Review Status</th>
                  <th>Status</th>
                  <th>Actions</th>
                </tr>
              </thead>
              <tbody>
                {scans.map((s) => (
                  <tr key={s.scan_id}>
                    <td style={{ fontWeight: 600 }}>{s.scan_id}</td>
                    <td>{new Date(s.upload_date).toLocaleString()}</td>
                    <td>{s.modality} / {s.scan_type}</td>
                    <td style={{ textTransform: 'capitalize' }}>{s.predicted_class}</td>
                    <td>{s.confidence !== null ? `${(s.confidence * 100).toFixed(1)}%` : 'N/A'}</td>
                    <td>{s.flagged_slices_count} / {s.slices_analyzed}</td>
                    <td>{s.clinical_review_status}</td>
                    <td><ReviewStatusBadge status={s.status} /></td>
                    <td>
                      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          onClick={() => onOpenResult(s.scan_id)}
                        >
                          {t('reports:viewProfessionalReport')}
                        </button>
                        <button
                          type="button"
                          className="btn btn-primary btn-sm"
                          onClick={async () => {
                            try {
                              await api.downloadDoctorReportPdf(s.scan_id);
                            } catch (err) {
                              setError(err.message || 'Failed to download PDF report.');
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
      </section>

      {/* C. Previous Hospital MRI Scans (Historical Records) */}
      <section className="card">
        <div className="card-header">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <FolderClock size={18} color="var(--primary)" />
            <h3 className="card-title">{t('support:previous.doctorSectionTitle')}</h3>
          </div>
        </div>
        {historicalScans.length === 0 ? (
          <p style={{ margin: 0, color: 'var(--text-muted)', fontSize: 13 }}>
            {t('support:previous.doctorEmpty')}
          </p>
        ) : (
          <div className="stack" style={{ gap: 10 }}>
            {historicalScans.map((h) => (
              <div key={h.historical_id} className="hist-card">
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                    <strong>{h.historical_id}</strong>
                    <span className="badge badge-warning">{t('support:previous.badge')}</span>
                    {h.linked_analysis_scan_id && (
                      <span className="badge badge-primary">{t('support:previous.analyzedTag')}</span>
                    )}
                  </div>
                  <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginTop: 4 }}>
                    <strong>{t('support:previous.originalDate')}:</strong>{' '}
                    {h.original_scan_date || t('common:status.notProvided')} &nbsp;|&nbsp;{' '}
                    <strong>{t('support:previous.hospitalLbl')}:</strong>{' '}
                    {h.previous_hospital_name || t('common:status.notProvided')} &nbsp;|&nbsp;{' '}
                    {h.scan_modality || 'MRI'}
                    {h.scan_sequence ? ` (${h.scan_sequence})` : ''}
                  </div>
                  {h.patient_notes && (
                    <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginTop: 3 }}>
                      {h.patient_notes}
                    </div>
                  )}
                </div>
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={async () => {
                      setPreviewHist(h);
                      setPreviewHistUrl(null);
                      try {
                        setPreviewHistUrl(await api.fetchHistoricalImageObjectUrl(h.historical_id));
                      } catch (err) {
                        setError(err.message || 'Could not load image preview.');
                      }
                    }}
                  >
                    <Eye size={13} /> {t('support:previous.view')}
                  </button>
                  {h.has_previous_report && (
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => api.downloadHistoricalReport(h.historical_id, h.previous_report_filename)}
                    >
                      <Download size={13} /> {t('support:previous.downloadReport')}
                    </button>
                  )}
                  {h.linked_analysis_scan_id ? (
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={() => onOpenResult(h.linked_analysis_scan_id)}
                    >
                      <Activity size={13} /> {t('support:previous.viewAiReport')}
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={async () => {
                        try {
                          const res = await api.analyzeHistoricalScan(h.historical_id);
                          if (res?.prediction_available === false) {
                            setError(res.message || 'Historical analysis inconclusive.');
                          } else if (res?.scan_id) {
                            load();
                            onOpenResult(res.scan_id);
                          }
                        } catch (err) {
                          setError(err.message || 'Historical scan analysis failed.');
                        }
                      }}
                    >
                      <Activity size={13} /> {t('support:previous.analyzeBtn')}
                    </button>
                  )}
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {previewHist && (
        <div
          className="modal-backdrop"
          onClick={() => {
            if (previewHistUrl) URL.revokeObjectURL(previewHistUrl);
            setPreviewHistUrl(null);
            setPreviewHist(null);
          }}
        >
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="card-header">
              <div>
                <h3 className="card-title">{previewHist.historical_id} — {previewHist.original_filename}</h3>
                <p className="card-subtitle">
                  {previewHist.previous_hospital_name || t('common:status.notProvided')} &middot;{' '}
                  {previewHist.original_scan_date || t('common:status.notProvided')}
                </p>
              </div>
              <button
                type="button"
                className="icon-btn"
                onClick={() => {
                  if (previewHistUrl) URL.revokeObjectURL(previewHistUrl);
                  setPreviewHistUrl(null);
                  setPreviewHist(null);
                }}
                aria-label={t('support:previous.close')}
              >
                <X size={16} />
              </button>
            </div>
            <div className="mri-stage" style={{ borderRadius: 6 }}>
              {previewHistUrl ? (
                <img src={previewHistUrl} alt={previewHist.original_filename} className="mri-base-img" />
              ) : (
                <span className="spinner" />
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
