import React, { useCallback, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import {
  Activity,
  AlertCircle,
  Camera,
  CheckCircle2,
  Columns2,
  Download,
  Eye,
  FolderClock,
  Plus,
  Trash2,
  X,
} from 'lucide-react';
import { CameraCaptureModal } from '../components/CameraCapture';
import { EmptyState } from '../components/EmptyState';
import { api } from '../services/api';

function HistoricalThumb({ historicalId, alt }) {
  const [url, setUrl] = useState(null);
  useEffect(() => {
    let active = true;
    let objUrl = null;
    api
      .fetchHistoricalImageObjectUrl(historicalId)
      .then((u) => {
        objUrl = u;
        if (active) setUrl(u);
      })
      .catch(() => {});
    return () => {
      active = false;
      if (objUrl) URL.revokeObjectURL(objUrl);
    };
  }, [historicalId]);

  if (!url) {
    return (
      <div className="hist-thumb hist-thumb-placeholder">
        <FolderClock size={18} />
      </div>
    );
  }
  return <img src={url} alt={alt} className="hist-thumb" />;
}

export function PreviousScansPage({ onOpenResult, onCompareWith }) {
  const { t } = useTranslation(['support', 'common']);
  const [scans, setScans] = useState([]);
  const [loading, setLoading] = useState(true);
  const [showForm, setShowForm] = useState(false);

  const [scanDate, setScanDate] = useState('');
  const [hospital, setHospital] = useState('');
  const [modality, setModality] = useState('MRI');
  const [sequence, setSequence] = useState('');
  const [bodyRegion, setBodyRegion] = useState('Brain');
  const [notes, setNotes] = useState('');
  const [scanFile, setScanFile] = useState(null);
  const [prevReport, setPrevReport] = useState(null);

  const [saving, setSaving] = useState(false);
  const [analyzingId, setAnalyzingId] = useState(null);
  const [msg, setMsg] = useState(null);
  const [error, setError] = useState(null);

  const [previewItem, setPreviewItem] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [cameraOpen, setCameraOpen] = useState(false);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const rows = await api.getHistoricalScans();
      setScans(Array.isArray(rows) ? rows : []);
    } catch (err) {
      setError(err.message || 'Could not load previous scans.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const handleUpload = async (e) => {
    e.preventDefault();
    setError(null);
    setMsg(null);
    if (!scanFile) {
      setError('Please select an MRI image file.');
      return;
    }
    setSaving(true);
    try {
      const fd = new FormData();
      fd.append('file', scanFile);
      if (scanDate) fd.append('original_scan_date', scanDate);
      if (hospital.trim()) fd.append('previous_hospital_name', hospital.trim());
      if (modality.trim()) fd.append('scan_modality', modality.trim());
      if (sequence.trim()) fd.append('scan_sequence', sequence.trim());
      if (bodyRegion.trim()) fd.append('body_region', bodyRegion.trim());
      if (notes.trim()) fd.append('patient_notes', notes.trim());
      if (prevReport) fd.append('previous_report', prevReport);
      await api.uploadHistoricalScan(fd);
      setScanDate('');
      setHospital('');
      setSequence('');
      setNotes('');
      setScanFile(null);
      setPrevReport(null);
      setShowForm(false);
      setMsg(t('support:previous.savedMsg'));
      load();
    } catch (err) {
      setError(err.message || 'Upload failed.');
    } finally {
      setSaving(false);
    }
  };

  const handlePreview = async (item) => {
    setPreviewItem(item);
    setPreviewUrl(null);
    try {
      const u = await api.fetchHistoricalImageObjectUrl(item.historical_id);
      setPreviewUrl(u);
    } catch (err) {
      setError(err.message || 'Could not load image preview.');
    }
  };

  const closePreview = () => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    setPreviewItem(null);
  };

  const handleAnalyze = async (item) => {
    setError(null);
    setMsg(null);
    setAnalyzingId(item.historical_id);
    try {
      const res = await api.analyzeHistoricalScan(item.historical_id);
      if (res?.prediction_available === false) {
        setError(res.message || 'Analysis could not be completed for this historical image.');
      } else if (res?.scan_id) {
        load();
        if (onOpenResult) onOpenResult(res.scan_id);
      }
    } catch (err) {
      setError(err.message || 'Historical scan analysis failed.');
    } finally {
      setAnalyzingId(null);
    }
  };

  const handleDelete = async (hid) => {
    setError(null);
    try {
      await api.deleteHistoricalScan(hid);
      load();
    } catch (err) {
      setError(err.message || 'Failed to delete historical scan.');
    }
  };

  return (
    <div className="stack">
      <div className="card" style={{ borderLeft: '4px solid var(--primary)' }}>
        <div className="card-header" style={{ marginBottom: 0, flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <FolderClock size={22} color="var(--primary)" />
            <div>
              <h2 className="card-title" style={{ fontSize: 18 }}>{t('support:previous.title')}</h2>
              <p className="card-subtitle">{t('support:previous.subtitle')}</p>
            </div>
          </div>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => setShowForm((v) => !v)}
          >
            <Plus size={15} /> {t('support:previous.addBtn')}
          </button>
        </div>
      </div>

      {msg && (
        <div className="banner banner-success">
          <CheckCircle2 size={16} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>{msg}</span>
        </div>
      )}
      {error && (
        <div className="banner banner-danger">
          <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>{error}</span>
        </div>
      )}

      {showForm && (
        <section className="card">
          <h3 className="card-title" style={{ marginBottom: 4 }}>{t('support:previous.formTitle')}</h3>
          <p className="card-subtitle" style={{ marginBottom: 14 }}>{t('support:previous.formNote')}</p>

          <form onSubmit={handleUpload} className="stack" style={{ gap: 14 }}>
            <div className="grid-3">
              <div className="field">
                <label htmlFor="hist-file">{t('support:previous.scanFile')}</label>
                <input
                  id="hist-file"
                  type="file"
                  accept=".png,.jpg,.jpeg,.bmp,.tif,.tiff"
                  onChange={(e) => setScanFile(e.target.files?.[0] || null)}
                />
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginTop: 6, flexWrap: 'wrap' }}>
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => setCameraOpen(true)}
                  >
                    <Camera size={14} /> {t('support:camera.captureBtn')}
                  </button>
                  {scanFile && (
                    <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>
                      {scanFile.name}
                    </span>
                  )}
                </div>
              </div>
              <div className="field">
                <label htmlFor="hist-date">{t('support:previous.scanDate')}</label>
                <input
                  id="hist-date"
                  type="date"
                  max={new Date().toISOString().split('T')[0]}
                  value={scanDate}
                  onChange={(e) => setScanDate(e.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="hist-hosp">{t('support:previous.hospital')}</label>
                <input
                  id="hist-hosp"
                  type="text"
                  placeholder={t('support:previous.hospitalPlaceholder')}
                  value={hospital}
                  onChange={(e) => setHospital(e.target.value)}
                />
              </div>
            </div>

            <div className="grid-3">
              <div className="field">
                <label htmlFor="hist-mod">{t('support:previous.modality')}</label>
                <input id="hist-mod" type="text" value={modality} onChange={(e) => setModality(e.target.value)} />
              </div>
              <div className="field">
                <label htmlFor="hist-seq">{t('support:previous.sequence')}</label>
                <input
                  id="hist-seq"
                  type="text"
                  placeholder={t('support:previous.sequencePlaceholder')}
                  value={sequence}
                  onChange={(e) => setSequence(e.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="hist-region">{t('support:previous.bodyRegion')}</label>
                <input id="hist-region" type="text" value={bodyRegion} onChange={(e) => setBodyRegion(e.target.value)} />
              </div>
            </div>

            <div className="grid-2">
              <div className="field">
                <label htmlFor="hist-report">{t('support:previous.prevReport')}</label>
                <input
                  id="hist-report"
                  type="file"
                  accept=".pdf,.png,.jpg,.jpeg,.txt"
                  onChange={(e) => setPrevReport(e.target.files?.[0] || null)}
                />
              </div>
              <div className="field">
                <label htmlFor="hist-notes">{t('support:previous.notes')}</label>
                <textarea
                  id="hist-notes"
                  rows={2}
                  placeholder={t('support:previous.notesPlaceholder')}
                  value={notes}
                  onChange={(e) => setNotes(e.target.value)}
                />
              </div>
            </div>

            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 10 }}>
              <button type="button" className="btn btn-secondary" onClick={() => setShowForm(false)}>
                {t('common:actions.cancel')}
              </button>
              <button type="submit" className="btn btn-primary" disabled={saving}>
                {saving ? t('support:previous.saving') : t('support:previous.saveBtn')}
              </button>
            </div>
          </form>
        </section>
      )}

      <section className="card">
        {loading ? (
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, color: 'var(--text-muted)' }}>
            <span className="spinner" /> {t('common:actions.loading')}
          </div>
        ) : scans.length === 0 ? (
          <EmptyState
            icon={FolderClock}
            title={t('support:previous.empty')}
            description={t('support:previous.emptyDesc')}
          />
        ) : (
          <div className="stack" style={{ gap: 12 }}>
            {scans.map((s) => (
              <div key={s.historical_id} className="hist-card">
                <HistoricalThumb historicalId={s.historical_id} alt={s.original_filename} />
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                    <strong>{s.historical_id}</strong>
                    <span className="badge badge-warning">{t('support:previous.badge')}</span>
                    {s.linked_analysis_scan_id && (
                      <span className="badge badge-primary">{t('support:previous.analyzedTag')}</span>
                    )}
                  </div>
                  <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginTop: 4 }}>
                    <strong>{t('support:previous.originalDate')}:</strong>{' '}
                    {s.original_scan_date || t('common:status.notProvided')} &nbsp;|&nbsp;{' '}
                    <strong>{t('support:previous.hospitalLbl')}:</strong>{' '}
                    {s.previous_hospital_name || t('common:status.notProvided')} &nbsp;|&nbsp;{' '}
                    {s.scan_modality || 'MRI'}
                    {s.scan_sequence ? ` (${s.scan_sequence})` : ''}
                  </div>
                  <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginTop: 2 }}>
                    {t('support:previous.uploadedDate')}: {new Date(s.uploaded_at).toLocaleString()}
                  </div>
                  {s.patient_notes && (
                    <div style={{ fontSize: 12.5, color: 'var(--text-secondary)', marginTop: 4 }}>
                      {s.patient_notes}
                    </div>
                  )}
                </div>

                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', alignItems: 'center' }}>
                  <button type="button" className="btn btn-secondary btn-sm" onClick={() => handlePreview(s)}>
                    <Eye size={13} /> {t('support:previous.view')}
                  </button>
                  {s.has_previous_report && (
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => api.downloadHistoricalReport(s.historical_id, s.previous_report_filename)}
                    >
                      <Download size={13} /> {t('support:previous.downloadReport')}
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => onCompareWith && onCompareWith(s.historical_id)}
                  >
                    <Columns2 size={13} /> {t('support:previous.compare')}
                  </button>
                  {s.linked_analysis_scan_id ? (
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={() => onOpenResult && onOpenResult(s.linked_analysis_scan_id)}
                    >
                      <Activity size={13} /> {t('support:previous.viewAiReport')}
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={() => handleAnalyze(s)}
                      disabled={analyzingId === s.historical_id}
                    >
                      <Activity size={13} />
                      {analyzingId === s.historical_id
                        ? t('support:previous.analyzing')
                        : t('support:previous.analyzeBtn')}
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-danger-ghost btn-sm"
                    onClick={() => handleDelete(s.historical_id)}
                    aria-label={t('support:previous.delete')}
                    title={t('support:previous.delete')}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </section>

      {previewItem && (
        <div className="modal-backdrop" onClick={closePreview}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <div className="card-header">
              <div>
                <h3 className="card-title">{previewItem.historical_id} — {previewItem.original_filename}</h3>
                <p className="card-subtitle">
                  {previewItem.previous_hospital_name || t('common:status.notProvided')} &middot;{' '}
                  {previewItem.original_scan_date || t('common:status.notProvided')}
                </p>
              </div>
              <button type="button" className="icon-btn" onClick={closePreview} aria-label={t('support:previous.close')}>
                <X size={16} />
              </button>
            </div>
            <div className="mri-stage" style={{ borderRadius: 6 }}>
              {previewUrl ? (
                <img src={previewUrl} alt={previewItem.original_filename} className="mri-base-img" />
              ) : (
                <span className="spinner" />
              )}
            </div>
          </div>
        </div>
      )}

      <CameraCaptureModal
        isOpen={cameraOpen}
        onClose={() => setCameraOpen(false)}
        onCaptureFile={(file) => setScanFile(file)}
      />
    </div>
  );
}
