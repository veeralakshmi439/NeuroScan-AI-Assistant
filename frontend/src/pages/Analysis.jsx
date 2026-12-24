import React, { useCallback, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import {
  Activity,
  AlertCircle,
  CheckCircle2,
  ClipboardCheck,
  Download,
  HeartHandshake,
  Stethoscope,
  Upload,
} from 'lucide-react';
import { EmptyState } from '../components/EmptyState';
import { ProbabilityChart } from '../components/ProbabilityChart';
import { SliceViewer } from '../components/SliceViewer';
import { ReviewStatusBadge } from '../components/StatusBadge';
import { api } from '../services/api';

export function AnalysisPage({ result, onNavigate }) {
  const { t } = useTranslation(['reports', 'patient', 'common']);
  const scanId = result?.scan_id || result?.id || null;

  const [report, setReport] = useState(null);
  const [loadingReport, setLoadingReport] = useState(false);
  const [reportError, setReportError] = useState(null);

  const [activeSliceIdx, setActiveSliceIdx] = useState(0);
  const [downloadingPdf, setDownloadingPdf] = useState(false);

  // Doctor review form state
  const [reviewStatusInput, setReviewStatusInput] = useState('Pending radiologist review');
  const [reviewCheckupDate, setReviewCheckupDate] = useState(new Date().toISOString().split('T')[0]);
  const [reviewCommentsInput, setReviewCommentsInput] = useState('');
  const [savingReview, setSavingReview] = useState(false);
  const [reviewSavedMsg, setReviewSavedMsg] = useState(null);

  const fetchReport = useCallback(async (id) => {
    if (!id) return;
    setLoadingReport(true);
    setReportError(null);
    try {
      const data = await api.getScanReport(id);
      setReport(data);
      if (data.role === 'doctor') {
        setReviewStatusInput(data.clinical_review?.status || 'Pending radiologist review');
        setReviewCheckupDate(
          data.clinical_review?.checkup_date || new Date().toISOString().split('T')[0]
        );
        setReviewCommentsInput(data.clinical_review?.comments || '');
      }
      if (data.flagged_slices?.length > 0) {
        setActiveSliceIdx(data.flagged_slices[0]);
      } else {
        setActiveSliceIdx(0);
      }
    } catch (err) {
      setReport(null);
      setReportError(err.message || 'Unable to load authorized scan report.');
    } finally {
      setLoadingReport(false);
    }
  }, []);

  useEffect(() => {
    setReviewSavedMsg(null);
    if (scanId) fetchReport(scanId);
    else setReport(null);
  }, [scanId, fetchReport]);

  if (!result || !scanId) {
    return (
      <div className="card">
        <EmptyState
          icon={Activity}
          title={t('reports:noActiveAnalysis')}
          description={t('reports:noActiveAnalysisDesc')}
          action={
            <button type="button" className="btn btn-primary" onClick={() => onNavigate('upload')}>
              <Upload size={15} /> {t('reports:goToUpload')}
            </button>
          }
        />
      </div>
    );
  }

  if (loadingReport) {
    return (
      <div className="card" style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <span className="spinner" /> {t('reports:loadingReport')}
      </div>
    );
  }

  if (reportError || !report) {
    return (
      <div className="banner banner-danger">
        <AlertCircle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
        <div>{reportError || 'Report unavailable.'}</div>
      </div>
    );
  }

  const handleDownloadPdf = async () => {
    setDownloadingPdf(true);
    setReportError(null);
    try {
      const fallback =
        report.role === 'doctor'
          ? `professional_mri_report_${report.scan_id}.pdf`
          : `patient_mri_summary_${report.scan_id}.pdf`;
      await api.downloadScanReportPdf(report.scan_id, fallback, report.role);
    } catch (err) {
      setReportError(err.message || 'PDF download failed.');
    } finally {
      setDownloadingPdf(false);
    }
  };

  const handleSaveReview = async (e) => {
    e.preventDefault();
    setSavingReview(true);
    setReviewSavedMsg(null);
    setReportError(null);
    try {
      const updated = await api.submitClinicalReview(report.scan_id, {
        status: reviewStatusInput,
        comments: reviewCommentsInput,
        checkup_date: reviewCheckupDate || null,
      });
      setReport(updated);
      setReviewSavedMsg('Clinical review status saved.');
    } catch (err) {
      setReportError(err.message || 'Failed to update clinical review.');
    } finally {
      setSavingReview(false);
    }
  };

  // ==================== PATIENT VIEW (backend-verified role === 'patient') ====================
  if (report.role === 'patient') {
    const pSlices = report.visualization?.slice_predictions || [];
    const activePSlice = pSlices[activeSliceIdx] || pSlices[0] || report.visualization;
    const origSrc = activePSlice?.original_image || report.visualization?.original_image;
    const overSrc = activePSlice?.overlay_image || report.visualization?.overlay_image;

    return (
      <div className="stack">
        <div className="card" style={{ borderLeft: '4px solid var(--primary)' }}>
          <div className="card-header" style={{ flexWrap: 'wrap', marginBottom: 6 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <HeartHandshake size={22} color="var(--primary)" />
              <div>
                <h2 className="card-title" style={{ fontSize: 18 }}>{report.heading}</h2>
                <p className="card-subtitle">{t('patient:simpleSubtitle')}</p>
              </div>
            </div>
            <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
              <button
                type="button"
                className="btn btn-secondary"
                onClick={() => onNavigate && onNavigate('summary')}
              >
                {t('patient:viewMyReport')}
              </button>
              <button
                type="button"
                className="btn btn-primary"
                onClick={handleDownloadPdf}
                disabled={downloadingPdf}
              >
                <Download size={15} />
                {downloadingPdf ? t('patient:preparingPdf') : t('patient:downloadMyReport')}
              </button>
            </div>
          </div>
        </div>

        {/* A. Your Scan Information */}
        <section className="card">
          <h3 className="card-title" style={{ marginBottom: 12 }}>{t('patient:secA')}</h3>
          <div className="grid-4">
            <div className="kv-item">
              <div className="kv-label">{t('patient:scanId')}</div>
              <div className="kv-value">{report.scan_info.scan_id}</div>
            </div>
            <div className="kv-item">
              <div className="kv-label">{t('patient:scanDate')}</div>
              <div className="kv-value" style={{ fontSize: 13 }}>{report.scan_info.scan_date}</div>
            </div>
            <div className="kv-item">
              <div className="kv-label">{t('patient:scanType')}</div>
              <div className="kv-value">{report.scan_info.scan_type}</div>
            </div>
            <div className="kv-item">
              <div className="kv-label">{t('patient:analysisStatus')}</div>
              <div className="kv-value">{report.scan_info.analysis_status}</div>
            </div>
          </div>
        </section>

        {/* B & C. What Did the AI Find & Understanding Your Result */}
        <div className="grid-2">
          <section className="card">
            <h3 className="card-title" style={{ marginBottom: 8 }}>{t('patient:secB')}</h3>
            <p style={{ margin: 0, fontSize: 14, lineHeight: 1.65, color: 'var(--text)' }}>
              {report.what_ai_found}
            </p>
          </section>
          <section className="card">
            <h3 className="card-title" style={{ marginBottom: 8 }}>{t('patient:secC')}</h3>
            <p style={{ margin: 0, fontSize: 14, lineHeight: 1.65, color: 'var(--text)' }}>
              {report.understanding_result}
            </p>
          </section>
        </div>

        {/* D. Understanding the Highlighted Image */}
        <section className="card viewer-card">
          <div style={{ marginBottom: 12 }}>
            <h3 className="card-title" style={{ color: '#f0fdfa', marginBottom: 4 }}>
              {t('patient:secD')}
            </h3>
            <p style={{ margin: 0, fontSize: 13, color: '#d1e7dd' }}>
              {report.highlighted_image_note}
            </p>
          </div>

          <div className="viewer-grid compare">
            <div className="viewer-panel">
              <div className="viewer-panel-header">
                <span>{t('patient:originalMri')}</span>
              </div>
              <div className="mri-stage">
                {origSrc ? (
                  <img src={origSrc} alt="Original MRI Scan" className="mri-base-img" />
                ) : (
                  <div style={{ color: '#94a3b8' }}>{t('common:status.notAvailable')}</div>
                )}
              </div>
            </div>
            <div className="viewer-panel">
              <div className="viewer-panel-header">
                <span>{t('patient:highlightedMri')}</span>
              </div>
              <div className="mri-stage">
                {overSrc ? (
                  <img src={overSrc} alt="AI Highlighted MRI Scan" className="mri-base-img" />
                ) : origSrc ? (
                  <img src={origSrc} alt="MRI Scan" className="mri-base-img" />
                ) : (
                  <div style={{ color: '#94a3b8' }}>{t('common:status.notAvailable')}</div>
                )}
              </div>
            </div>
          </div>

          <div className="viewer-subbar" style={{ marginTop: 12 }}>
            <div className="heatmap-legend">
              <span className="legend-label">{t('patient:lessAttention')}</span>
              <span className="legend-bar" />
              <span className="legend-label legend-high">{t('patient:moreAttention')}</span>
            </div>
          </div>
        </section>

        {/* E & F. What to Do Next & Important Information */}
        <div className="grid-2">
          <section className="card" style={{ background: 'var(--primary-soft)', borderColor: 'var(--primary-border)' }}>
            <h3 className="card-title" style={{ color: 'var(--primary)', marginBottom: 6 }}>
              {t('patient:secE')}
            </h3>
            <p style={{ margin: 0, fontSize: 14, lineHeight: 1.6, color: 'var(--text)', whiteSpace: 'pre-line' }}>
              {report.next_steps}
            </p>
          </section>
          <section className="card">
            <h3 className="card-title" style={{ marginBottom: 6 }}>
              {t('patient:secF')}
            </h3>
            <p style={{ margin: 0, fontSize: 14, lineHeight: 1.6, color: 'var(--text-secondary)' }}>
              {report.important_info}
            </p>
          </section>
        </div>

        {report.doctor_comments && (
          <section className="card" style={{ borderLeft: '4px solid var(--primary)' }}>
            <h3 className="card-title" style={{ marginBottom: 6 }}>{t('patient:doctorNotes')}</h3>
            <p style={{ margin: 0, fontSize: 14, color: 'var(--text)', whiteSpace: 'pre-wrap' }}>
              {report.doctor_comments}
            </p>
          </section>
        )}
      </div>
    );
  }

  // ==================== DOCTOR VIEW (backend-verified role === 'doctor') ====================
  const ex = report.examination;
  const cl = report.classification;
  const slices = cl.slice_predictions || [];
  const activeSlice = slices[activeSliceIdx] || slices[0] || {};
  const flaggedList = cl.flagged_slices || [];

  return (
    <div className="stack">
      <div className="card" style={{ borderLeft: '4px solid var(--primary)' }}>
        <div className="card-header" style={{ flexWrap: 'wrap', marginBottom: 0 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <Stethoscope size={22} color="var(--primary)" />
            <div>
              <h2 className="card-title" style={{ fontSize: 18 }}>{report.heading}</h2>
              <p className="card-subtitle">
                {t('reports:authorizedView')} &middot; Model: {cl.model_version}
              </p>
            </div>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button
              type="button"
              className="btn btn-secondary"
              onClick={() => onNavigate && onNavigate('summary')}
            >
              {t('reports:viewProfessionalReport')}
            </button>
            <button
              type="button"
              className="btn btn-primary"
              onClick={handleDownloadPdf}
              disabled={downloadingPdf}
            >
              <Download size={15} />
              {downloadingPdf ? t('reports:generatingPdf') : t('reports:downloadProfessionalPdf')}
            </button>
          </div>
        </div>
      </div>

      {/* A. Patient & Examination Details */}
      <section className="card">
        <h3 className="card-title" style={{ marginBottom: 12 }}>{t('reports:secA')}</h3>
        <div className="grid-4">
          <div className="kv-item"><div className="kv-label">{t('reports:patientId')}</div><div className="kv-value">{ex.patient_id}</div></div>
          <div className="kv-item"><div className="kv-label">{t('reports:patientName')}</div><div className="kv-value">{ex.patient_name}</div></div>
          <div className="kv-item"><div className="kv-label">{t('reports:scanId')}</div><div className="kv-value">{ex.scan_id}</div></div>
          <div className="kv-item"><div className="kv-label">{t('reports:modality')}</div><div className="kv-value">{ex.modality}</div></div>
          <div className="kv-item"><div className="kv-label">{t('reports:scanType')}</div><div className="kv-value">{ex.scan_type}</div></div>
          <div className="kv-item"><div className="kv-label">{t('reports:analyzedSlices')}</div><div className="kv-value">{ex.analyzed_slices}</div></div>
          <div className="kv-item"><div className="kv-label">{t('reports:examinationDate')}</div><div className="kv-value" style={{ fontSize: 12.5 }}>{ex.examination_date}</div></div>
        </div>
      </section>

      {/* B. AI Classification Results */}
      <section className="card">
        <h3 className="card-title" style={{ marginBottom: 12 }}>{t('reports:secB')}</h3>
        <div className="grid-4" style={{ marginBottom: 14 }}>
          <div className="kv-item">
            <div className="kv-label">{t('reports:predictedClass')}</div>
            <div className="kv-value" style={{ textTransform: 'capitalize' }}>{cl.predicted_class}</div>
          </div>
          <div className="kv-item">
            <div className="kv-label">{t('reports:modelConfidence')}</div>
            <div className="kv-value" style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
              <span>{cl.model_confidence !== null ? `${(cl.model_confidence * 100).toFixed(1)}%` : t('common:status.notAvailable')}</span>
              {cl.confidence_tier && cl.confidence_tier !== 'Not available' && (
                <span className={`badge ${cl.is_uncertain ? 'badge-warning' : 'badge-success'}`}>
                  {cl.confidence_tier}
                </span>
              )}
            </div>
          </div>
          <div className="kv-item">
            <div className="kv-label">{t('reports:flaggedSlices')}</div>
            <div className="kv-value">
              {cl.flagged_slices_count} {flaggedList.length ? `(#${flaggedList.join(', #')})` : ''}
            </div>
          </div>
          <div className="kv-item">
            <div className="kv-label">{t('reports:screeningStatus')}</div>
            <div style={{ marginTop: 2 }}>
              <ReviewStatusBadge status={flaggedList.length > 0 ? 'flagged_for_review' : 'no_flag_detected'} />
            </div>
          </div>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>{t('reports:sliceNum')}</th>
                <th>{t('reports:predictedClass')}</th>
                <th>{t('reports:confidence')}</th>
                <th>{t('reports:nonNormalProb')}</th>
                <th>{t('reports:flagged')}</th>
              </tr>
            </thead>
            <tbody>
              {slices.map((s, idx) => (
                <tr
                  key={s.slice_index}
                  onClick={() => setActiveSliceIdx(idx)}
                  style={{ cursor: 'pointer', background: idx === activeSliceIdx ? 'var(--hover-row)' : undefined }}
                >
                  <td style={{ fontWeight: 600 }}>#{s.slice_index}</td>
                  <td style={{ textTransform: 'capitalize' }}>{s.predicted_class}</td>
                  <td>{s.confidence !== null ? `${(s.confidence * 100).toFixed(1)}%` : t('common:status.notAvailable')}</td>
                  <td>{s.abnormal_probability !== null ? `${(s.abnormal_probability * 100).toFixed(1)}%` : t('common:status.notAvailable')}</td>
                  <td>{s.flagged ? <span className="badge badge-danger">{t('common:status.yes')}</span> : <span className="badge badge-success">{t('common:status.no')}</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* C. MRI Visualization */}
      <section className="card viewer-card">
        <div className="card-header" style={{ flexWrap: 'wrap' }}>
          <div>
            <h3 className="card-title" style={{ color: '#f0fdfa' }}>
              {t('reports:secC')}
            </h3>
            <p className="card-subtitle" style={{ color: '#d1e7dd' }}>
              {t('reports:sliceNum')}{activeSlice.slice_index ?? 0} &middot; {activeSlice.predicted_class} (
              {activeSlice.confidence !== null ? `${(activeSlice.confidence * 100).toFixed(1)}%` : 'N/A'})
            </p>
          </div>
        </div>
        <SliceViewer
          slices={slices}
          activeIndex={activeSliceIdx}
          onChangeIndex={setActiveSliceIdx}
          scanId={report.scan_id}
        />
      </section>

      {/* D & E. AI Findings & Clinical Review Status */}
      <div className="grid-2">
        <section className="card stack" style={{ gap: 12 }}>
          <h3 className="card-title">{t('reports:secD')}</h3>
          <ProbabilityChart
            probabilities={activeSlice.probabilities || cl.probabilities}
            predictedClass={activeSlice.predicted_class || cl.predicted_class}
          />
        </section>

        <section className="card">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 10 }}>
            <ClipboardCheck size={18} color="var(--primary)" />
            <h3 className="card-title">{t('reports:secE')}</h3>
          </div>

            <div className="kv-grid" style={{ marginBottom: 14 }}>
              <div className="kv-item">
                <div className="kv-label">{t('reports:currentStatus')}</div>
                <div className="kv-value">{report.clinical_review.status}</div>
              </div>
              <div className="kv-item">
                <div className="kv-label">{t('reports:reviewedBy')}</div>
                <div className="kv-value">{report.clinical_review.reviewed_by_name}</div>
              </div>
              <div className="kv-item">
                <div className="kv-label">{t('reports:checkupDate')}</div>
                <div className="kv-value">{report.clinical_review.checkup_date || t('common:status.notRecorded')}</div>
              </div>
            </div>

            <form onSubmit={handleSaveReview} className="auth-form">
              <div className="grid-2" style={{ gap: 10 }}>
                <div className="field">
                  <label htmlFor="review-status-select">{t('reports:updateReviewStatus')}</label>
                  <select
                    id="review-status-select"
                    value={reviewStatusInput}
                    onChange={(e) => setReviewStatusInput(e.target.value)}
                    style={{ padding: '8px 10px', border: '1px solid var(--border-strong)', borderRadius: 6 }}
                  >
                    <option value="Pending radiologist review">{t('common:status.pendingReview')}</option>
                    <option value="Reviewed">{t('common:status.reviewed')}</option>
                  </select>
                </div>
                <div className="field">
                  <label htmlFor="review-checkup-date">{t('reports:checkupDate')}</label>
                  <input
                    id="review-checkup-date"
                    type="date"
                    value={reviewCheckupDate}
                    onChange={(e) => setReviewCheckupDate(e.target.value)}
                    style={{ padding: '7px 10px', border: '1px solid var(--border-strong)', borderRadius: 6 }}
                  />
                </div>
              </div>
              <div className="field">
                <label htmlFor="review-comments-input">{t('reports:reviewComments')}</label>
                <textarea
                  id="review-comments-input"
                  rows={3}
                  placeholder={t('reports:reviewPlaceholder')}
                  value={reviewCommentsInput}
                  onChange={(e) => setReviewCommentsInput(e.target.value)}
                  style={{
                    padding: '8px 10px',
                    border: '1px solid var(--border-strong)',
                    borderRadius: 6,
                    resize: 'vertical',
                  }}
                />
              </div>
              {reviewSavedMsg && (
                <div className="banner banner-success">
                  <CheckCircle2 size={16} />
                  <span>{t('reports:reviewSaved')}</span>
                </div>
              )}
              <button type="submit" className="btn btn-primary" disabled={savingReview}>
                {savingReview ? t('common:actions.saving') : t('reports:saveReview')}
              </button>
            </form>
          </section>
      </div>
    </div>
  );
}
