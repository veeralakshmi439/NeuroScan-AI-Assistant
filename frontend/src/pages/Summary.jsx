import React, { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { ClipboardList, Download, Upload } from 'lucide-react';
import { DualReportPanel, buildFallbackReports } from '../components/DualReportPanel';
import { EmptyState } from '../components/EmptyState';
import { ReviewStatusBadge } from '../components/StatusBadge';
import { api } from '../services/api';

export function SummaryPage({ result, user, onNavigate }) {
  const { t } = useTranslation(['reports', 'common', 'patient']);
  const [reportMode, setReportMode] = useState(user?.role === 'patient' ? 'patient' : 'doctor');
  const [copied, setCopied] = useState(false);
  const [downloadingPdf, setDownloadingPdf] = useState(false);
  const [pdfError, setPdfError] = useState(null);

  useEffect(() => {
    setReportMode(user?.role === 'patient' ? 'patient' : 'doctor');
  }, [user?.role]);

  if (!result) {
    return (
      <div className="card">
        <EmptyState
          icon={ClipboardList}
          title={t('reports:noSummary')}
          description={t('reports:noSummaryDesc')}
          action={
            <button type="button" className="btn btn-primary" onClick={() => onNavigate('upload')}>
              <Upload size={15} /> {t('reports:goToUpload')}
            </button>
          }
        />
      </div>
    );
  }

  const { doctorText, patientText } = buildFallbackReports(result, null);

  const handleCopy = async (text) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const handleDownloadPdf = async () => {
    const sid = result.scan_id || result.id;
    setDownloadingPdf(true);
    setPdfError(null);
    try {
      if (user?.role === 'doctor') {
        await api.downloadDoctorReportPdf(sid);
      } else {
        await api.downloadPatientReportPdf(sid);
      }
    } catch (err) {
      setPdfError(err.message || 'PDF download failed.');
    } finally {
      setDownloadingPdf(false);
    }
  };

  return (
    <div className="stack">
      <div className="card">
        <div className="card-header" style={{ flexWrap: 'wrap' }}>
          <div>
            <h2 className="card-title">{t('reports:scanOverview')}</h2>
            <p className="card-subtitle">
              {t('reports:scanOverviewDesc')}
            </p>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
            <ReviewStatusBadge status={result.status} />
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={handleDownloadPdf}
              disabled={downloadingPdf}
            >
              <Download size={14} />
              {downloadingPdf
                ? t('reports:generatingPdf')
                : user?.role === 'doctor'
                  ? t('reports:downloadProfessionalPdf')
                  : t('patient:downloadMyReport')}
            </button>
          </div>
        </div>
        {pdfError && <div className="banner banner-danger" style={{ marginBottom: 10 }}>{pdfError}</div>}

        <div className="kv-grid">
          <div className="kv-item">
            <div className="kv-label">{t('reports:scanId')}</div>
            <div className="kv-value">{result.scan_id || result.id}</div>
          </div>
          <div className="kv-item">
            <div className="kv-label">{t('reports:examinationDate')}</div>
            <div className="kv-value">{new Date(result.analyzed_at).toLocaleString()}</div>
          </div>
          <div className="kv-item">
            <div className="kv-label">{t('reports:analyzedSlices')}</div>
            <div className="kv-value">{result.slices_analyzed}</div>
          </div>
          <div className="kv-item">
            <div className="kv-label">{t('reports:flaggedSlices')}</div>
            <div className="kv-value">
              {result.flagged_slices_count}
              {result.flagged_slice_indices.length > 0
                ? ` (indices: ${result.flagged_slice_indices.join(', ')})`
                : ''}
            </div>
          </div>
          <div className="kv-item">
            <div className="kv-label">{t('reports:predictedClass')}</div>
            <div className="kv-value" style={{ textTransform: 'capitalize' }}>
              {result.prediction || result.overall_prediction}
            </div>
          </div>
          <div className="kv-item">
            <div className="kv-label">{t('reports:confidence')}</div>
            <div className="kv-value">
              {((result.confidence ?? result.overall_confidence) * 100).toFixed(1)}%
            </div>
          </div>
        </div>
      </div>

      <div className="card">
        <DualReportPanel
          mode={reportMode}
          onChangeMode={setReportMode}
          doctorText={doctorText}
          patientText={patientText}
          copied={copied}
          onCopy={handleCopy}
          title={t('reports:aiMriReport')}
          subtitle={t('reports:reportSubtitle')}
        />
      </div>
    </div>
  );
}
