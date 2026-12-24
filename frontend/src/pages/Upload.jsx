import React, { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { AlertCircle, Camera, CheckCircle2, FileImage, ImagePlus, Play, UploadCloud, UserCheck, UserPlus } from 'lucide-react';
import { CameraCaptureModal } from '../components/CameraCapture';
import { api } from '../services/api';

function formatBytes(bytes) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function UploadPage({
  user,
  health,
  preselectedPatient,
  onNavigate,
  onClearResult,
  onAnalysisComplete,
}) {
  const { t } = useTranslation(['doctor', 'support', 'common']);
  const isDoctor = user?.role === 'doctor';
  const inputRef = useRef(null);

  const [patients, setPatients] = useState([]);
  const [selectedPatientId, setSelectedPatientId] = useState(preselectedPatient?.patient_id || '');
  const [modality, setModality] = useState('MRI');
  const [scanType, setScanType] = useState('Brain MRI');

  const [dragging, setDragging] = useState(false);
  const [selectedFile, setSelectedFile] = useState(null);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploading, setUploading] = useState(false);
  const [uploadInfo, setUploadInfo] = useState(null);
  const [analyzing, setAnalyzing] = useState(false);
  const [threshold, setThreshold] = useState(0.5);
  const [error, setError] = useState(null);
  const [errorTitle, setErrorTitle] = useState('Validation Error');
  const [inconclusiveMsg, setInconclusiveMsg] = useState(null);
  const [qualityWarnings, setQualityWarnings] = useState([]);
  const [cameraOpen, setCameraOpen] = useState(false);

  useEffect(() => {
    if (isDoctor) {
      api
        .getPatients()
        .then((rows) => {
          setPatients(rows);
          if (preselectedPatient?.patient_id) {
            setSelectedPatientId(preselectedPatient.patient_id);
          }
        })
        .catch(() => setPatients([]));
    }
  }, [isDoctor, preselectedPatient]);

  const selectedPatient = patients.find((p) => p.patient_id === selectedPatientId) || null;

  const supportedFormats = health?.supported_formats || ['.bmp', '.jpeg', '.jpg', '.png', '.tif', '.tiff'];
  const maxMb = 50;

  const classifyErrorTitle = (err) => {
    if (err?.status === 415) return t('doctor:unsupportedTitle');
    if (err?.reasonCode === 'NON_MRI_GRAPHIC' || err?.reasonCode === 'LIKELY_NON_MRI_COLOR_IMAGE' || err?.reasonCode === 'LIKELY_NON_MRI_DOCUMENT') {
      return t('doctor:invalidGraphicTitle');
    }
    if (err?.reasonCode === 'CORRUPTED_OR_UNREADABLE_IMAGE' || err?.status === 400) return t('doctor:unreadableTitle');
    if (err?.reasonCode === 'EMPTY_OR_UNIFORM_IMAGE' || err?.status === 422) return t('doctor:invalidImageTitle');
    return t('doctor:invalidImageTitle');
  };

  const handleFileChosen = async (file) => {
    if (!file) return;
    setError(null);
    setInconclusiveMsg(null);
    setQualityWarnings([]);
    setUploadInfo(null);
    setSelectedFile(file);
    // Clear any stale previous analysis result / Grad-CAM overlay immediately
    if (typeof onClearResult === 'function') onClearResult();

    if (isDoctor && !selectedPatientId) {
      setErrorTitle('Patient Required');
      setError('Please select a registered patient before uploading an MRI scan.');
      return;
    }

    if (file.size === 0) {
      setErrorTitle('Invalid MRI Image');
      setError('The uploaded image appears empty or contains a single colour. Please upload a valid brain MRI scan.');
      return;
    }
    if (file.size > maxMb * 1024 * 1024) {
      setErrorTitle('Unsupported Image');
      setError(`File exceeds the ${maxMb} MB maximum size limit.`);
      return;
    }

    setUploading(true);
    setUploadProgress(0);
    try {
      const info = await api.uploadScan(file, setUploadProgress);
      setUploadInfo(info);
      setQualityWarnings(info?.validation?.warnings || []);
    } catch (err) {
      setErrorTitle(classifyErrorTitle(err));
      setError(err.message || 'Upload validation failed.');
    } finally {
      setUploading(false);
    }
  };

  const handleAnalyze = async () => {
    if (!uploadInfo) return;
    if (isDoctor && !selectedPatientId) {
      setErrorTitle('Patient Required');
      setError('Please select a patient record to associate this MRI scan.');
      return;
    }
    setError(null);
    setInconclusiveMsg(null);
    setAnalyzing(true);
    try {
      const meta = isDoctor
        ? { patient_id: selectedPatientId, modality, scan_type: scanType }
        : { modality, scan_type: scanType };
      const result = await api.analyzeScan(uploadInfo.upload_id, threshold, meta);
      if (result?.status === 'LOW_CONFIDENCE' || result?.prediction_available === false) {
        if (typeof onClearResult === 'function') onClearResult();
        setInconclusiveMsg(
          result.message ||
            'AI analysis is inconclusive. The model could not make a sufficiently confident classification. Please request a radiologist review.'
        );
        setUploadInfo(null);
        return;
      }
      onAnalysisComplete(result);
    } catch (err) {
      if (typeof onClearResult === 'function') onClearResult();
      setErrorTitle(classifyErrorTitle(err));
      setError(err.message || 'Analysis failed.');
    } finally {
      setAnalyzing(false);
    }
  };

  return (
    <div className="stack">
      {health && !health.model_ready && (
        <div className="banner banner-warning">
          <AlertCircle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <strong>Model checkpoint not loaded.</strong> You can upload and validate MRI files
            right now, but running analysis requires <code>model_weights/best_model.pt</code>.
          </div>
        </div>
      )}

      {/* Doctor Patient Selection */}
      {isDoctor && (
        <div className="card">
          <div className="card-header" style={{ marginBottom: 10 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
              <UserCheck size={18} color="var(--primary)" />
              <div>
                <h2 className="card-title">Step 1: Select Patient</h2>
                <p className="card-subtitle">Every doctor-uploaded MRI scan must be linked to a registered patient.</p>
              </div>
            </div>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onNavigate('register-patient')}
            >
              <UserPlus size={14} /> New Patient
            </button>
          </div>

          <div className="grid-3">
            <div className="field">
              <label htmlFor="upload-patient-select">Patient Record *</label>
              <select
                id="upload-patient-select"
                value={selectedPatientId}
                onChange={(e) => {
                  setSelectedPatientId(e.target.value);
                  setError(null);
                }}
                style={{ padding: '9px 11px', border: '1px solid var(--border-strong)', borderRadius: 6 }}
              >
                <option value="">-- Select Registered Patient --</option>
                {patients.map((p) => (
                  <option key={p.patient_id} value={p.patient_id}>
                    {p.full_name} ({p.patient_id})
                  </option>
                ))}
              </select>
            </div>
            <div className="field">
              <label htmlFor="upload-modality">Modality</label>
              <input
                id="upload-modality"
                type="text"
                value={modality}
                onChange={(e) => setModality(e.target.value)}
              />
            </div>
            <div className="field">
              <label htmlFor="upload-scan-type">Scan Type</label>
              <input
                id="upload-scan-type"
                type="text"
                value={scanType}
                onChange={(e) => setScanType(e.target.value)}
              />
            </div>
          </div>

          {selectedPatient && (
            <div className="banner banner-info" style={{ marginTop: 12 }}>
              <CheckCircle2 size={16} style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                Selected Patient: <strong>{selectedPatient.full_name}</strong> &middot; Patient ID:{' '}
                <strong>{selectedPatient.patient_id}</strong> &middot; Age:{' '}
                {selectedPatient.age ?? 'N/A'}
              </div>
            </div>
          )}

          {patients.length === 0 && (
            <div className="banner banner-warning" style={{ marginTop: 12 }}>
              No registered patients yet. Click <strong>New Patient</strong> above to register a
              patient before uploading an MRI scan.
            </div>
          )}
        </div>
      )}

      <div className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">{isDoctor ? 'Step 2: Upload Brain MRI Scan' : 'Upload Brain MRI Scan'}</h2>
            <p className="card-subtitle">
              Supported formats: {supportedFormats.join(', ')} (max {maxMb} MB).
            </p>
          </div>
        </div>

        <div
          className={`dropzone ${dragging ? 'dragging' : ''}`}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            handleFileChosen(e.dataTransfer.files?.[0]);
          }}
          onClick={() => inputRef.current?.click()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') inputRef.current?.click();
          }}
        >
          <input
            ref={inputRef}
            type="file"
            style={{ display: 'none' }}
            accept={supportedFormats.join(',')}
            onChange={(e) => handleFileChosen(e.target.files?.[0])}
          />
          <UploadCloud size={36} color="var(--primary)" strokeWidth={1.6} />
          <p style={{ fontWeight: 600, margin: '10px 0 4px' }}>
            {t('doctor:dropzoneText')}
          </p>
          <p style={{ fontSize: 12.5, color: 'var(--text-muted)', margin: 0 }}>
            {t('doctor:dropzoneSubtext')}
          </p>
        </div>

        <div className="upload-actions-row">
          <button
            type="button"
            className="btn btn-secondary"
            onClick={() => inputRef.current?.click()}
          >
            <ImagePlus size={16} /> {t('support:camera.galleryBtn')}
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => {
              if (isDoctor && !selectedPatientId) {
                setErrorTitle(t('doctor:patientRequired'));
                setError(t('doctor:selectPatientError'));
                return;
              }
              setCameraOpen(true);
            }}
          >
            <Camera size={16} /> {t('support:camera.captureBtn')}
          </button>
        </div>

        <p style={{ fontSize: 11.8, color: 'var(--text-muted)', textAlign: 'center', margin: '10px 0 0' }}>
          {t('support:camera.filmNotice')}
        </p>

        <CameraCaptureModal
          isOpen={cameraOpen}
          onClose={() => setCameraOpen(false)}
          onCaptureFile={(file) => handleFileChosen(file)}
          onFallbackGallery={() => inputRef.current?.click()}
        />

        {uploading && (
          <div style={{ marginTop: 16 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5, marginBottom: 6 }}>
              <span>Uploading {selectedFile?.name}...</span>
              <span>{uploadProgress}%</span>
            </div>
            <div className="progress-track">
              <div className="progress-fill" style={{ width: `${uploadProgress}%` }} />
            </div>
          </div>
        )}

        {error && (
          <div
            className="banner banner-danger"
            style={{ marginTop: 16, flexDirection: 'column', gap: 10, padding: 16 }}
            role="alert"
          >
            <div style={{ display: 'flex', gap: 10, alignItems: 'flex-start' }}>
              <AlertCircle size={20} style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                <div style={{ fontWeight: 700, fontSize: 14.5, marginBottom: 4 }}>{errorTitle}</div>
                <div>{error}</div>
                {(errorTitle === t('doctor:invalidGraphicTitle') || errorTitle === 'Invalid Image – Brain MRI Not Detected') && (
                  <div style={{ marginTop: 6, fontSize: 12.5 }}>
                    {t('doctor:invalidGraphicHint')}
                  </div>
                )}
              </div>
            </div>
            <div>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => {
                  setError(null);
                  setSelectedFile(null);
                  setUploadInfo(null);
                  inputRef.current?.click();
                }}
              >
                <UploadCloud size={14} /> {t('common:actions.uploadAnother')}
              </button>
            </div>
          </div>
        )}

        {inconclusiveMsg && (
          <div className="banner banner-warning" style={{ marginTop: 16 }}>
            <AlertCircle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>
              <strong>Analysis Inconclusive:</strong> {inconclusiveMsg}
            </div>
          </div>
        )}

        {qualityWarnings.length > 0 && uploadInfo && (
          <div className="banner banner-warning" style={{ marginTop: 16 }}>
            <AlertCircle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
            <div>
              <strong>Image Quality Warning:</strong>{' '}
              {qualityWarnings.map((w) => w.message).join(' ')}
            </div>
          </div>
        )}

        {uploadInfo && (
          <div style={{ marginTop: 18 }}>
            <div className="banner banner-success" style={{ marginBottom: 14 }}>
              <CheckCircle2 size={17} style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                <strong>File validated and ready for analysis.</strong> Upload ID:{' '}
                <code>{uploadInfo.upload_id}</code>
              </div>
            </div>

            <div className="kv-grid">
              <div className="kv-item">
                <div className="kv-label">Filename</div>
                <div className="kv-value" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <FileImage size={15} color="var(--primary)" />
                  {uploadInfo.filename}
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">Format &amp; Size</div>
                <div className="kv-value">
                  {uploadInfo.file_format} &middot; {formatBytes(uploadInfo.file_size_bytes)}
                </div>
              </div>
              <div className="kv-item">
                <div className="kv-label">Slices Detected</div>
                <div className="kv-value">{uploadInfo.slices_detected}</div>
              </div>
              <div className="kv-item">
                <div className="kv-label">Image Dimensions</div>
                <div className="kv-value">
                  {uploadInfo.dimensions.width} &times; {uploadInfo.dimensions.height} px
                </div>
              </div>
            </div>

            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                flexWrap: 'wrap',
                gap: 14,
                marginTop: 18,
                paddingTop: 16,
                borderTop: '1px solid var(--border)',
              }}
            >
              <label style={{ display: 'flex', alignItems: 'center', gap: 10, fontSize: 13 }}>
                <span style={{ color: 'var(--text-secondary)', fontWeight: 500 }}>
                  Abnormality flag threshold: <strong>{Math.round(threshold * 100)}%</strong>
                </span>
                <input
                  type="range"
                  min={0.1}
                  max={0.95}
                  step={0.05}
                  value={threshold}
                  onChange={(e) => setThreshold(Number(e.target.value))}
                />
              </label>

              <button
                type="button"
                className="btn btn-primary"
                onClick={handleAnalyze}
                disabled={analyzing || (isDoctor && !selectedPatientId)}
              >
                {analyzing ? (
                  <>
                    <span className="spinner" style={{ width: 15, height: 15, borderTopColor: '#fff' }} />
                    Analyzing...
                  </>
                ) : (
                  <>
                    <Play size={15} /> Analyze MRI Scan
                  </>
                )}
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
