import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import {
  AlertCircle,
  Camera,
  Check,
  ImagePlus,
  RotateCcw,
  SwitchCamera,
  X,
  Zap,
  ZapOff,
} from 'lucide-react';

export function CameraCaptureModal({ isOpen, onClose, onCaptureFile, onFallbackGallery }) {
  const { t } = useTranslation(['support', 'common']);
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const nativeInputRef = useRef(null);

  const [facingMode, setFacingMode] = useState('environment');
  const [starting, setStarting] = useState(false);
  const [errorMsg, setErrorMsg] = useState(null);
  const [torchSupported, setTorchSupported] = useState(false);
  const [torchOn, setTorchOn] = useState(false);

  const [previewUrl, setPreviewUrl] = useState(null);
  const [capturedFile, setCapturedFile] = useState(null);

  const stopStream = useCallback(() => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((tr) => tr.stop());
      streamRef.current = null;
    }
    setTorchSupported(false);
    setTorchOn(false);
  }, []);

  const clearPreview = useCallback(() => {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    setCapturedFile(null);
  }, [previewUrl]);

  const startCamera = useCallback(
    async (mode = facingMode) => {
      stopStream();
      setErrorMsg(null);

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setErrorMsg(t('support:camera.notAvailable'));
        return;
      }

      setStarting(true);
      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: mode },
            width: { ideal: 1920 },
            height: { ideal: 1080 },
          },
          audio: false,
        });
        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play().catch(() => {});
        }
        const track = stream.getVideoTracks()[0];
        if (track && typeof track.getCapabilities === 'function') {
          const caps = track.getCapabilities();
          setTorchSupported(Boolean(caps && caps.torch));
        }
      } catch (err) {
        if (err?.name === 'NotAllowedError' || err?.name === 'PermissionDeniedError') {
          setErrorMsg(t('support:camera.accessDenied'));
        } else {
          setErrorMsg(t('support:camera.notAvailable'));
        }
      } finally {
        setStarting(false);
      }
    },
    [facingMode, stopStream, t]
  );

  useEffect(() => {
    if (isOpen) {
      startCamera(facingMode);
    } else {
      stopStream();
      clearPreview();
    }
    return () => {
      stopStream();
    };
  }, [isOpen]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleClose = () => {
    stopStream();
    clearPreview();
    onClose();
  };

  const handleSwitchCamera = () => {
    const next = facingMode === 'environment' ? 'user' : 'environment';
    setFacingMode(next);
    startCamera(next);
  };

  const handleToggleTorch = async () => {
    const track = streamRef.current?.getVideoTracks()?.[0];
    if (!track) return;
    const next = !torchOn;
    try {
      await track.applyConstraints({ advanced: [{ torch: next }] });
      setTorchOn(next);
    } catch {
      setTorchSupported(false);
    }
  };

  const handleCapture = () => {
    const video = videoRef.current;
    if (!video || !video.videoWidth || !video.videoHeight) return;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    // Use high-quality JPEG (0.95) to preserve diagnostic clarity without excessive payload size
    canvas.toBlob(
      (blob) => {
        if (!blob) return;
        const filename = `mri_camera_${Date.now()}.jpg`;
        const file = new File([blob], filename, { type: 'image/jpeg' });
        const url = URL.createObjectURL(blob);
        stopStream();
        setCapturedFile(file);
        setPreviewUrl(url);
      },
      'image/jpeg',
      0.95
    );
  };

  const handleRetake = () => {
    clearPreview();
    startCamera(facingMode);
  };

  const handleUseImage = () => {
    if (!capturedFile) return;
    const fileToSend = capturedFile;
    stopStream();
    setPreviewUrl(null);
    setCapturedFile(null);
    onClose();
    onCaptureFile(fileToSend);
  };

  const handleNativeCapture = (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    stopStream();
    clearPreview();
    onClose();
    onCaptureFile(file);
  };

  if (!isOpen) return null;

  return (
    <div className="modal-backdrop camera-backdrop" onClick={handleClose} role="dialog" aria-modal="true" aria-label={t('support:camera.modalTitle')}>
      <div className="modal-card camera-modal" onClick={(e) => e.stopPropagation()}>
        <div className="card-header" style={{ marginBottom: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Camera size={18} color="var(--primary)" />
            <h3 className="card-title">{t('support:camera.modalTitle')}</h3>
          </div>
          <button type="button" className="icon-btn" onClick={handleClose} aria-label={t('support:camera.cancel')}>
            <X size={16} />
          </button>
        </div>

        <div className="banner banner-warning" style={{ marginBottom: 10, fontSize: 12 }}>
          <AlertCircle size={15} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>{t('support:camera.filmNotice')}</span>
        </div>

        <div className="camera-stage">
          {previewUrl ? (
            <img src={previewUrl} alt={t('support:camera.capturedPreview')} className="camera-preview-img" />
          ) : errorMsg ? (
            <div className="camera-error-box">
              <AlertCircle size={28} color="#f87171" />
              <p>{errorMsg}</p>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', justifyContent: 'center' }}>
                <input
                  ref={nativeInputRef}
                  type="file"
                  accept="image/*"
                  capture="environment"
                  style={{ display: 'none' }}
                  onChange={handleNativeCapture}
                />
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() => nativeInputRef.current?.click()}
                >
                  <Camera size={14} /> {t('support:camera.nativeCameraBtn')}
                </button>
                {onFallbackGallery && (
                  <button
                    type="button"
                    className="btn btn-secondary btn-sm"
                    onClick={() => {
                      handleClose();
                      onFallbackGallery();
                    }}
                  >
                    <ImagePlus size={14} /> {t('support:camera.galleryBtn')}
                  </button>
                )}
              </div>
            </div>
          ) : (
            <>
              <video ref={videoRef} playsInline muted autoPlay className="camera-video" />
              {starting && (
                <div className="camera-loading">
                  <span className="spinner" /> {t('support:camera.starting')}
                </div>
              )}
            </>
          )}
        </div>

        <div className="camera-controls">
          {previewUrl ? (
            <>
              <button type="button" className="btn btn-secondary" onClick={handleRetake}>
                <RotateCcw size={15} /> {t('support:camera.retake')}
              </button>
              <button type="button" className="btn btn-primary" onClick={handleUseImage}>
                <Check size={16} /> {t('support:camera.useImage')}
              </button>
            </>
          ) : !errorMsg ? (
            <>
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={handleSwitchCamera}
                disabled={starting}
                aria-label={t('support:camera.switchCamera')}
              >
                <SwitchCamera size={16} /> {t('support:camera.switchCamera')}
              </button>
              <button
                type="button"
                className="camera-shutter-btn"
                onClick={handleCapture}
                disabled={starting}
                aria-label={t('support:camera.takePhoto')}
                title={t('support:camera.takePhoto')}
              >
                <span className="camera-shutter-inner" />
              </button>
              {torchSupported ? (
                <button
                  type="button"
                  className="btn btn-secondary btn-sm"
                  onClick={handleToggleTorch}
                  aria-label={torchOn ? t('support:camera.flashOff') : t('support:camera.flashOn')}
                >
                  {torchOn ? <Zap size={16} /> : <ZapOff size={16} />}
                  {torchOn ? t('support:camera.flashOn') : t('support:camera.flashOff')}
                </button>
              ) : (
                <button type="button" className="btn btn-secondary btn-sm" onClick={handleClose}>
                  {t('support:camera.cancel')}
                </button>
              )}
            </>
          ) : (
            <button type="button" className="btn btn-secondary" onClick={handleClose}>
              {t('support:camera.cancel')}
            </button>
          )}
        </div>
      </div>
    </div>
  );
}
