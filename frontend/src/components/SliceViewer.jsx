import React, { useEffect, useRef, useState } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  Columns2,
  Download,
  Eye,
  EyeOff,
  Flag,
  Image as ImageIcon,
  Layers,
  RotateCcw,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';

export function SliceViewer({ slices, activeIndex, onChangeIndex, scanId }) {
  const active = slices[activeIndex] || slices[0];
  const [viewMode, setViewMode] = useState('compare'); // 'compare' | 'original' | 'overlay'
  const [showOverlay, setShowOverlay] = useState(true);
  const [opacity, setOpacity] = useState(0.5);
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const dragRef = useRef({ dragging: false, startX: 0, startY: 0, originX: 0, originY: 0 });

  useEffect(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, [activeIndex, scanId]);

  if (!active) return null;

  const originalSrc = active.original_image || active.preview_data_url || null;
  const heatmapSrc = active.heatmap_image || null;
  const overlayDownloadSrc = active.overlay_image || originalSrc;
  const hasVis = Boolean(active.visualization_available && heatmapSrc);

  const handleZoom = (delta) => {
    setZoom((prev) => {
      const next = Math.min(4, Math.max(1, Number((prev + delta).toFixed(2))));
      if (next === 1) setPan({ x: 0, y: 0 });
      return next;
    });
  };

  const resetView = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  };

  const startDrag = (e) => {
    if (zoom <= 1) return;
    e.preventDefault();
    dragRef.current = {
      dragging: true,
      startX: e.clientX,
      startY: e.clientY,
      originX: pan.x,
      originY: pan.y,
    };
  };

  const onDrag = (e) => {
    if (!dragRef.current.dragging) return;
    const dx = e.clientX - dragRef.current.startX;
    const dy = e.clientY - dragRef.current.startY;
    setPan({ x: dragRef.current.originX + dx, y: dragRef.current.originY + dy });
  };

  const stopDrag = () => {
    dragRef.current.dragging = false;
  };

  const handleDownload = () => {
    if (!overlayDownloadSrc) return;
    const link = document.createElement('a');
    link.href = overlayDownloadSrc;
    link.download = `${scanId || 'mri'}_slice_${active.slice_index}_gradcam.png`;
    document.body.appendChild(link);
    link.click();
    link.remove();
  };

  const imgTransformStyle = {
    transform: `translate(${pan.x}px, ${pan.y}px) scale(${zoom})`,
    transformOrigin: 'center center',
    cursor: zoom > 1 ? 'grab' : 'default',
  };

  const renderPanel = (title, withHeatmap) => (
    <div className="viewer-panel">
      <div className="viewer-panel-header">
        <span>{title}</span>
        {withHeatmap && hasVis ? (
          <span className="badge badge-primary">Grad-CAM Attention</span>
        ) : (
          <span className="badge badge-neutral">Original Input</span>
        )}
      </div>
      <div
        className="mri-stage"
        onMouseDown={startDrag}
        onMouseMove={onDrag}
        onMouseUp={stopDrag}
        onMouseLeave={stopDrag}
      >
        {originalSrc ? (
          <div className="mri-transform-layer" style={imgTransformStyle}>
            <img
              src={originalSrc}
              alt={`${title} slice ${active.slice_index}`}
              draggable={false}
              className="mri-base-img"
            />
            {withHeatmap && hasVis && showOverlay && (
              <img
                src={heatmapSrc}
                alt={`Grad-CAM attention heatmap for slice ${active.slice_index}`}
                draggable={false}
                className="mri-heatmap-img"
                style={{ opacity }}
              />
            )}
          </div>
        ) : (
          <div style={{ color: '#94a3b8', fontSize: 13 }}>Original scan image unavailable.</div>
        )}

        <div className="slice-flag-pill">
          {active.flagged ? (
            <span className="badge badge-danger">
              <Flag size={12} />
              Flagged Slice
            </span>
          ) : (
            <span className="badge badge-success">Not Flagged</span>
          )}
        </div>
      </div>
    </div>
  );

  return (
    <div className="viewer-shell">
      {/* Toolbar */}
      <div className="viewer-toolbar">
        <div className="viewer-btn-group" role="group" aria-label="View mode">
          <button
            type="button"
            className={`viewer-btn ${viewMode === 'compare' ? 'active' : ''}`}
            onClick={() => setViewMode('compare')}
          >
            <Columns2 size={14} /> Side-by-Side
          </button>
          <button
            type="button"
            className={`viewer-btn ${viewMode === 'original' ? 'active' : ''}`}
            onClick={() => setViewMode('original')}
          >
            <ImageIcon size={14} /> Original MRI
          </button>
          <button
            type="button"
            className={`viewer-btn ${viewMode === 'overlay' ? 'active' : ''}`}
            onClick={() => setViewMode('overlay')}
          >
            <Layers size={14} /> AI Highlighted
          </button>
        </div>

        <div className="viewer-btn-group" role="group" aria-label="Image controls">
          <button type="button" className="viewer-btn" onClick={() => handleZoom(0.25)} title="Zoom in">
            <ZoomIn size={14} />
          </button>
          <span className="viewer-zoom-readout">{Math.round(zoom * 100)}%</span>
          <button type="button" className="viewer-btn" onClick={() => handleZoom(-0.25)} title="Zoom out">
            <ZoomOut size={14} />
          </button>
          <button type="button" className="viewer-btn" onClick={resetView} title="Reset view">
            <RotateCcw size={14} /> Reset
          </button>
          <button
            type="button"
            className="viewer-btn"
            onClick={() => setShowOverlay((v) => !v)}
            disabled={!hasVis || viewMode === 'original'}
            title="Show or hide heatmap overlay"
          >
            {showOverlay ? <Eye size={14} /> : <EyeOff size={14} />}
            {showOverlay ? 'Hide Overlay' : 'Show Overlay'}
          </button>
          <button
            type="button"
            className="viewer-btn"
            onClick={handleDownload}
            disabled={!overlayDownloadSrc}
            title="Download visualization PNG"
          >
            <Download size={14} /> Download
          </button>
        </div>
      </div>

      {/* Opacity & Color Legend */}
      <div className="viewer-subbar">
        <label className="opacity-control">
          <span>Heatmap Opacity: <strong>{Math.round(opacity * 100)}%</strong></span>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={opacity}
            onChange={(e) => setOpacity(Number(e.target.value))}
            disabled={!hasVis || !showOverlay}
          />
        </label>

        <div className="heatmap-legend" aria-label="Heatmap color legend">
          <span className="legend-label">Lower</span>
          <span className="legend-bar" />
          <span className="legend-label">Medium (Yellow)</span>
          <span className="legend-label legend-high">Higher Attention (Red)</span>
        </div>
      </div>

      {/* Unavailable notice when heatmap cannot be generated */}
      {!hasVis && (
        <div className="viewer-unavailable">
          Abnormal region localization is currently unavailable for this model.
          {active.attention_summary && active.attention_summary !== 'Abnormal region localization is currently unavailable for this model.'
            ? ` (${active.attention_summary})`
            : ' Upload and re-analyze the scan to generate Grad-CAM visualizations.'}
        </div>
      )}

      {/* Viewport Panels */}
      <div className={`viewer-grid ${viewMode === 'compare' ? 'compare' : 'single'}`}>
        {(viewMode === 'compare' || viewMode === 'original') &&
          renderPanel('Original MRI Scan', false)}
        {(viewMode === 'compare' || viewMode === 'overlay') &&
          renderPanel('AI Highlighted MRI Scan', true)}
      </div>

      {zoom > 1 && (
        <div className="viewer-hint">
          Click and drag inside either image to pan. Zoom and pan remain synchronized in side-by-side mode.
        </div>
      )}

      {/* Multi-slice navigation */}
      {slices.length > 1 && (
        <div className="viewer-slice-nav">
          <div className="slice-controls" style={{ marginTop: 0 }}>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onChangeIndex(Math.max(0, activeIndex - 1))}
              disabled={activeIndex === 0}
            >
              <ChevronLeft size={15} />
              Prev
            </button>
            <input
              type="range"
              min={0}
              max={slices.length - 1}
              value={activeIndex}
              onChange={(e) => onChangeIndex(Number(e.target.value))}
              style={{ flex: 1 }}
              aria-label="Slice navigation"
            />
            <span style={{ fontSize: 12.5, color: '#cbd5e1', minWidth: 82, textAlign: 'center' }}>
              Slice {activeIndex + 1} / {slices.length}
            </span>
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => onChangeIndex(Math.min(slices.length - 1, activeIndex + 1))}
              disabled={activeIndex === slices.length - 1}
            >
              Next
              <ChevronRight size={15} />
            </button>
          </div>

          <div className="slice-strip">
            {slices.map((s, idx) => (
              <button
                key={s.slice_index}
                type="button"
                className={`slice-chip ${idx === activeIndex ? 'active' : ''} ${s.flagged ? 'flagged' : ''}`}
                onClick={() => onChangeIndex(idx)}
                title={
                  s.flagged
                    ? `Slice ${s.slice_index}: flagged (${s.predicted_class})`
                    : `Slice ${s.slice_index}: ${s.predicted_class}`
                }
              >
                #{s.slice_index}
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
