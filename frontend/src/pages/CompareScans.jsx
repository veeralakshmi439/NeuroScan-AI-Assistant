import React, { useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { AlertCircle, Columns2 } from 'lucide-react';
import { api } from '../services/api';

export function CompareScansPage({ history, initialHistoricalId }) {
  const { t } = useTranslation(['support', 'common']);
  const [historicalList, setHistoricalList] = useState([]);
  const [selectedHistId, setSelectedHistId] = useState(initialHistoricalId || '');
  const [selectedCurrId, setSelectedCurrId] = useState(history?.[0]?.id || '');

  const [histImgUrl, setHistImgUrl] = useState(null);
  const [currImgUrl, setCurrImgUrl] = useState(null);

  useEffect(() => {
    api
      .getHistoricalScans()
      .then((rows) => {
        const list = Array.isArray(rows) ? rows : [];
        setHistoricalList(list);
        if (!initialHistoricalId && list.length > 0) {
          setSelectedHistId(list[0].historical_id);
        }
      })
      .catch(() => setHistoricalList([]));
  }, [initialHistoricalId]);

  useEffect(() => {
    if (initialHistoricalId) setSelectedHistId(initialHistoricalId);
  }, [initialHistoricalId]);

  useEffect(() => {
    if (!selectedCurrId && history?.length > 0) {
      setSelectedCurrId(history[0].id);
    }
  }, [history, selectedCurrId]);

  useEffect(() => {
    let active = true;
    let objUrl = null;
    setHistImgUrl(null);
    if (!selectedHistId) return;
    api
      .fetchHistoricalImageObjectUrl(selectedHistId)
      .then((u) => {
        objUrl = u;
        if (active) setHistImgUrl(u);
      })
      .catch(() => {});
    return () => {
      active = false;
      if (objUrl) URL.revokeObjectURL(objUrl);
    };
  }, [selectedHistId]);

  useEffect(() => {
    let active = true;
    setCurrImgUrl(null);
    if (!selectedCurrId) return;
    api
      .getScanResults(selectedCurrId)
      .then((res) => {
        if (active) {
          setCurrImgUrl(res?.original_image || res?.slice_predictions?.[0]?.preview_data_url || null);
        }
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [selectedCurrId]);

  const activeHist = historicalList.find((h) => h.historical_id === selectedHistId) || null;
  const activeCurr = (history || []).find((h) => h.id === selectedCurrId) || null;

  return (
    <div className="stack">
      <div className="card" style={{ borderLeft: '4px solid var(--primary)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <Columns2 size={22} color="var(--primary)" />
          <div>
            <h2 className="card-title" style={{ fontSize: 18 }}>{t('support:compare.title')}</h2>
            <p className="card-subtitle">{t('support:compare.subtitle')}</p>
          </div>
        </div>
      </div>

      <div className="banner banner-warning">
        <AlertCircle size={17} style={{ flexShrink: 0, marginTop: 2 }} />
        <span>{t('support:compare.note')}</span>
      </div>

      <section className="card">
        <div className="grid-2" style={{ gap: 16 }}>
          <div className="field">
            <label htmlFor="cmp-prev">{t('support:compare.prevSelect')}</label>
            <select id="cmp-prev" value={selectedHistId} onChange={(e) => setSelectedHistId(e.target.value)}>
              <option value="">{t('support:compare.choosePrev')}</option>
              {historicalList.map((h) => (
                <option key={h.historical_id} value={h.historical_id}>
                  {h.historical_id} — {h.original_scan_date || t('common:status.notProvided')}{' '}
                  {h.previous_hospital_name ? `(${h.previous_hospital_name})` : ''}
                </option>
              ))}
            </select>
            {historicalList.length === 0 && (
              <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>{t('support:compare.nonePrev')}</span>
            )}
          </div>

          <div className="field">
            <label htmlFor="cmp-curr">{t('support:compare.currSelect')}</label>
            <select id="cmp-curr" value={selectedCurrId} onChange={(e) => setSelectedCurrId(e.target.value)}>
              <option value="">{t('support:compare.chooseCurr')}</option>
              {(history || []).map((c) => (
                <option key={c.id} value={c.id}>
                  {c.id} — {new Date(c.analyzed_at).toLocaleDateString()} ({c.filename})
                </option>
              ))}
            </select>
            {(!history || history.length === 0) && (
              <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>{t('support:compare.noneCurr')}</span>
            )}
          </div>
        </div>
      </section>

      <section className="card viewer-card">
        <div className="viewer-grid compare">
          <div className="viewer-panel">
            <div className="viewer-panel-header">
              <span>{t('support:compare.prevHeader')}</span>
              <span className="badge badge-warning">{activeHist?.original_scan_date || t('common:status.notProvided')}</span>
            </div>
            <div className="mri-stage">
              {histImgUrl ? (
                <img src={histImgUrl} alt="Previous MRI scan" className="mri-base-img" />
              ) : (
                <div style={{ color: '#94a3b8', fontSize: 13 }}>{t('support:compare.choosePrev')}</div>
              )}
            </div>
            {activeHist && (
              <div style={{ padding: '8px 12px', fontSize: 12, color: '#cfe0f5', borderTop: '1px solid #1f3350' }}>
                {activeHist.previous_hospital_name || t('common:status.notProvided')} &middot;{' '}
                {activeHist.scan_modality || 'MRI'}
                {activeHist.scan_sequence ? ` / ${activeHist.scan_sequence}` : ''}
              </div>
            )}
          </div>

          <div className="viewer-panel">
            <div className="viewer-panel-header">
              <span>{t('support:compare.currHeader')}</span>
              <span className="badge badge-primary">
                {activeCurr ? new Date(activeCurr.analyzed_at).toLocaleDateString() : t('common:status.notProvided')}
              </span>
            </div>
            <div className="mri-stage">
              {currImgUrl ? (
                <img src={currImgUrl} alt="Current MRI scan" className="mri-base-img" />
              ) : (
                <div style={{ color: '#94a3b8', fontSize: 13 }}>{t('support:compare.chooseCurr')}</div>
              )}
            </div>
            {activeCurr && (
              <div style={{ padding: '8px 12px', fontSize: 12, color: '#cfe0f5', borderTop: '1px solid #1f3350' }}>
                {activeCurr.filename} &middot; {activeCurr.scan_type || 'Brain MRI'}
              </div>
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
