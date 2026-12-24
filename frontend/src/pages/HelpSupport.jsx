import React, { useCallback, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import {
  AlertCircle,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Download,
  HelpCircle,
  MessageSquarePlus,
  Send,
} from 'lucide-react';
import { api } from '../services/api';

const CATEGORIES = [
  'Login problem',
  'MRI upload problem',
  'AI analysis problem',
  'Report download problem',
  'Technical issue',
  'Other',
];

export function HelpSupportPage({ user }) {
  const { t } = useTranslation(['support', 'common']);
  const [openFaq, setOpenFaq] = useState(0);
  const [requests, setRequests] = useState([]);
  const [loadingReqs, setLoadingReqs] = useState(true);

  const [subject, setSubject] = useState('');
  const [category, setCategory] = useState('Technical issue');
  const [description, setDescription] = useState('');
  const [attachment, setAttachment] = useState(null);
  const [submitting, setSubmitting] = useState(false);
  const [submitSuccess, setSubmitSuccess] = useState(null);
  const [error, setError] = useState(null);

  const faqs = t('support:faqs', { returnObjects: true });
  const faqList = Array.isArray(faqs) ? faqs : [];
  const guideItemsRaw =
    user?.role === 'doctor'
      ? t('support:doctorGuide', { returnObjects: true })
      : t('support:patientGuide', { returnObjects: true });
  const guideItems = Array.isArray(guideItemsRaw) ? guideItemsRaw : [];

  const loadRequests = useCallback(async () => {
    setLoadingReqs(true);
    try {
      const rows = await api.getSupportRequests();
      setRequests(Array.isArray(rows) ? rows : []);
    } catch {
      setRequests([]);
    } finally {
      setLoadingReqs(false);
    }
  }, []);

  useEffect(() => {
    loadRequests();
  }, [loadRequests]);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError(null);
    setSubmitSuccess(null);
    if (subject.trim().length < 3 || description.trim().length < 10) {
      setError('Please enter a subject (min 3 chars) and description (min 10 chars).');
      return;
    }
    setSubmitting(true);
    try {
      const fd = new FormData();
      fd.append('subject', subject.trim());
      fd.append('category', category);
      fd.append('description', description.trim());
      if (attachment) fd.append('attachment', attachment);
      await api.submitSupportRequest(fd);
      setSubject('');
      setDescription('');
      setAttachment(null);
      setSubmitSuccess(t('support:submitSuccess'));
      loadRequests();
    } catch (err) {
      setError(err.message || 'Could not submit support request.');
    } finally {
      setSubmitting(false);
    }
  };

  const statusBadge = (st) => {
    const label = t(`support:statuses.${st}`, { defaultValue: st });
    if (st === 'Resolved') return <span className="badge badge-success">{label}</span>;
    if (st === 'In Progress') return <span className="badge badge-warning">{label}</span>;
    return <span className="badge badge-primary">{label}</span>;
  };

  return (
    <div className="stack">
      <div className="card" style={{ borderLeft: '4px solid var(--primary)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <HelpCircle size={22} color="var(--primary)" />
          <div>
            <h2 className="card-title" style={{ fontSize: 18 }}>{t('support:title')}</h2>
            <p className="card-subtitle">{t('support:subtitle')}</p>
          </div>
        </div>
      </div>

      {/* A. Frequently Asked Questions */}
      <section className="card">
        <h3 className="card-title" style={{ marginBottom: 12 }}>{t('support:faqTitle')}</h3>
        <div className="faq-list">
          {faqList.map((item, idx) => {
            const isOpen = openFaq === idx;
            return (
              <div key={idx} className="faq-item">
                <button
                  type="button"
                  className="faq-question"
                  aria-expanded={isOpen}
                  onClick={() => setOpenFaq(isOpen ? -1 : idx)}
                >
                  <span>{item.q}</span>
                  {isOpen ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
                </button>
                {isOpen && <div className="faq-answer">{item.a}</div>}
              </div>
            );
          })}
        </div>
      </section>

      {/* B. User Guide */}
      <section className="card">
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 10 }}>
          <BookOpen size={18} color="var(--primary)" />
          <h3 className="card-title">
            {t('support:guideTitle')} —{' '}
            {user?.role === 'doctor' ? t('support:doctorGuideTitle') : t('support:patientGuideTitle')}
          </h3>
        </div>
        <ol className="guide-list">
          {guideItems.map((step, i) => (
            <li key={i}>{step}</li>
          ))}
        </ol>
      </section>

      {/* C & D. Contact Support + Request History */}
      <div className="grid-2">
        <section className="card">
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6 }}>
            <MessageSquarePlus size={18} color="var(--primary)" />
            <h3 className="card-title">{t('support:contactTitle')}</h3>
          </div>
          <p className="card-subtitle" style={{ marginBottom: 14 }}>{t('support:contactNote')}</p>

          <form onSubmit={handleSubmit} className="auth-form">
            <div className="field">
              <label htmlFor="sup-subject">{t('support:subject')}</label>
              <input
                id="sup-subject"
                type="text"
                placeholder={t('support:subjectPlaceholder')}
                value={subject}
                onChange={(e) => setSubject(e.target.value)}
                required
              />
            </div>

            <div className="field">
              <label htmlFor="sup-cat">{t('support:category')}</label>
              <select
                id="sup-cat"
                value={category}
                onChange={(e) => setCategory(e.target.value)}
              >
                {CATEGORIES.map((c) => (
                  <option key={c} value={c}>
                    {t(`support:categories.${c}`, { defaultValue: c })}
                  </option>
                ))}
              </select>
            </div>

            <div className="field">
              <label htmlFor="sup-desc">{t('support:description')}</label>
              <textarea
                id="sup-desc"
                rows={4}
                placeholder={t('support:descPlaceholder')}
                value={description}
                onChange={(e) => setDescription(e.target.value)}
                required
              />
            </div>

            <div className="field">
              <label htmlFor="sup-att">{t('support:attachment')}</label>
              <input
                id="sup-att"
                type="file"
                accept=".png,.jpg,.jpeg,.pdf,.txt"
                onChange={(e) => setAttachment(e.target.files?.[0] || null)}
              />
            </div>

            {error && (
              <div className="banner banner-danger">
                <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                <span>{error}</span>
              </div>
            )}
            {submitSuccess && (
              <div className="banner banner-success">
                <CheckCircle2 size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                <span>{submitSuccess}</span>
              </div>
            )}

            <button type="submit" className="btn btn-primary" disabled={submitting}>
              <Send size={14} />
              {submitting ? t('support:submitting') : t('support:submit')}
            </button>
          </form>
        </section>

        <section className="card">
          <h3 className="card-title" style={{ marginBottom: 12 }}>{t('support:historyTitle')}</h3>
          {loadingReqs ? (
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: 'var(--text-muted)' }}>
              <span className="spinner" /> {t('common:actions.loading')}
            </div>
          ) : requests.length === 0 ? (
            <p style={{ color: 'var(--text-muted)', fontSize: 13.5, margin: 0 }}>
              {t('support:noRequests')}
            </p>
          ) : (
            <div className="stack" style={{ gap: 10 }}>
              {requests.map((r) => (
                <div key={r.id} className="kv-item">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                    <strong style={{ color: 'var(--text)' }}>#{r.id} — {r.subject}</strong>
                    {statusBadge(r.status)}
                  </div>
                  <div style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 3 }}>
                    {t(`support:categories.${r.category}`, { defaultValue: r.category })} &middot;{' '}
                    {new Date(r.created_at).toLocaleString()}
                  </div>
                  <p style={{ margin: '6px 0 0', fontSize: 13, color: 'var(--text-secondary)', whiteSpace: 'pre-wrap' }}>
                    {r.description}
                  </p>
                  {r.has_attachment && (
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      style={{ marginTop: 8 }}
                      onClick={() => api.downloadSupportAttachment(r.id, r.attachment_filename)}
                    >
                      <Download size={13} /> {r.attachment_filename}
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
