import React, { useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Bot, Minus, Send, Trash2, X } from 'lucide-react';
import { SUPPORTED_LANGUAGES } from '../i18n';
import { api } from '../services/api';

const WELCOME = {
  doctor: {
    en: 'Hello Doctor! I can help you with patient registration, MRI analysis, scan history, report generation and application features.',
    te: 'నమస్కారం డాక్టర్! రోగి నమోదు, MRI విశ్లేషణ, స్కాన్ చరిత్ర, నివేదికల రూపకల్పన మరియు యాప్ ఫీచర్లలో నేను మీకు సహాయం చేయగలను.',
    hi: 'नमस्ते डॉक्टर! मैं रोगी पंजीकरण, MRI विश्लेषण, स्कैन इतिहास, रिपोर्ट बनाने और एप्लिकेशन सुविधाओं में आपकी मदद कर सकता हूं।',
  },
  patient: {
    en: 'Hello! I can help you upload your MRI scans, view your reports and understand how to use NeuroScan AI.',
    te: 'నమస్కారం! మీ MRI స్కాన్‌లను అప్‌లోడ్ చేయడం, మీ నివేదికలను చూడటం మరియు NeuroScan AI ని ఎలా ఉపయోగించాలో అర్థం చేసుకోవడంలో నేను సహాయం చేయగలను.',
    hi: 'नमस्ते! मैं आपके MRI स्कैन अपलोड करने, रिपोर्ट देखने और NeuroScan AI का उपयोग समझने में आपकी मदद कर सकता हूं।',
  },
};

const SUGGESTIONS = {
  doctor: {
    en: [
      'How to register a patient?',
      'How to upload MRI?',
      'How to view previous scans?',
      'How to download a report?',
    ],
    te: [
      'రోగిని ఎలా నమోదు చేయాలి?',
      'MRI స్కాన్ ఎలా అప్‌లోడ్ చేయాలి?',
      'మునుపటి స్కాన్‌లను ఎలా చూడాలి?',
      'నివేదికను ఎలా డౌన్‌లోడ్ చేయాలి?',
    ],
    hi: [
      'रोगी कैसे पंजीकृत करें?',
      'MRI कैसे अपलोड करें?',
      'पिछले स्कैन कैसे देखें?',
      'रिपोर्ट कैसे डाउनलोड करें?',
    ],
  },
  patient: {
    en: [
      'How to upload previous MRI?',
      'How to view my reports?',
      'What does my AI result mean?',
      'How to download my report?',
    ],
    te: [
      'మునుపటి MRI ఎలా అప్‌లోడ్ చేయాలి?',
      'నా నివేదికలను ఎలా చూడాలి?',
      'నా AI ఫలితం అర్థం ఏమిటి?',
      'నా నివేదికను ఎలా డౌన్‌లోడ్ చేయాలి?',
    ],
    hi: [
      'पिछला MRI कैसे अपलोड करें?',
      'मेरी रिपोर्ट कैसे देखें?',
      'मेरे AI परिणाम का क्या अर्थ है?',
      'मेरी रिपोर्ट कैसे डाउनलोड करें?',
    ],
  },
};

const PLACEHOLDERS = {
  en: 'Ask NeuroScan Assistant...',
  te: 'మీ ప్రశ్నను ఇక్కడ టైప్ చేయండి...',
  hi: 'अपना प्रश्न यहां लिखें...',
};

const ONLINE_LABEL = {
  en: 'Online',
  te: 'ఆన్‌లైన్',
  hi: 'ऑनलाइन',
};

export function SupportAssistant({ user, activePage, onOpenScan, onOpenPatient, onNavigate }) {
  const { i18n } = useTranslation();
  const appLang = ['en', 'te', 'hi'].includes(i18n.language?.slice(0, 2))
    ? i18n.language.slice(0, 2)
    : 'en';

  const [open, setOpen] = useState(false);
  const [minimized, setMinimized] = useState(false);
  const [chatLang, setChatLang] = useState(appLang);
  const [messages, setMessages] = useState([]);
  const [convId, setConvId] = useState(null);
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);
  const [error, setError] = useState(null);
  const [loadedHistory, setLoadedHistory] = useState(false);
  const endRef = useRef(null);

  const roleKey = user?.role === 'doctor' ? 'doctor' : 'patient';

  useEffect(() => {
    setChatLang(appLang);
  }, [appLang]);

  useEffect(() => {
    if (open && !loadedHistory && user) {
      api
        .getAssistantHistory()
        .then((rows) => {
          if (Array.isArray(rows) && rows.length > 0) {
            setMessages(rows);
            setConvId(rows[rows.length - 1].conversation_id || null);
          }
        })
        .catch(() => {})
        .finally(() => setLoadedHistory(true));
    }
  }, [open, loadedHistory, user]);

  useEffect(() => {
    if (open && !minimized) {
      endRef.current?.scrollIntoView({ behavior: 'smooth' });
    }
  }, [messages, open, minimized, sending]);

  if (!user) return null;

  const sendMessage = async (textOverride = null) => {
    const text = (textOverride ?? input).trim();
    if (!text || sending) return;
    setError(null);
    if (textOverride === null) setInput('');
    const tempUser = {
      id: `local-${Date.now()}`,
      sender: 'user',
      message: text,
      language: chatLang,
    };
    setMessages((prev) => [...prev, tempUser]);
    setSending(true);
    try {
      const res = await api.sendAssistantMessage({
        message: text,
        preferred_language: chatLang,
        current_page: activePage || 'dashboard',
        conversation_id: convId || undefined,
      });
      setConvId(res.conversation_id);
      if (res.language && ['en', 'te', 'hi'].includes(res.language)) {
        setChatLang(res.language);
      }
      setMessages((prev) => [
        ...prev,
        {
          id: res.message_id || `bot-${Date.now()}`,
          sender: 'assistant',
          message: res.reply,
          language: res.language,
          actions: Array.isArray(res.actions) ? res.actions : [],
          follow_ups: Array.isArray(res.follow_ups) ? res.follow_ups : [],
        },
      ]);
    } catch (err) {
      setError(err.message || 'Could not send message.');
    } finally {
      setSending(false);
    }
  };

  const handleClear = async () => {
    setError(null);
    try {
      await api.clearAssistantHistory();
    } catch {
      // clear UI regardless
    }
    setMessages([]);
    setConvId(null);
  };

  return (
    <div className="assistant-root">
      {open && (
        <div className={`assistant-window ${minimized ? 'minimized' : ''}`} role="dialog" aria-label="NeuroScan Assistant">
          <div className="assistant-header">
            <div className="assistant-header-left">
              <div className="assistant-bot-avatar">
                <Bot size={16} />
              </div>
              <div>
                <div className="assistant-name">NeuroScan Assistant</div>
                <div className="assistant-status">
                  <span className="assistant-online-dot" />
                  {ONLINE_LABEL[chatLang] || 'Online'}
                </div>
              </div>
            </div>

            <div className="assistant-header-actions">
              <select
                className="assistant-lang"
                value={chatLang}
                onChange={(e) => setChatLang(e.target.value)}
                aria-label="Assistant language"
              >
                {SUPPORTED_LANGUAGES.map((l) => (
                  <option key={l.code} value={l.code}>
                    {l.label}
                  </option>
                ))}
              </select>
              <button
                type="button"
                className="assistant-icon-btn"
                onClick={handleClear}
                title="Clear conversation"
                aria-label="Clear conversation"
              >
                <Trash2 size={14} />
              </button>
              <button
                type="button"
                className="assistant-icon-btn"
                onClick={() => setMinimized((m) => !m)}
                title="Minimize"
                aria-label="Minimize"
              >
                <Minus size={15} />
              </button>
              <button
                type="button"
                className="assistant-icon-btn"
                onClick={() => setOpen(false)}
                title="Close"
                aria-label="Close"
              >
                <X size={15} />
              </button>
            </div>
          </div>

          {!minimized && (
            <>
              <div className="assistant-messages">
                <div className="assistant-bubble bot">{WELCOME[roleKey][chatLang]}</div>
                {messages.length === 0 && (
                  <div className="assistant-chips">
                    {SUGGESTIONS[roleKey][chatLang].map((q) => (
                      <button
                        key={q}
                        type="button"
                        className="assistant-chip"
                        onClick={() => sendMessage(q)}
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                )}
                {messages.map((m) => (
                  <React.Fragment key={m.id}>
                    <div
                      className={`assistant-bubble ${m.sender === 'user' ? 'user' : 'bot'}`}
                    >
                      {m.message}
                      {m.sender === 'assistant' && m.actions?.length > 0 && (
                        <div className="assistant-actions">
                          {m.actions.map((act, idx) => (
                            <button
                              key={`${m.id}-act-${idx}`}
                              type="button"
                              className="assistant-action-btn"
                              onClick={() => {
                                if (act.type === 'open_scan' && onOpenScan) onOpenScan(act.scan_id);
                                else if (act.type === 'open_patient' && onOpenPatient) onOpenPatient(act.patient_id);
                                else if (act.type === 'navigate' && onNavigate) onNavigate(act.page);
                              }}
                            >
                              {act.label}
                            </button>
                          ))}
                        </div>
                      )}
                    </div>
                  </React.Fragment>
                ))}
                {!sending && messages.length > 0 && messages[messages.length - 1]?.follow_ups?.length > 0 && (
                  <div className="assistant-chips">
                    {messages[messages.length - 1].follow_ups.map((fq) => (
                      <button
                        key={fq}
                        type="button"
                        className="assistant-chip"
                        onClick={() => sendMessage(fq)}
                      >
                        {fq}
                      </button>
                    ))}
                  </div>
                )}
                {sending && (
                  <div className="assistant-bubble bot" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                    <span className="spinner" style={{ width: 13, height: 13 }} /> ...
                  </div>
                )}
                {error && <div className="assistant-error">{error}</div>}
                <div ref={endRef} />
              </div>

              <form
                className="assistant-input-row"
                onSubmit={(e) => {
                  e.preventDefault();
                  sendMessage();
                }}
              >
                <input
                  type="text"
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder={PLACEHOLDERS[chatLang]}
                  maxLength={1000}
                  disabled={sending}
                />
                <button
                  type="submit"
                  className="btn btn-primary btn-sm"
                  disabled={sending || !input.trim()}
                  aria-label="Send message"
                >
                  <Send size={14} />
                </button>
              </form>
            </>
          )}
        </div>
      )}

      {!open && (
        <button
          type="button"
          className="assistant-fab"
          onClick={() => {
            setOpen(true);
            setMinimized(false);
          }}
          aria-label="Open NeuroScan Assistant"
          title="NeuroScan Assistant"
        >
          <Bot size={22} />
        </button>
      )}
    </div>
  );
}
