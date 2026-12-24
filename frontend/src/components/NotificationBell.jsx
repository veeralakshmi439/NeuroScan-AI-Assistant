import React, { useCallback, useEffect, useRef, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Bell, Check, CheckCheck, Trash2 } from 'lucide-react';
import { api } from '../services/api';

function formatTimestamp(iso) {
  if (!iso) return '';
  try {
    return new Date(iso).toLocaleString();
  } catch {
    return iso;
  }
}

export function NotificationBell({ user, onOpenScan, onOpenPatient, onViewAll }) {
  const { t } = useTranslation();
  const [open, setOpen] = useState(false);
  const [items, setItems] = useState([]);
  const [unreadCount, setUnreadCount] = useState(0);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const rootRef = useRef(null);

  const loadUnread = useCallback(async () => {
    if (!user) return;
    try {
      const res = await api.getUnreadNotificationCount();
      setUnreadCount(Number(res?.unread_count || 0));
    } catch {
      // keep silent during background polling
    }
  }, [user]);

  const loadList = useCallback(async () => {
    if (!user) return;
    setLoading(true);
    setError(null);
    try {
      const rows = await api.getNotifications(25);
      setItems(Array.isArray(rows) ? rows : []);
      setUnreadCount((Array.isArray(rows) ? rows : []).filter((r) => !r.is_read).length);
    } catch (err) {
      setError(err.message || 'Could not load notifications.');
    } finally {
      setLoading(false);
    }
  }, [user]);

  useEffect(() => {
    if (!user) return;
    loadUnread();
    const timer = setInterval(loadUnread, 30000);
    return () => clearInterval(timer);
  }, [user, loadUnread]);

  useEffect(() => {
    if (!open) return;
    const onDocClick = (e) => {
      if (rootRef.current && !rootRef.current.contains(e.target)) setOpen(false);
    };
    const onKey = (e) => {
      if (e.key === 'Escape') setOpen(false);
    };
    document.addEventListener('mousedown', onDocClick);
    document.addEventListener('keydown', onKey);
    return () => {
      document.removeEventListener('mousedown', onDocClick);
      document.removeEventListener('keydown', onKey);
    };
  }, [open]);

  const handleToggle = () => {
    const next = !open;
    setOpen(next);
    if (next) loadList();
  };

  const handleMarkRead = async (n) => {
    if (n.is_read) return;
    try {
      await api.markNotificationRead(n.id);
      setItems((prev) => prev.map((x) => (x.id === n.id ? { ...x, is_read: true } : x)));
      setUnreadCount((c) => Math.max(0, c - 1));
    } catch (err) {
      setError(err.message || 'Failed to mark notification as read.');
    }
  };

  const handleMarkAll = async () => {
    try {
      await api.markAllNotificationsRead();
      setItems((prev) => prev.map((x) => ({ ...x, is_read: true })));
      setUnreadCount(0);
    } catch (err) {
      setError(err.message || 'Failed to mark all as read.');
    }
  };

  const handleDelete = async (n, e) => {
    e.stopPropagation();
    try {
      await api.deleteNotification(n.id);
      setItems((prev) => prev.filter((x) => x.id !== n.id));
      if (!n.is_read) setUnreadCount((c) => Math.max(0, c - 1));
    } catch (err) {
      setError(err.message || 'Failed to delete notification.');
    }
  };

  const handleItemClick = async (n) => {
    if (!n.is_read) await handleMarkRead(n);
    setOpen(false);
    if (n.related_scan_id && typeof onOpenScan === 'function') {
      onOpenScan(n.related_scan_id);
    } else if (n.related_patient_id && user?.role === 'doctor' && typeof onOpenPatient === 'function') {
      onOpenPatient(n.related_patient_id);
    }
  };

  return (
    <div className="notif-wrap" ref={rootRef}>
      <button
        type="button"
        className="icon-btn notif-btn"
        onClick={handleToggle}
        aria-label={
          unreadCount > 0
            ? `${t('header.notifications')} (${t('header.unreadCount', { count: unreadCount })})`
            : t('header.notifications')
        }
        aria-expanded={open}
        aria-haspopup="menu"
        title={t('header.notifications')}
      >
        <Bell size={18} />
        {unreadCount > 0 && (
          <span className="notif-badge" aria-hidden="true">
            {unreadCount > 99 ? '99+' : unreadCount}
          </span>
        )}
      </button>

      {open && (
        <div className="notif-popover" role="dialog" aria-label="Notifications panel">
          <div className="notif-header">
            <div className="notif-title-row">
              <span className="notif-heading">{t('notifications.title')}</span>
              {unreadCount > 0 && (
                <span className="badge badge-danger">{t('notifications.newBadge', { count: unreadCount })}</span>
              )}
            </div>
            {items.some((i) => !i.is_read) && (
              <button type="button" className="link-btn notif-action-link" onClick={handleMarkAll}>
                <CheckCheck size={14} /> {t('notifications.markAllRead')}
              </button>
            )}
          </div>

          {error && <div className="notif-error">{error}</div>}

          <div className="notif-list">
            {loading ? (
              <div className="notif-empty">
                <span className="spinner" /> {t('notifications.loading')}
              </div>
            ) : items.length === 0 ? (
              <div className="notif-empty">
                {t('notifications.empty')}
              </div>
            ) : (
              items.map((n) => (
                <div
                  key={n.id}
                  className={`notif-item ${n.is_read ? '' : 'unread'}`}
                  role="button"
                  tabIndex={0}
                  onClick={() => handleItemClick(n)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault();
                      handleItemClick(n);
                    }
                  }}
                >
                  <span className={`notif-dot ${n.is_read ? 'read' : ''}`} aria-hidden="true" />
                  <div className="notif-content">
                    <div className="notif-item-title">{n.title}</div>
                    <div className="notif-item-msg">{n.message}</div>
                    <div className="notif-item-time">{formatTimestamp(n.created_at)}</div>
                  </div>
                  <div className="notif-item-actions">
                    {!n.is_read && (
                      <button
                        type="button"
                        className="notif-mini-btn"
                        aria-label={t('notifications.markRead')}
                        title={t('notifications.markRead')}
                        onClick={(e) => {
                          e.stopPropagation();
                          handleMarkRead(n);
                        }}
                      >
                        <Check size={13} />
                      </button>
                    )}
                    <button
                      type="button"
                      className="notif-mini-btn danger"
                      aria-label={t('notifications.delete')}
                      title={t('notifications.delete')}
                      onClick={(e) => handleDelete(n, e)}
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                </div>
              ))
            )}
          </div>

          <div className="notif-footer">
            <button
              type="button"
              className="link-btn"
              onClick={() => {
                setOpen(false);
                if (typeof onViewAll === 'function') onViewAll();
              }}
            >
              {t('notifications.viewAll')}
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
