import React, { useCallback, useEffect, useState } from 'react';
import { useTranslation } from 'react-i18next';
import { Bell, Check, CheckCheck, RefreshCw, Trash2 } from 'lucide-react';
import { EmptyState } from '../components/EmptyState';
import { api } from '../services/api';

export function NotificationsPage({ user, onOpenScan, onOpenPatient }) {
  const { t } = useTranslation();
  const [items, setItems] = useState([]);
  const [filter, setFilter] = useState('all');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const rows = await api.getNotifications(100);
      setItems(Array.isArray(rows) ? rows : []);
    } catch (err) {
      setError(err.message || 'Unable to load notifications.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const unreadCount = items.filter((i) => !i.is_read).length;
  const visible = filter === 'unread' ? items.filter((i) => !i.is_read) : items;

  const handleMarkRead = async (n) => {
    if (n.is_read) return;
    try {
      await api.markNotificationRead(n.id);
      setItems((prev) => prev.map((x) => (x.id === n.id ? { ...x, is_read: true } : x)));
    } catch (err) {
      setError(err.message || 'Failed to mark notification as read.');
    }
  };

  const handleMarkAll = async () => {
    try {
      await api.markAllNotificationsRead();
      setItems((prev) => prev.map((x) => ({ ...x, is_read: true })));
    } catch (err) {
      setError(err.message || 'Failed to mark all notifications as read.');
    }
  };

  const handleDelete = async (n) => {
    try {
      await api.deleteNotification(n.id);
      setItems((prev) => prev.filter((x) => x.id !== n.id));
    } catch (err) {
      setError(err.message || 'Failed to delete notification.');
    }
  };

  return (
    <div className="stack">
      <div className="card">
        <div className="card-header" style={{ flexWrap: 'wrap', marginBottom: 12 }}>
          <div>
            <h2 className="card-title" style={{ fontSize: 18 }}>{t('notifications.title')}</h2>
            <p className="card-subtitle">
              {unreadCount > 0 ? t('notifications.unreadSummary', { count: unreadCount }) : t('notifications.allRead')}
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button
              type="button"
              className={`btn btn-sm ${filter === 'all' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setFilter('all')}
            >
              {t('notifications.all')} ({items.length})
            </button>
            <button
              type="button"
              className={`btn btn-sm ${filter === 'unread' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setFilter('unread')}
            >
              {t('notifications.unread')} ({unreadCount})
            </button>
            <button type="button" className="btn btn-secondary btn-sm" onClick={load}>
              <RefreshCw size={14} /> {t('actions.refresh')}
            </button>
            {unreadCount > 0 && (
              <button type="button" className="btn btn-secondary btn-sm" onClick={handleMarkAll}>
                <CheckCheck size={14} /> {t('notifications.markAllRead')}
              </button>
            )}
          </div>
        </div>

        {error && <div className="banner banner-danger" style={{ marginBottom: 12 }}>{error}</div>}

        {loading ? (
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, padding: '24px 0', color: 'var(--text-muted)' }}>
            <span className="spinner" /> Loading notifications...
          </div>
        ) : visible.length === 0 ? (
          <EmptyState
            icon={Bell}
            title={t('notifications.empty')}
            description={
              filter === 'unread'
                ? t('notifications.emptyFilterHint')
                : t('notifications.emptyAllHint')
            }
          />
        ) : (
          <div className="notif-page-list">
            {visible.map((n) => (
              <div key={n.id} className={`notif-page-item ${n.is_read ? '' : 'unread'}`}>
                <span className={`notif-dot ${n.is_read ? 'read' : ''}`} aria-hidden="true" />
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                    <span style={{ fontWeight: 600, color: 'var(--text)' }}>{n.title}</span>
                    {!n.is_read && <span className="badge badge-danger">{t('notifications.unread')}</span>}
                  </div>
                  <div style={{ fontSize: 13, color: 'var(--text-secondary)', marginTop: 2 }}>
                    {n.message}
                  </div>
                  <div style={{ fontSize: 11.5, color: 'var(--text-muted)', marginTop: 4 }}>
                    {new Date(n.created_at).toLocaleString()}
                  </div>
                </div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                  {n.related_scan_id && (
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={async () => {
                        await handleMarkRead(n);
                        if (onOpenScan) onOpenScan(n.related_scan_id);
                      }}
                    >
                      {t('notifications.openScan')}
                    </button>
                  )}
                  {!n.related_scan_id && n.related_patient_id && user?.role === 'doctor' && (
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={async () => {
                        await handleMarkRead(n);
                        if (onOpenPatient) onOpenPatient(n.related_patient_id);
                      }}
                    >
                      {t('notifications.viewPatient')}
                    </button>
                  )}
                  {!n.is_read && (
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => handleMarkRead(n)}
                      title={t('notifications.markRead')}
                    >
                      <Check size={14} /> {t('notifications.read')}
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn btn-danger-ghost btn-sm"
                    onClick={() => handleDelete(n)}
                    aria-label={t('notifications.delete')}
                    title={t('notifications.delete')}
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}
