import React from 'react';
import { useTranslation } from 'react-i18next';
import { AlertCircle, CheckCircle2, Clock } from 'lucide-react';

export function ModelStatusBadge({ health, error }) {
  const { t } = useTranslation();
  if (error) {
    return (
      <span className="badge badge-danger">
        <AlertCircle size={13} />
        {t('status.backendOffline')}
      </span>
    );
  }
  if (!health) {
    return (
      <span className="badge badge-neutral">
        <Clock size={13} />
        {t('status.checkingApi')}
      </span>
    );
  }
  if (health.model_ready) {
    return (
      <span className="badge badge-success">
        <CheckCircle2 size={13} />
        {t('status.modelReady')} ({health.architecture})
      </span>
    );
  }
  return (
    <span className="badge badge-warning">
      <AlertCircle size={13} />
      {t('status.modelNotLoaded')}
    </span>
  );
}

export function ReviewStatusBadge({ status }) {
  const { t } = useTranslation();
  if (status === 'flagged_for_review') {
    return <span className="badge badge-danger">{t('status.flaggedForReview')}</span>;
  }
  return <span className="badge badge-success">{t('status.noFlagDetected')}</span>;
}
