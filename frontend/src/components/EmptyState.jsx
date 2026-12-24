import React from 'react';

export function EmptyState({ icon: Icon, title, description, action }) {
  return (
    <div className="empty-state">
      {Icon && <Icon size={34} strokeWidth={1.6} color="#94a3b8" />}
      <h3>{title}</h3>
      <p>{description}</p>
      {action}
    </div>
  );
}
