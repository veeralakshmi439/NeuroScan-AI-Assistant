const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/$/, '');
const TOKEN_KEY = 'mri_auth_token';

export function getStoredToken() {
  try {
    return localStorage.getItem(TOKEN_KEY) || '';
  } catch {
    return '';
  }
}

export function setStoredToken(token) {
  try {
    if (token) localStorage.setItem(TOKEN_KEY, token);
    else localStorage.removeItem(TOKEN_KEY);
  } catch {
    // ignore storage errors
  }
}

function authHeaders(extra = {}) {
  const token = getStoredToken();
  return token ? { Authorization: `Bearer ${token}`, ...extra } : { ...extra };
}

function parseErrorPayload(payload, status) {
  if (!payload) return `Request failed with status ${status}.`;
  if (typeof payload.detail === 'string') return payload.detail;
  if (payload.detail && typeof payload.detail === 'object') {
    return payload.detail.message || payload.detail.code || `Request failed (${status}).`;
  }
  return `Request failed with status ${status}.`;
}

async function request(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: authHeaders(options.headers || {}),
  });
  const contentType = res.headers.get('content-type') || '';
  const data = contentType.includes('application/json') ? await res.json() : null;
  if (!res.ok) {
    const err = new Error(parseErrorPayload(data, res.status));
    err.status = res.status;
    err.code = data?.detail?.code || null;
    throw err;
  }
  return data;
}

export const api = {
  getHealth: () => request('/api/health'),
  getModelInfo: () => request('/api/model-info'),
  getHistory: () => request('/api/history'),
  getResult: (id) => request(`/api/results/${encodeURIComponent(id)}`),
  getScanResults: (scanId) => request(`/api/scans/${encodeURIComponent(scanId)}/results`),
  getScanReport: (scanId) => request(`/api/scans/${encodeURIComponent(scanId)}/report`),
  submitClinicalReview: (scanId, payload) =>
    request(`/api/scans/${encodeURIComponent(scanId)}/review`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  downloadScanReportPdf: async (scanId, fallbackFilename, role = null, lang = null) => {
    const activeLang =
      lang ||
      (() => {
        try {
          return localStorage.getItem('neuro_scan_lang_active') || 'en';
        } catch {
          return 'en';
        }
      })();
    const base =
      role === 'doctor'
        ? `/api/doctor/scans/${encodeURIComponent(scanId)}/report/pdf`
        : role === 'patient'
          ? `/api/patient/scans/${encodeURIComponent(scanId)}/report/pdf`
          : `/api/scans/${encodeURIComponent(scanId)}/report/pdf`;
    const endpoint = `${base}?lang=${encodeURIComponent(activeLang)}`;
    const res = await fetch(`${API_BASE}${endpoint}`, {
      headers: authHeaders(),
    });
    if (!res.ok) {
      let message = `Failed to download PDF (${res.status}).`;
      try {
        const err = await res.json();
        message = err?.detail || message;
      } catch {
        // ignore JSON parse errors
      }
      throw new Error(message);
    }
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    const disp = res.headers.get('content-disposition') || '';
    const match = disp.match(/filename="?([^"]+)"?/i);
    link.download = match?.[1] || fallbackFilename || `mri_report_${scanId}.pdf`;
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  },
  downloadDoctorReportPdf: (scanId, fallbackFilename) =>
    api.downloadScanReportPdf(scanId, fallbackFilename || `professional_mri_report_${scanId}.pdf`, 'doctor'),
  downloadPatientReportPdf: (scanId, fallbackFilename) =>
    api.downloadScanReportPdf(scanId, fallbackFilename || `patient_mri_summary_${scanId}.pdf`, 'patient'),
  deleteResult: (id) => request(`/api/history/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  // Notifications
  getNotifications: (limit = 50) => request(`/api/notifications?limit=${encodeURIComponent(limit)}`),
  getUnreadNotificationCount: () => request('/api/notifications/unread-count'),
  markNotificationRead: (id) =>
    request(`/api/notifications/${encodeURIComponent(id)}/read`, { method: 'PATCH' }),
  markAllNotificationsRead: () =>
    request('/api/notifications/read-all', { method: 'PATCH' }),
  deleteNotification: (id) =>
    request(`/api/notifications/${encodeURIComponent(id)}`, { method: 'DELETE' }),

  // Help & Support
  getSupportRequests: () => request('/api/support'),
  submitSupportRequest: (formData) =>
    request('/api/support', { method: 'POST', body: formData }),
  downloadSupportAttachment: async (id, fallback) => {
    const res = await fetch(`${API_BASE}/api/support/${encodeURIComponent(id)}/attachment`, {
      headers: authHeaders(),
    });
    if (!res.ok) throw new Error(`Failed to download attachment (${res.status}).`);
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = fallback || `support_attachment_${id}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  },

  // Historical / Previous Hospital MRI Scans
  getHistoricalScans: (patientId = '') => {
    const qs = patientId ? `?patient_id=${encodeURIComponent(patientId)}` : '';
    return request(`/api/historical-scans${qs}`);
  },
  uploadHistoricalScan: (formData) =>
    request('/api/historical-scans', { method: 'POST', body: formData }),
  fetchHistoricalImageObjectUrl: async (historicalId) => {
    const res = await fetch(`${API_BASE}/api/historical-scans/${encodeURIComponent(historicalId)}/image`, {
      headers: authHeaders(),
    });
    if (!res.ok) throw new Error(`Failed to load image (${res.status}).`);
    const blob = await res.blob();
    return URL.createObjectURL(blob);
  },
  downloadHistoricalReport: async (historicalId, fallback) => {
    const res = await fetch(`${API_BASE}/api/historical-scans/${encodeURIComponent(historicalId)}/report`, {
      headers: authHeaders(),
    });
    if (!res.ok) throw new Error(`Failed to download report (${res.status}).`);
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = fallback || `previous_report_${historicalId}`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  },
  deleteHistoricalScan: (historicalId) =>
    request(`/api/historical-scans/${encodeURIComponent(historicalId)}`, { method: 'DELETE' }),
  analyzeHistoricalScan: (historicalId) =>
    request(`/api/historical-scans/${encodeURIComponent(historicalId)}/analyze`, { method: 'POST' }),

  // Multilingual Mini AI Support Assistant
  sendAssistantMessage: (payload) =>
    request('/api/support/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getAssistantHistory: () => request('/api/support/chat/history'),
  clearAssistantHistory: () =>
    request('/api/support/chat/history', { method: 'DELETE' }),

  // Doctor & Patient Management
  getDoctorDashboard: () => request('/api/doctor/dashboard'),
  getPatients: (q = '', status = '') => {
    const params = new URLSearchParams();
    if (q) params.set('q', q);
    if (status) params.set('status', status);
    const qs = params.toString();
    return request(`/api/patients${qs ? `?${qs}` : ''}`);
  },
  registerPatient: (payload) =>
    request('/api/patients', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getPatientProfile: (patientId) => request(`/api/patients/${encodeURIComponent(patientId)}`),
  updatePatient: (patientId, payload) =>
    request(`/api/patients/${encodeURIComponent(patientId)}`, {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  createPatientInvite: (patientId) =>
    request(`/api/patients/${encodeURIComponent(patientId)}/invite`, { method: 'POST' }),
  getMyPatientProfile: () => request('/api/patient/me'),
  linkPatientAccount: (linkCode) =>
    request('/api/patients/link-account', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ link_code: linkCode }),
    }),

  register: (payload) =>
    request('/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  login: (payload) =>
    request('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),
  getMe: () => request('/api/auth/me'),
  logout: () => request('/api/auth/logout', { method: 'POST' }),

  uploadScan: (file, onProgress) =>
    new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', `${API_BASE}/api/upload`);
      const token = getStoredToken();
      if (token) xhr.setRequestHeader('Authorization', `Bearer ${token}`);
      xhr.upload.onprogress = (e) => {
        if (e.lengthComputable && typeof onProgress === 'function') {
          onProgress(Math.round((e.loaded / e.total) * 100));
        }
      };
      xhr.onload = () => {
        let payload = null;
        try {
          payload = JSON.parse(xhr.responseText);
        } catch {
          payload = null;
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(payload);
        } else {
          const err = new Error(payload?.validation?.message || payload?.message || parseErrorPayload(payload, xhr.status));
          err.status = xhr.status;
          err.payload = payload;
          err.reasonCode = payload?.validation?.reason_code || null;
          reject(err);
        }
      };
      xhr.onerror = () => reject(new Error('Network error while uploading scan. Check that the backend server is running.'));
      const form = new FormData();
      form.append('file', file);
      xhr.send(form);
    }),

  analyzeScan: (uploadId, abnormalThreshold = 0.5, meta = {}) =>
    request('/api/analyze', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        upload_id: uploadId,
        abnormal_threshold: abnormalThreshold,
        ...meta,
      }),
    }),
};
