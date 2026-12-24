import i18n from 'i18next';
import { initReactI18next } from 'react-i18next';

import enCommon from './locales/en/common.json';
import enDashboard from './locales/en/dashboard.json';
import enDoctor from './locales/en/doctor.json';
import enPatient from './locales/en/patient.json';
import enReports from './locales/en/reports.json';
import enSupport from './locales/en/support.json';

import teCommon from './locales/te/common.json';
import teDashboard from './locales/te/dashboard.json';
import teDoctor from './locales/te/doctor.json';
import tePatient from './locales/te/patient.json';
import teReports from './locales/te/reports.json';
import teSupport from './locales/te/support.json';

import hiCommon from './locales/hi/common.json';
import hiDashboard from './locales/hi/dashboard.json';
import hiDoctor from './locales/hi/doctor.json';
import hiPatient from './locales/hi/patient.json';
import hiReports from './locales/hi/reports.json';
import hiSupport from './locales/hi/support.json';

export const SUPPORTED_LANGUAGES = [
  { code: 'en', label: 'English' },
  { code: 'te', label: 'తెలుగు' },
  { code: 'hi', label: 'हिन्दी' },
];

const ACTIVE_LANG_KEY = 'neuro_scan_lang_active';
const userLangKey = (userId) => `neuro_scan_lang_user_${userId}`;

export function normalizeLang(code) {
  return code === 'te' || code === 'hi' ? code : 'en';
}

export function getSavedLanguage(userId = null) {
  try {
    if (userId) {
      const perUser = localStorage.getItem(userLangKey(userId));
      if (perUser === 'en' || perUser === 'te' || perUser === 'hi') return perUser;
    }
    const active = localStorage.getItem(ACTIVE_LANG_KEY);
    if (active === 'en' || active === 'te' || active === 'hi') return active;
  } catch {
    // ignore storage errors
  }
  return 'en';
}

export function setAppLanguage(code, userId = null) {
  const next = normalizeLang(code);
  try {
    localStorage.setItem(ACTIVE_LANG_KEY, next);
    if (userId) {
      localStorage.setItem(userLangKey(userId), next);
    }
  } catch {
    // ignore storage errors
  }
  document.documentElement.setAttribute('lang', next);
  i18n.changeLanguage(next);
  return next;
}

export function syncUserLanguage(userId) {
  if (!userId) return;
  const target = getSavedLanguage(userId);
  try {
    localStorage.setItem(ACTIVE_LANG_KEY, target);
    localStorage.setItem(userLangKey(userId), target);
  } catch {
    // ignore storage errors
  }
  document.documentElement.setAttribute('lang', target);
  if (i18n.language !== target) {
    i18n.changeLanguage(target);
  }
}

const initialLng = getSavedLanguage();
document.documentElement.setAttribute('lang', initialLng);

i18n.use(initReactI18next).init({
  resources: {
    en: {
      common: enCommon,
      dashboard: enDashboard,
      doctor: enDoctor,
      patient: enPatient,
      reports: enReports,
      support: enSupport,
    },
    te: {
      common: teCommon,
      dashboard: teDashboard,
      doctor: teDoctor,
      patient: tePatient,
      reports: teReports,
      support: teSupport,
    },
    hi: {
      common: hiCommon,
      dashboard: hiDashboard,
      doctor: hiDoctor,
      patient: hiPatient,
      reports: hiReports,
      support: hiSupport,
    },
  },
  lng: initialLng,
  fallbackLng: 'en',
  ns: ['common', 'dashboard', 'doctor', 'patient', 'reports', 'support'],
  defaultNS: 'common',
  interpolation: { escapeValue: false },
});

export default i18n;
