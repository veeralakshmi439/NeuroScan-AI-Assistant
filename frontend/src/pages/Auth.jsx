import React, { useState } from 'react';
import { useTranslation } from 'react-i18next';
import {
  AlertCircle,
  Brain,
  CheckCircle2,
  Moon,
  Stethoscope,
  Sun,
  UserRound,
} from 'lucide-react';
import { useTheme } from '../context/ThemeContext';
import { SUPPORTED_LANGUAGES, setAppLanguage } from '../i18n';
import { api } from '../services/api';

export function AuthPage({ onAuthenticated }) {
  const { t, i18n } = useTranslation();
  const { isDark, toggleTheme } = useTheme();
  const [mode, setMode] = useState('login'); // 'login' | 'register'
  const [role, setRole] = useState('doctor'); // 'doctor' | 'patient'

  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [specialty, setSpecialty] = useState('');
  const [licenseId, setLicenseId] = useState('');
  const [phone, setPhone] = useState('');

  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState(null);

  const switchMode = (nextMode) => {
    setMode(nextMode);
    setError(null);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError(null);

    if (!email.trim() || !password) {
      setError('Please enter your email and password.');
      return;
    }

    if (mode === 'register') {
      if (name.trim().length < 2) {
        setError('Please enter your full name.');
        return;
      }
      if (password.length < 6) {
        setError('Password must be at least 6 characters long.');
        return;
      }
      if (password !== confirmPassword) {
        setError('Passwords do not match.');
        return;
      }
    }

    setSubmitting(true);
    try {
      const payload =
        mode === 'login'
          ? await api.login({ email: email.trim(), password, role })
          : await api.register({
              name: name.trim(),
              email: email.trim(),
              password,
              role,
              specialty: role === 'doctor' ? specialty.trim() || undefined : undefined,
              license_id: role === 'doctor' ? licenseId.trim() || undefined : undefined,
              phone: role === 'patient' ? phone.trim() || undefined : undefined,
            });
      onAuthenticated(payload);
    } catch (err) {
      setError(err.message || 'Authentication failed. Please try again.');
    } finally {
      setSubmitting(false);
    }
  };

  const isDoctor = role === 'doctor';

  return (
    <div className="auth-shell">
      <div style={{ position: 'fixed', top: 16, right: 20, display: 'flex', gap: 8, zIndex: 20 }}>
        <label className="lang-select-wrap" title={t('header.language')}>
          <select
            className="lang-select"
            value={i18n.language?.slice(0, 2) || 'en'}
            onChange={(e) => setAppLanguage(e.target.value)}
            aria-label={t('header.language')}
          >
            {SUPPORTED_LANGUAGES.map((lang) => (
              <option key={lang.code} value={lang.code}>
                {lang.label}
              </option>
            ))}
          </select>
        </label>
        <button
          type="button"
          className="icon-btn"
          onClick={toggleTheme}
          aria-label={isDark ? t('header.switchToLight') : t('header.switchToDark')}
          title={isDark ? t('header.lightMode') : t('header.darkMode')}
        >
          {isDark ? <Sun size={17} /> : <Moon size={17} />}
        </button>
      </div>
      <div className="auth-card">
        {/* Left brand panel */}
        <div className="auth-aside">
          <div className="auth-brand">
            <div className="brand-mark auth-brand-mark">
              <Brain size={24} />
            </div>
            <div>
              <div className="brand-title auth-brand-title">{t('appName')}</div>
              <div className="brand-subtitle auth-brand-subtitle">{t('authSubtitle')}</div>
            </div>
          </div>

          <h1 className="auth-aside-title">
            {isDoctor ? t('auth.doctorReviewPortal') : t('auth.patientScanPortal')}
          </h1>
          <p className="auth-aside-text">
            {isDoctor ? t('auth.doctorDesc') : t('auth.patientDesc')}
          </p>

          <ul className="auth-features">
            {isDoctor ? (
              <>
                <li><CheckCircle2 size={16} />{t('auth.docFeat1')}</li>
                <li><CheckCircle2 size={16} />{t('auth.docFeat2')}</li>
                <li><CheckCircle2 size={16} />{t('auth.docFeat3')}</li>
              </>
            ) : (
              <>
                <li><CheckCircle2 size={16} />{t('auth.patFeat1')}</li>
                <li><CheckCircle2 size={16} />{t('auth.patFeat2')}</li>
                <li><CheckCircle2 size={16} />{t('auth.patFeat3')}</li>
              </>
            )}
          </ul>
        </div>

        {/* Right form panel */}
        <div className="auth-form-pane">
          <div className="auth-mode-tabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'login'}
              className={`auth-mode-tab ${mode === 'login' ? 'active' : ''}`}
              onClick={() => switchMode('login')}
            >
              {t('auth.signIn')}
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === 'register'}
              className={`auth-mode-tab ${mode === 'register' ? 'active' : ''}`}
              onClick={() => switchMode('register')}
            >
              {t('auth.createAccount')}
            </button>
          </div>

          <div className="role-toggle" role="group" aria-label="Account role">
            <button
              type="button"
              className={`role-option ${isDoctor ? 'active' : ''}`}
              onClick={() => {
                setRole('doctor');
                setError(null);
              }}
            >
              <Stethoscope size={17} />
              <span>{t('header.doctor')}</span>
            </button>
            <button
              type="button"
              className={`role-option ${!isDoctor ? 'active' : ''}`}
              onClick={() => {
                setRole('patient');
                setError(null);
              }}
            >
              <UserRound size={17} />
              <span>{t('header.patient')}</span>
            </button>
          </div>

          <form onSubmit={handleSubmit} className="auth-form" noValidate>
            {mode === 'register' && (
              <div className="field">
                <label htmlFor="auth-name">{t('auth.fullName')}</label>
                <input
                  id="auth-name"
                  type="text"
                  placeholder={isDoctor ? 'Dr. Jane Smith' : 'John Doe'}
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  required
                />
              </div>
            )}

            <div className="field">
              <label htmlFor="auth-email">{t('auth.email')}</label>
              <input
                id="auth-email"
                type="email"
                placeholder={isDoctor ? 'doctor@hospital.org' : 'you@example.com'}
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                autoComplete="email"
                required
              />
            </div>

            {mode === 'register' && isDoctor && (
              <div className="auth-row-2">
                <div className="field">
                  <label htmlFor="auth-specialty">{t('auth.specialty')}</label>
                  <input
                    id="auth-specialty"
                    type="text"
                    placeholder="e.g. Neuroradiology"
                    value={specialty}
                    onChange={(e) => setSpecialty(e.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="auth-license">{t('auth.licenseId')}</label>
                  <input
                    id="auth-license"
                    type="text"
                    placeholder="e.g. MED-12345"
                    value={licenseId}
                    onChange={(e) => setLicenseId(e.target.value)}
                  />
                </div>
              </div>
            )}

            {mode === 'register' && !isDoctor && (
              <div className="field">
                <label htmlFor="auth-phone">{t('auth.phone')}</label>
                <input
                  id="auth-phone"
                  type="tel"
                  placeholder="+1 555 0100"
                  value={phone}
                  onChange={(e) => setPhone(e.target.value)}
                />
              </div>
            )}

            <div className={mode === 'register' ? 'auth-row-2' : ''}>
              <div className="field">
                <label htmlFor="auth-password">{t('auth.password')}</label>
                <input
                  id="auth-password"
                  type="password"
                  placeholder={mode === 'register' ? 'Min. 6 characters' : 'Enter password'}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
                  required
                />
              </div>

              {mode === 'register' && (
                <div className="field">
                  <label htmlFor="auth-confirm">{t('auth.confirmPassword')}</label>
                  <input
                    id="auth-confirm"
                    type="password"
                    placeholder="Re-enter password"
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    autoComplete="new-password"
                    required
                  />
                </div>
              )}
            </div>

            {error && (
              <div className="banner banner-danger">
                <AlertCircle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                <div>{error}</div>
              </div>
            )}

            <button
              type="submit"
              className="btn btn-primary"
              style={{ width: '100%', padding: '10px 16px', marginTop: 4 }}
              disabled={submitting}
            >
              {submitting ? (
                <>
                  <span className="spinner" style={{ width: 15, height: 15, borderTopColor: '#fff' }} />
                  {mode === 'login' ? t('auth.signingIn') : t('auth.creatingAccount')}
                </>
              ) : mode === 'login' ? (
                t('auth.signInAs', { role: isDoctor ? t('header.doctor') : t('header.patient') })
              ) : (
                t('auth.registerAs', { role: isDoctor ? t('header.doctor') : t('header.patient') })
              )}
            </button>

            <p className="auth-switch-hint">
              {mode === 'login' ? (
                <>
                  {t('auth.newHere')}{' '}
                  <button type="button" className="link-btn" onClick={() => switchMode('register')}>
                    {t('auth.createRoleAccount', { role: isDoctor ? t('header.doctor') : t('header.patient') })}
                  </button>
                </>
              ) : (
                <>
                  {t('auth.alreadyHaveAccount')}{' '}
                  <button type="button" className="link-btn" onClick={() => switchMode('login')}>
                    {t('auth.signIn')}
                  </button>
                </>
              )}
            </p>
          </form>
        </div>
      </div>
    </div>
  );
}
