import React from 'react';
import { useTranslation } from 'react-i18next';
import {
  Activity,
  Brain,
  ClipboardList,
  Columns2,
  FolderClock,
  HelpCircle,
  History,
  LayoutDashboard,
  LogOut,
  Menu,
  Moon,
  Stethoscope,
  Sun,
  Upload,
  UserPlus,
  UserRound,
  Users,
  X,
} from 'lucide-react';
import { useTheme } from '../context/ThemeContext';
import { SUPPORTED_LANGUAGES, setAppLanguage } from '../i18n';
import { NotificationBell } from './NotificationBell';

export function getNavItems(role, t) {
  if (role === 'doctor') {
    return [
      { id: 'dashboard', label: t('sidebar.dashboard'), icon: LayoutDashboard },
      { id: 'register-patient', label: t('sidebar.registerPatient'), icon: UserPlus },
      { id: 'patients', label: t('sidebar.patientRecords'), icon: Users },
      { id: 'upload', label: t('sidebar.uploadMri'), icon: Upload },
      { id: 'analysis', label: t('sidebar.mriAnalysis'), icon: Activity },
      { id: 'summary', label: t('sidebar.aiReviewSummary'), icon: ClipboardList },
      { id: 'compare', label: t('support:compare.navLabel'), icon: Columns2 },
      { id: 'history', label: t('sidebar.analysisHistory'), icon: History },
    ];
  }
  return [
    { id: 'dashboard', label: t('sidebar.myDashboard'), icon: LayoutDashboard },
    { id: 'upload', label: t('sidebar.uploadMri'), icon: Upload },
    { id: 'previous-scans', label: t('support:previous.navLabel'), icon: FolderClock },
    { id: 'analysis', label: t('sidebar.mriAnalysis'), icon: Activity },
    { id: 'summary', label: t('sidebar.aiReviewSummary'), icon: ClipboardList },
    { id: 'compare', label: t('support:compare.navLabel'), icon: Columns2 },
    { id: 'history', label: t('sidebar.myScans'), icon: History },
  ];
}

export function Layout({
  user,
  onLogout,
  activePage,
  onNavigate,
  onOpenResult,
  onOpenPatient,
  mobileOpen,
  setMobileOpen,
  children,
}) {
  const { t, i18n } = useTranslation();
  const { isDark, toggleTheme } = useTheme();
  const navItems = getNavItems(user?.role, t);
  const pageTitles = {
    'patient-profile': t('doctor:patientDetails'),
    'edit-patient': t('doctor:editPatientDetails'),
    analysis: t('sidebar.mriAnalysis'),
    summary: t('sidebar.aiReviewSummary'),
    notifications: t('sidebar.notifications'),
    'help-support': t('support:navLabel'),
    'previous-scans': t('support:previous.navLabel'),
    compare: t('support:compare.navLabel'),
  };
  const currentTitle =
    navItems.find((n) => n.id === activePage)?.label || pageTitles[activePage] || t('sidebar.dashboard');
  const isDoctor = user?.role === 'doctor';

  const handleNav = (id) => {
    onNavigate(id);
    setMobileOpen(false);
  };

  const handleLanguageChange = (e) => {
    setAppLanguage(e.target.value, user?.id);
  };

  return (
    <div className="app-shell">
      <div
        className={`sidebar-backdrop ${mobileOpen ? 'open' : ''}`}
        onClick={() => setMobileOpen(false)}
      />
      <aside className={`sidebar ${mobileOpen ? 'open' : ''}`}>
        <div className="sidebar-brand">
          <div className="brand-mark">
            <Brain size={19} />
          </div>
          <div>
            <div className="brand-title">{t('appName')}</div>
            <div className="brand-subtitle">{isDoctor ? t('doctorPortal') : t('patientPortal')}</div>
          </div>
        </div>

        <nav className="sidebar-nav" aria-label="Main navigation">
          {navItems.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              className={`nav-item ${
                activePage === id ||
                (id === 'patients' && (activePage === 'patient-profile' || activePage === 'edit-patient'))
                  ? 'active'
                  : ''
              }`}
              onClick={() => handleNav(id)}
            >
              <Icon size={17} />
              <span>{label}</span>
            </button>
          ))}
        </nav>

        <div className="sidebar-footer">
          <button
            type="button"
            className={`nav-item ${activePage === 'help-support' ? 'active' : ''}`}
            style={{ width: '100%', padding: '9px 12px', marginBottom: 4 }}
            onClick={() => handleNav('help-support')}
          >
            <HelpCircle size={17} />
            <span>{t('support:navLabel')}</span>
          </button>
          <div className="sidebar-divider" aria-hidden="true" />
          <button
            type="button"
            className="nav-item"
            style={{ width: '100%', padding: '8px 12px' }}
            onClick={onLogout}
          >
            <LogOut size={16} />
            <span>{t('sidebar.logout')}</span>
          </button>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button
              type="button"
              className="mobile-menu-btn"
              onClick={() => setMobileOpen(!mobileOpen)}
              aria-label={t('header.toggleMenu')}
            >
              {mobileOpen ? <X size={18} /> : <Menu size={18} />}
            </button>
            <div className="topbar-brand-inline">
              <div className="brand-mark topbar-logo-mark" aria-hidden="true">
                <Brain size={15} />
              </div>
              <span className="topbar-appname">{t('appName')}</span>
              <span className="topbar-divider" aria-hidden="true">/</span>
              <h1 className="topbar-title">{currentTitle}</h1>
            </div>
          </div>

          {user && (
            <div className="topbar-user">
              <label className="lang-select-wrap" title={t('header.language')}>
                <select
                  className="lang-select"
                  value={i18n.language?.slice(0, 2) || 'en'}
                  onChange={handleLanguageChange}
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
                className="icon-btn theme-toggle-btn"
                onClick={toggleTheme}
                aria-label={isDark ? t('header.switchToLight') : t('header.switchToDark')}
                title={isDark ? t('header.lightMode') : t('header.darkMode')}
              >
                {isDark ? <Sun size={17} /> : <Moon size={17} />}
              </button>

              <div className="topbar-identity">
                <span className={`badge ${isDoctor ? 'badge-primary' : 'badge-success'} topbar-role-badge`}>
                  {isDoctor ? <Stethoscope size={12} /> : <UserRound size={12} />}
                  {isDoctor ? t('header.doctor') : t('header.patient')}
                </span>
                <span className="topbar-username" title={user.name}>{user.name}</span>
                <NotificationBell
                  user={user}
                  onOpenScan={onOpenResult}
                  onOpenPatient={onOpenPatient}
                  onViewAll={() => handleNav('notifications')}
                />
              </div>

              <button
                type="button"
                className="btn btn-secondary btn-sm topbar-logout-btn"
                onClick={onLogout}
              >
                <LogOut size={14} />
                <span className="topbar-logout-text">{t('header.logout')}</span>
              </button>
            </div>
          )}
        </header>

        <main className="content">{children}</main>
      </div>
    </div>
  );
}
