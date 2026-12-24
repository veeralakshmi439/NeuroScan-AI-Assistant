import React, { useCallback, useEffect, useState } from 'react';
import { Layout } from './components/Layout';
import { SupportAssistant } from './components/SupportAssistant';
import { useTheme } from './context/ThemeContext';
import { useHealth } from './hooks/useHealth';
import { syncUserLanguage } from './i18n';
import { AnalysisPage } from './pages/Analysis';
import { AuthPage } from './pages/Auth';
import { DoctorDashboardPage } from './pages/DoctorDashboard';
import { CompareScansPage } from './pages/CompareScans';
import { HelpSupportPage } from './pages/HelpSupport';
import { HistoryPage } from './pages/History';
import { NotificationsPage } from './pages/Notifications';
import { PreviousScansPage } from './pages/PreviousScans';
import { PatientDashboardPage } from './pages/PatientDashboard';
import { PatientProfilePage } from './pages/PatientProfile';
import { PatientRecordsPage } from './pages/PatientRecords';
import { RegisterPatientPage } from './pages/RegisterPatient';
import { SummaryPage } from './pages/Summary';
import { UploadPage } from './pages/Upload';
import { api, getStoredToken, setStoredToken } from './services/api';

export default function App() {
  const { health } = useHealth();
  const { syncUserTheme } = useTheme();
  const [user, setUser] = useState(null);
  const [authChecking, setAuthChecking] = useState(true);

  const [activePage, setActivePage] = useState('dashboard');
  const [mobileOpen, setMobileOpen] = useState(false);

  const [history, setHistory] = useState([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState(null);

  const [currentResult, setCurrentResult] = useState(null);
  const [activePatientId, setActivePatientId] = useState(null);
  const [editingPatient, setEditingPatient] = useState(null);
  const [uploadPatient, setUploadPatient] = useState(null);
  const [profileFlash, setProfileFlash] = useState(null);
  const [compareHistId, setCompareHistId] = useState('');

  useEffect(() => {
    const token = getStoredToken();
    if (!token) {
      setAuthChecking(false);
      return;
    }
    api
      .getMe()
      .then((me) => setUser(me))
      .catch(() => {
        setStoredToken('');
        setUser(null);
      })
      .finally(() => setAuthChecking(false));
  }, []);

  const loadHistory = useCallback(async () => {
    if (!user) return;
    setHistoryLoading(true);
    setHistoryError(null);
    try {
      const items = await api.getHistory();
      setHistory(items);
    } catch (err) {
      setHistoryError(err.message || 'Could not load analysis history.');
    } finally {
      setHistoryLoading(false);
    }
  }, [user]);

  useEffect(() => {
    if (user) {
      syncUserTheme(user.id);
      syncUserLanguage(user.id);
      loadHistory();
    }
  }, [user, loadHistory, syncUserTheme]);

  const handleAuthenticated = ({ token, user: nextUser }) => {
    setStoredToken(token);
    syncUserTheme(nextUser?.id);
    syncUserLanguage(nextUser?.id);
    setUser(nextUser);
    setCurrentResult(null);
    setActivePatientId(null);
    setEditingPatient(null);
    setUploadPatient(null);
    setActivePage('dashboard');
  };

  const handleLogout = async () => {
    try {
      await api.logout();
    } catch {
      // clear local session regardless
    }
    setStoredToken('');
    setUser(null);
    setHistory([]);
    setCurrentResult(null);
    setActivePatientId(null);
    setEditingPatient(null);
    setUploadPatient(null);
    setActivePage('dashboard');
  };

  const handleNavigate = (page) => {
    if (page === 'register-patient') setEditingPatient(null);
    if (page !== 'patient-profile') setProfileFlash(null);
    setActivePage(page);
  };

  const handlePatientSaved = (patient) => {
    setEditingPatient(null);
    setActivePatientId(patient.patient_id);
    setProfileFlash(`Patient record ${patient.patient_id} saved successfully.`);
    setActivePage('patient-profile');
  };

  const handleOpenPatient = (patientId) => {
    setProfileFlash(null);
    setActivePatientId(patientId);
    setActivePage('patient-profile');
  };

  const handleEditPatient = (patient) => {
    setEditingPatient(patient);
    setActivePage('edit-patient');
  };

  const handleUploadForPatient = (patient) => {
    setUploadPatient(patient);
    setActivePage('upload');
  };

  const handleAnalysisComplete = (result) => {
    setCurrentResult(result);
    loadHistory();
    setActivePage('analysis');
  };

  const handleOpenResult = async (id) => {
    try {
      const result = await api.getScanResults(id);
      setCurrentResult(result);
      setActivePage('analysis');
    } catch (err) {
      setHistoryError(err.message || 'Failed to retrieve analysis report.');
    }
  };

  const handleDeleteResult = async (id) => {
    try {
      await api.deleteResult(id);
      if (currentResult?.id === id) setCurrentResult(null);
      loadHistory();
    } catch (err) {
      setHistoryError(err.message || 'Failed to delete analysis record.');
    }
  };

  if (authChecking) {
    return (
      <div className="auth-shell">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, color: 'var(--text-secondary)' }}>
          <span className="spinner" /> Loading portal...
        </div>
      </div>
    );
  }

  if (!user) {
    return <AuthPage onAuthenticated={handleAuthenticated} />;
  }

  const isDoctor = user.role === 'doctor';

  return (
    <Layout
      user={user}
      onLogout={handleLogout}
      activePage={activePage}
      onNavigate={handleNavigate}
      onOpenResult={handleOpenResult}
      onOpenPatient={handleOpenPatient}
      mobileOpen={mobileOpen}
      setMobileOpen={setMobileOpen}
    >
      {activePage === 'dashboard' && isDoctor && (
        <DoctorDashboardPage
          onNavigate={handleNavigate}
          onOpenPatient={handleOpenPatient}
          onOpenResult={handleOpenResult}
        />
      )}
      {activePage === 'dashboard' && !isDoctor && (
        <PatientDashboardPage
          user={user}
          history={history}
          onOpenResult={handleOpenResult}
          onNavigate={handleNavigate}
        />
      )}
      {activePage === 'register-patient' && isDoctor && (
        <RegisterPatientPage
          editingPatient={null}
          onSaved={handlePatientSaved}
          onCancel={() => handleNavigate('dashboard')}
        />
      )}
      {activePage === 'edit-patient' && isDoctor && (
        <RegisterPatientPage
          editingPatient={editingPatient}
          onSaved={handlePatientSaved}
          onCancel={() =>
            editingPatient
              ? handleOpenPatient(editingPatient.patient_id)
              : handleNavigate('patients')
          }
        />
      )}
      {activePage === 'patients' && isDoctor && (
        <PatientRecordsPage
          onOpenPatient={handleOpenPatient}
          onEditPatient={handleEditPatient}
          onUploadForPatient={handleUploadForPatient}
          onNavigate={handleNavigate}
        />
      )}
      {activePage === 'patient-profile' && isDoctor && (
        <PatientProfilePage
          patientId={activePatientId}
          flashMessage={profileFlash}
          onClearFlash={() => setProfileFlash(null)}
          onBack={() => handleNavigate('patients')}
          onEditPatient={handleEditPatient}
          onUploadForPatient={handleUploadForPatient}
          onOpenResult={handleOpenResult}
        />
      )}
      {activePage === 'upload' && (
        <UploadPage
          user={user}
          health={health}
          preselectedPatient={uploadPatient}
          onNavigate={handleNavigate}
          onClearResult={() => setCurrentResult(null)}
          onAnalysisComplete={handleAnalysisComplete}
        />
      )}
      {activePage === 'analysis' && (
        <AnalysisPage result={currentResult} user={user} onNavigate={handleNavigate} />
      )}
      {activePage === 'summary' && (
        <SummaryPage result={currentResult} user={user} onNavigate={handleNavigate} />
      )}
      {activePage === 'history' && (
        <HistoryPage
          history={history}
          loading={historyLoading}
          error={historyError}
          onRefresh={loadHistory}
          onOpenResult={handleOpenResult}
          onDeleteResult={handleDeleteResult}
          onNavigate={handleNavigate}
        />
      )}
      {activePage === 'notifications' && (
        <NotificationsPage
          user={user}
          onOpenScan={handleOpenResult}
          onOpenPatient={handleOpenPatient}
        />
      )}
      {activePage === 'help-support' && <HelpSupportPage user={user} />}
      {activePage === 'previous-scans' && !isDoctor && (
        <PreviousScansPage
          onOpenResult={handleOpenResult}
          onCompareWith={(hid) => {
            setCompareHistId(hid);
            setActivePage('compare');
          }}
        />
      )}
      {activePage === 'compare' && (
        <CompareScansPage history={history} initialHistoricalId={compareHistId} />
      )}
      <SupportAssistant
        user={user}
        activePage={activePage}
        onOpenScan={handleOpenResult}
        onOpenPatient={handleOpenPatient}
        onNavigate={handleNavigate}
      />
    </Layout>
  );
}
