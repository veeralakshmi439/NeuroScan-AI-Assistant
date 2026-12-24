import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';

const ACTIVE_KEY = 'neuro_scan_theme_active';
const userKey = (userId) => `neuro_scan_theme_user_${userId}`;

function readInitialTheme() {
  try {
    const saved = localStorage.getItem(ACTIVE_KEY);
    if (saved === 'dark' || saved === 'light') return saved;
  } catch {
    // ignore storage errors
  }
  return 'light';
}

const ThemeContext = createContext({
  theme: 'light',
  isDark: false,
  toggleTheme: () => {},
  setTheme: () => {},
  syncUserTheme: () => {},
});

export function ThemeProvider({ children }) {
  const [theme, setThemeState] = useState(readInitialTheme);
  const [activeUserId, setActiveUserId] = useState(null);

  const applyTheme = useCallback((next, uid = activeUserId) => {
    const normalized = next === 'dark' ? 'dark' : 'light';
    setThemeState(normalized);
    document.documentElement.setAttribute('data-theme', normalized);
    try {
      localStorage.setItem(ACTIVE_KEY, normalized);
      if (uid) {
        localStorage.setItem(userKey(uid), normalized);
      }
    } catch {
      // ignore storage errors
    }
  }, [activeUserId]);

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme);
  }, [theme]);

  const syncUserTheme = useCallback((uid) => {
    setActiveUserId(uid || null);
    if (!uid) return;
    try {
      const savedForUser = localStorage.getItem(userKey(uid));
      if (savedForUser === 'dark' || savedForUser === 'light') {
        setThemeState(savedForUser);
        document.documentElement.setAttribute('data-theme', savedForUser);
        localStorage.setItem(ACTIVE_KEY, savedForUser);
      } else {
        // Initialize this user's preference from the currently selected theme
        localStorage.setItem(userKey(uid), theme);
      }
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  const toggleTheme = useCallback(() => {
    applyTheme(theme === 'dark' ? 'light' : 'dark');
  }, [theme, applyTheme]);

  return (
    <ThemeContext.Provider
      value={{
        theme,
        isDark: theme === 'dark',
        toggleTheme,
        setTheme: applyTheme,
        syncUserTheme,
      }}
    >
      {children}
    </ThemeContext.Provider>
  );
}

export function useTheme() {
  return useContext(ThemeContext);
}
