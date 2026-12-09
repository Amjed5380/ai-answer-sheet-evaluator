import React, { useEffect, useState } from 'react';
import Navbar from './components/Navbar';
import AuthPage from './pages/AuthPage';
import BasketDetail from './pages/BasketDetail';
import Home from './pages/Home';
import SheetResultView from './pages/SheetResultView';
import StudentDashboard from './pages/StudentDashboard';
import StudentResultPage from './pages/StudentResultPage';
import TeacherDashboard from './pages/TeacherDashboard';
import {
  clearAuthSession,
  fetchCurrentUser,
  getStoredToken,
  getStoredUser,
} from './services/api';
import { EvaluationProvider } from './services/evaluationStore';

export default function App() {
  const [user, setUser] = useState(() => getStoredUser());
  const [mode, setMode] = useState('portal'); // 'portal' | 'phase1'
  const [selectedBasketId, setSelectedBasketId] = useState(null);
  const [selectedSheetId, setSelectedSheetId] = useState(null);

  // Verify stored JWT session on initial load
  useEffect(() => {
    const token = getStoredToken();
    if (!token) return;
    fetchCurrentUser()
      .then((freshUser) => setUser(freshUser))
      .catch(() => {
        clearAuthSession();
        setUser(null);
      });
  }, []);

  const handleLogout = () => {
    clearAuthSession();
    setUser(null);
    setSelectedBasketId(null);
    setSelectedSheetId(null);
    setMode('portal');
  };

  // Standalone Phase 1 Quick Extractor (also accessible without logging in)
  if (mode === 'phase1') {
    return (
      <div className="min-h-screen bg-slate-50">
        {user ? (
          <Navbar
            user={user}
            activeMode={mode}
            onSwitchMode={(next) => setMode(next)}
            onLogout={handleLogout}
          />
        ) : (
          <div className="border-b border-slate-200 bg-white px-6 py-2.5 text-right">
            <button
              type="button"
              onClick={() => setMode('portal')}
              className="text-xs font-semibold text-[#800020] hover:underline"
            >
              &larr; Back to Login / Teacher Portal
            </button>
          </div>
        )}
        <Home />
      </div>
    );
  }

  // Unauthenticated -> Auth screen
  if (!user) {
    return (
      <AuthPage
        onAuthSuccess={(loggedInUser) => {
          setUser(loggedInUser);
          setMode('portal');
        }}
        onOpenQuickExtractor={() => setMode('phase1')}
      />
    );
  }

  // Authenticated Student Portal
  if (user.role === 'student') {
    return (
      <div className="min-h-screen bg-slate-50">
        <Navbar
          user={user}
          activeMode={mode}
          onSwitchMode={() => setSelectedSheetId(null)}
          onLogout={handleLogout}
        />
        {selectedSheetId ? (
          <StudentResultPage
            sheetId={selectedSheetId}
            onBack={() => setSelectedSheetId(null)}
          />
        ) : (
          <StudentDashboard
            user={user}
            onSelectExam={(sid) => setSelectedSheetId(sid)}
          />
        )}
      </div>
    );
  }

  // Authenticated Teacher Portal
  return (
    <EvaluationProvider>
      <div className="min-h-screen bg-slate-50">
        <Navbar
          user={user}
          activeMode={mode}
          onSwitchMode={(next) => {
            setMode(next);
            if (next === 'portal') {
              setSelectedSheetId(null);
            }
          }}
          onLogout={handleLogout}
        />

        {selectedSheetId ? (
          <SheetResultView
            sheetId={selectedSheetId}
            onBack={() => setSelectedSheetId(null)}
          />
        ) : selectedBasketId ? (
          <BasketDetail
            basketId={selectedBasketId}
            onBack={() => setSelectedBasketId(null)}
            onOpenSheet={(sid) => setSelectedSheetId(sid)}
          />
        ) : (
          <TeacherDashboard onSelectBasket={(bid) => setSelectedBasketId(bid)} />
        )}
      </div>
    </EvaluationProvider>
  );
}
