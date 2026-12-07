import React, { useEffect, useState } from 'react';
import { GraduationCap } from 'lucide-react';
import Navbar from './components/Navbar';
import AuthPage from './pages/AuthPage';
import BasketDetail from './pages/BasketDetail';
import Home from './pages/Home';
import SheetResultView from './pages/SheetResultView';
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

  // Student Portal placeholder until Steps 5-6 backend APIs are added
  if (user.role === 'student') {
    return (
      <div className="min-h-screen bg-slate-50">
        <Navbar user={user} activeMode={mode} onSwitchMode={setMode} onLogout={handleLogout} />
        <div className="mx-auto mt-16 max-w-lg rounded-2xl border border-slate-200 bg-white p-8 text-center shadow-xs">
          <GraduationCap className="mx-auto h-12 w-12 text-[#800020]" />
          <h2 className="mt-4 text-xl font-bold text-slate-900">Welcome, {user.name}!</h2>
          <p className="mt-2 text-sm text-slate-600">
            Your student account is active and stored in Supabase PostgreSQL.
          </p>
          <p className="mt-3 rounded-xl bg-slate-50 p-3 text-xs text-slate-500">
            The Student Portal (viewing your evaluated papers, teacher feedback, and grounded RAG AI Chat)
            will be connected next in Steps 5–6! For now, sign in with a <strong>Teacher</strong> account
            to create exams, upload answer sheets, and run AI evaluation.
          </p>
          <button
            type="button"
            onClick={handleLogout}
            className="mt-5 rounded-xl bg-[#800020] px-5 py-2 text-sm font-semibold text-white hover:bg-[#66001a]"
          >
            Sign Out / Switch to Teacher
          </button>
        </div>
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
