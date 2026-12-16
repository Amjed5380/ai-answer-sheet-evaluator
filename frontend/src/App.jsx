import React, { Suspense, lazy, useCallback, useEffect, useState } from 'react';
import { Loader2 } from 'lucide-react';
import Navbar from './components/Navbar';
import AuthPage from './pages/AuthPage';
import StudentDashboard from './pages/StudentDashboard';
import TeacherDashboard from './pages/TeacherDashboard';

const BasketDetail = lazy(() => import('./pages/BasketDetail'));
const Home = lazy(() => import('./pages/Home'));
const SheetResultView = lazy(() => import('./pages/SheetResultView'));
const SideBySideComparisonView = lazy(() => import('./pages/SideBySideComparisonView'));
const SimilarityDashboard = lazy(() => import('./pages/SimilarityDashboard'));
const StudentResultPage = lazy(() => import('./pages/StudentResultPage'));

function RouteSuspenseFallback() {
  return (
    <div className="flex w-full items-center justify-center px-4 py-16 text-sm text-slate-500">
      <Loader2 className="mr-2 h-5 w-5 animate-spin text-[#800020]" />
      Loading view...
    </div>
  );
}
import {
  clearAuthSession,
  fetchCurrentUser,
  getStoredToken,
  getStoredUser,
} from './services/api';
import { supabase } from './services/supabaseClient';
import { EvaluationProvider } from './services/evaluationStore';

function hasAuthCallbackHash() {
  const hash = window.location.hash || '';
  const search = window.location.search || '';
  return (
    hash.includes('access_token=') ||
    hash.includes('type=recovery') ||
    hash.includes('error=') ||
    search.includes('code=')
  );
}

function parseRouteFromHash(hash) {
  if (!hash || !hash.startsWith('#/')) {
    return {
      mode: 'portal',
      selectedBasketId: null,
      selectedSheetId: null,
      similarityView: false,
      comparisonId: null,
    };
  }
  const path = hash.slice(1); // '/exam/5/sheet/9'
  if (path === '/extractor') {
    return {
      mode: 'phase1',
      selectedBasketId: null,
      selectedSheetId: null,
      similarityView: false,
      comparisonId: null,
    };
  }
  const similarityPairMatch = path.match(/^\/exam\/(\d+)\/similarity\/(\d+)$/);
  if (similarityPairMatch) {
    return {
      mode: 'portal',
      selectedBasketId: Number(similarityPairMatch[1]),
      selectedSheetId: null,
      similarityView: true,
      comparisonId: Number(similarityPairMatch[2]),
    };
  }
  const similarityDashMatch = path.match(/^\/exam\/(\d+)\/similarity$/);
  if (similarityDashMatch) {
    return {
      mode: 'portal',
      selectedBasketId: Number(similarityDashMatch[1]),
      selectedSheetId: null,
      similarityView: true,
      comparisonId: null,
    };
  }
  const teacherSheetMatch = path.match(/^\/exam\/(\d+)\/sheet\/(\d+)$/);
  if (teacherSheetMatch) {
    return {
      mode: 'portal',
      selectedBasketId: Number(teacherSheetMatch[1]),
      selectedSheetId: Number(teacherSheetMatch[2]),
      similarityView: false,
      comparisonId: null,
    };
  }
  const basketMatch = path.match(/^\/exam\/(\d+)$/);
  if (basketMatch) {
    return {
      mode: 'portal',
      selectedBasketId: Number(basketMatch[1]),
      selectedSheetId: null,
      similarityView: false,
      comparisonId: null,
    };
  }
  const studentSheetMatch = path.match(/^\/student\/exam\/(\d+)$/);
  if (studentSheetMatch) {
    return {
      mode: 'portal',
      selectedBasketId: null,
      selectedSheetId: Number(studentSheetMatch[1]),
      similarityView: false,
      comparisonId: null,
    };
  }
  const sheetOnlyMatch = path.match(/^\/sheet\/(\d+)$/);
  if (sheetOnlyMatch) {
    return {
      mode: 'portal',
      selectedBasketId: null,
      selectedSheetId: Number(sheetOnlyMatch[1]),
      similarityView: false,
      comparisonId: null,
    };
  }
  return {
    mode: 'portal',
    selectedBasketId: null,
    selectedSheetId: null,
    similarityView: false,
    comparisonId: null,
  };
}

function buildHashForRoute(route, role) {
  if (route.mode === 'phase1') return '#/extractor';
  if (role === 'student' && route.selectedSheetId) {
    return `#/student/exam/${route.selectedSheetId}`;
  }
  if (route.selectedBasketId && route.similarityView && route.comparisonId) {
    return `#/exam/${route.selectedBasketId}/similarity/${route.comparisonId}`;
  }
  if (route.selectedBasketId && route.similarityView) {
    return `#/exam/${route.selectedBasketId}/similarity`;
  }
  if (route.selectedBasketId && route.selectedSheetId) {
    return `#/exam/${route.selectedBasketId}/sheet/${route.selectedSheetId}`;
  }
  if (route.selectedBasketId) {
    return `#/exam/${route.selectedBasketId}`;
  }
  if (route.selectedSheetId) {
    return `#/sheet/${route.selectedSheetId}`;
  }
  return '#/';
}

export default function App() {
  const [user, setUser] = useState(() => getStoredUser());
  const initialRoute = parseRouteFromHash(window.location.hash);
  const [mode, setMode] = useState(initialRoute.mode);
  const [selectedBasketId, setSelectedBasketId] = useState(initialRoute.selectedBasketId);
  const [selectedSheetId, setSelectedSheetId] = useState(initialRoute.selectedSheetId);
  const [similarityView, setSimilarityView] = useState(initialRoute.similarityView);
  const [comparisonId, setComparisonId] = useState(initialRoute.comparisonId);

  const applyRouteState = useCallback((route) => {
    setMode(route.mode || 'portal');
    setSelectedBasketId(route.selectedBasketId ?? null);
    setSelectedSheetId(route.selectedSheetId ?? null);
    setSimilarityView(Boolean(route.similarityView));
    setComparisonId(route.comparisonId ?? null);
  }, []);

  const navigateTo = useCallback(
    (nextRoute, { replace = false, roleOverride = null } = {}) => {
      const normalized = {
        mode: nextRoute.mode || 'portal',
        selectedBasketId: nextRoute.selectedBasketId ?? null,
        selectedSheetId: nextRoute.selectedSheetId ?? null,
        similarityView: Boolean(nextRoute.similarityView),
        comparisonId: nextRoute.comparisonId ?? null,
      };
      applyRouteState(normalized);

      const targetHash = buildHashForRoute(normalized, roleOverride || user?.role);
      if (window.location.hash !== targetHash) {
        if (replace) {
          window.history.replaceState({ appRoute: normalized }, '', targetHash);
        } else {
          window.history.pushState({ appRoute: normalized }, '', targetHash);
        }
      }
    },
    [applyRouteState, user?.role]
  );

  // Verify stored JWT session on initial load & initialize base history state
  useEffect(() => {
    if (!hasAuthCallbackHash() && !window.location.hash.startsWith('#/')) {
      const current = { mode, selectedBasketId, selectedSheetId };
      if (user) {
        window.history.replaceState({ appRoute: current }, '', buildHashForRoute(current, user.role));
      }
    }

    const token = getStoredToken();
    if (!token) return;
    fetchCurrentUser()
      .then((freshUser) => setUser(freshUser))
      .catch(() => {
        clearAuthSession();
        setUser(null);
      });
    // Run once on mount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Handle browser Back / Forward buttons cleanly inside the SPA
  useEffect(() => {
    const handlePopState = (event) => {
      if (event.state?.appRoute) {
        applyRouteState(event.state.appRoute);
      } else if (window.location.hash.startsWith('#/')) {
        applyRouteState(parseRouteFromHash(window.location.hash));
      } else {
        applyRouteState({ mode: 'portal', selectedBasketId: null, selectedSheetId: null });
      }
    };
    window.addEventListener('popstate', handlePopState);
    return () => window.removeEventListener('popstate', handlePopState);
  }, [applyRouteState]);

  const handleLogout = () => {
    clearAuthSession();
    supabase?.auth.signOut().catch(() => {});
    setUser(null);
    const resetRoute = { mode: 'portal', selectedBasketId: null, selectedSheetId: null };
    applyRouteState(resetRoute);
    window.history.replaceState({ authMode: 'login' }, '', '#login');
  };

  // Standalone Phase 1 Quick Extractor (also accessible without logging in)
  if (mode === 'phase1') {
    return (
      <div className="min-h-screen bg-slate-50">
        {user ? (
          <Navbar
            user={user}
            activeMode={mode}
            onSwitchMode={(next) =>
              navigateTo({
                mode: next,
                selectedBasketId: next === 'portal' ? selectedBasketId : null,
                selectedSheetId: next === 'portal' ? null : selectedSheetId,
              })
            }
            onLogout={handleLogout}
          />
        ) : (
          <div className="border-b border-slate-200 bg-white px-6 py-2.5 text-right">
            <button
              type="button"
              onClick={() => navigateTo({ mode: 'portal', selectedBasketId: null, selectedSheetId: null })}
              className="text-xs font-semibold text-[#800020] hover:underline"
            >
              &larr; Back to Login / Teacher Portal
            </button>
          </div>
        )}
        <Suspense fallback={<RouteSuspenseFallback />}>
          <Home />
        </Suspense>
      </div>
    );
  }

  // Unauthenticated -> Auth screen
  if (!user) {
    return (
      <AuthPage
        onAuthSuccess={(loggedInUser) => {
          setUser(loggedInUser);
          navigateTo(
            { mode: 'portal', selectedBasketId: null, selectedSheetId: null },
            { replace: hasAuthCallbackHash(), roleOverride: loggedInUser?.role }
          );
        }}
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
          onSwitchMode={() =>
            navigateTo({ mode: 'portal', selectedBasketId: null, selectedSheetId: null })
          }
          onLogout={handleLogout}
        />
        {selectedSheetId ? (
          <Suspense fallback={<RouteSuspenseFallback />}>
            <StudentResultPage
              sheetId={selectedSheetId}
              onBack={() =>
                navigateTo({ mode: 'portal', selectedBasketId: null, selectedSheetId: null })
              }
            />
          </Suspense>
        ) : (
          <StudentDashboard
            user={user}
            onSelectExam={(sid) =>
              navigateTo({ mode: 'portal', selectedBasketId: null, selectedSheetId: sid })
            }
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
            if (next === 'portal') {
              navigateTo({ mode: 'portal', selectedBasketId: null, selectedSheetId: null });
            } else {
              navigateTo({ mode: next, selectedBasketId: null, selectedSheetId: null });
            }
          }}
          onLogout={handleLogout}
        />

        <Suspense fallback={<RouteSuspenseFallback />}>
          {selectedSheetId ? (
            <SheetResultView
              sheetId={selectedSheetId}
              basketId={selectedBasketId}
              onSelectSheet={(nextSheetId) =>
                navigateTo({ mode: 'portal', selectedBasketId, selectedSheetId: nextSheetId })
              }
              onBack={() =>
                navigateTo({ mode: 'portal', selectedBasketId, selectedSheetId: null })
              }
            />
          ) : selectedBasketId && similarityView && comparisonId ? (
            <SideBySideComparisonView
              comparisonId={comparisonId}
              onBack={() =>
                navigateTo({
                  mode: 'portal',
                  selectedBasketId,
                  selectedSheetId: null,
                  similarityView: true,
                  comparisonId: null,
                })
              }
            />
          ) : selectedBasketId && similarityView ? (
            <SimilarityDashboard
              basketId={selectedBasketId}
              onBack={() =>
                navigateTo({ mode: 'portal', selectedBasketId, selectedSheetId: null })
              }
              onOpenComparison={(cid) =>
                navigateTo({
                  mode: 'portal',
                  selectedBasketId,
                  selectedSheetId: null,
                  similarityView: true,
                  comparisonId: cid,
                })
              }
            />
          ) : selectedBasketId ? (
            <BasketDetail
              basketId={selectedBasketId}
              onBack={() =>
                navigateTo({ mode: 'portal', selectedBasketId: null, selectedSheetId: null })
              }
              onOpenSheet={(sid) =>
                navigateTo({ mode: 'portal', selectedBasketId, selectedSheetId: sid })
              }
              onOpenSimilarity={(bid) =>
                navigateTo({
                  mode: 'portal',
                  selectedBasketId: bid,
                  selectedSheetId: null,
                  similarityView: true,
                  comparisonId: null,
                })
              }
            />
          ) : (
            <TeacherDashboard
              onSelectBasket={(bid) =>
                navigateTo({ mode: 'portal', selectedBasketId: bid, selectedSheetId: null })
              }
            />
          )}
        </Suspense>
      </div>
    </EvaluationProvider>
  );
}
