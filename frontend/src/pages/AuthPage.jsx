import React, { useCallback, useEffect, useState } from 'react';
import {
  AlertCircle,
  BookOpenCheck,
  CheckCircle2,
  GraduationCap,
  KeyRound,
  Lock,
  Mail,
  RefreshCw,
  User,
  UserCheck,
} from 'lucide-react';
import {
  exchangeSupabaseSession,
  getRememberedEmail,
  loginUser,
  registerUser,
  verifyTeacherId,
} from '../services/api';
import { isSupabaseConfigured, supabase } from '../services/supabaseClient';

const PENDING_SIGNUP_KEY = 'ai_evaluator_pending_signup';

function readPendingSignup() {
  try {
    const raw = sessionStorage.getItem(PENDING_SIGNUP_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

function isClockSkewError(err) {
  const msg = String(err?.message || '').toLowerCase();
  return (
    msg.includes('not yet valid') ||
    msg.includes('(iat)') ||
    msg.includes('clock skew') ||
    msg.includes('clock is out of sync') ||
    msg.includes('ahead of current time')
  );
}

function formatAuthError(err, fallbackMessage) {
  if (isClockSkewError(err)) {
    return 'Your device clock appears out of sync with the authentication server. Please enable automatic date & time sync in your device settings and try signing in again.';
  }
  return err?.message || fallbackMessage;
}

export default function AuthPage({ onAuthSuccess }) {
  // 'login' | 'register' | 'verify_notice' | 'forgot' | 'reset_password' | 'google_onboarding'
  const [mode, setMode] = useState(() => {
    const h = window.location.hash;
    if (h === '#register') return 'register';
    if (h === '#forgot') return 'forgot';
    return 'login';
  });

  const switchAuthMode = useCallback((nextMode, { replace = false } = {}) => {
    setMode(nextMode);
    const hashMap = { login: '#login', register: '#register', forgot: '#forgot' };
    const targetHash = hashMap[nextMode];
    if (targetHash && window.location.hash !== targetHash) {
      if (replace) {
        window.history.replaceState({ authMode: nextMode }, '', targetHash);
      } else {
        window.history.pushState({ authMode: nextMode }, '', targetHash);
      }
    }
  }, []);
  const [name, setName] = useState('');
  const [email, setEmail] = useState(() => getRememberedEmail());
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [rememberMe, setRememberMe] = useState(() => Boolean(getRememberedEmail()));
  const [role, setRole] = useState('teacher');
  const [teacherUniqueId, setTeacherUniqueId] = useState('');

  // Pending Supabase session awaiting role selection (Google OAuth / cross-device email confirm)
  const [pendingToken, setPendingToken] = useState('');
  const [pendingEmail, setPendingEmail] = useState('');

  const [loading, setLoading] = useState(false);
  const [resending, setResending] = useState(false);
  const [showResendLink, setShowResendLink] = useState(false);
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  const completeSupabaseExchange = useCallback(
    async (accessToken, extra = {}) => {
      const pendingLocal = readPendingSignup();
      const effectiveRole = extra.role ?? pendingLocal?.role ?? null;
      const effectiveName = extra.name ?? pendingLocal?.name ?? null;
      const effectiveTeacherId = extra.teacherUniqueId ?? pendingLocal?.teacherUniqueId ?? null;

      const attemptExchange = (tokenToUse) =>
        exchangeSupabaseSession({
          accessToken: tokenToUse,
          role: effectiveRole,
          name: effectiveName,
          teacherUniqueId: effectiveTeacherId,
          rememberMe,
        });

      let res;
      let tokenUsed = accessToken;
      try {
        res = await attemptExchange(tokenUsed);
      } catch (err) {
        if (!isClockSkewError(err)) {
          throw err;
        }
        // Wait ~2.5s and retry token fetch/exchange once for minor client/server clock skew
        await new Promise((resolve) => setTimeout(resolve, 2500));
        if (supabase) {
          const { data: refreshed } = await supabase.auth.getSession();
          if (refreshed?.session?.access_token) {
            tokenUsed = refreshed.session.access_token;
          }
        }
        try {
          res = await attemptExchange(tokenUsed);
        } catch (retryErr) {
          throw new Error(formatAuthError(retryErr, 'Could not complete sign-in.'));
        }
      }

      if (res.needs_onboarding) {
        setPendingToken(tokenUsed);
        setPendingEmail(res.email || '');
        setName(res.suggested_name || '');
        setRole('student');
        setTeacherUniqueId('');
        setMode('google_onboarding');
        return;
      }

      sessionStorage.removeItem(PENDING_SIGNUP_KEY);
      onAuthSuccess(res.user);
    },
    [onAuthSuccess, rememberMe]
  );

  useEffect(() => {
    if (!isSupabaseConfigured || !supabase) return undefined;
    let active = true;

    const hashOrQuery = `${window.location.hash}${window.location.search}`;
    const isRecoveryRedirect = hashOrQuery.includes('type=recovery');

    // Clean OAuth/confirmation errors passed in URL query/hash
    const params = new URLSearchParams(window.location.search);
    const urlError = params.get('error_description') || params.get('error');
    if (urlError && active) {
      setError(urlError);
    }

    supabase.auth.getSession().then(async ({ data }) => {
      if (!active || !data?.session?.access_token) return;
      if (isRecoveryRedirect) {
        setMode('reset_password');
        return;
      }
      setLoading(true);
      try {
        await completeSupabaseExchange(data.session.access_token);
      } catch (err) {
        if (active) setError(formatAuthError(err, 'Could not complete sign-in.'));
      } finally {
        if (active) setLoading(false);
      }
    });

    const { data: authSub } = supabase.auth.onAuthStateChange((event, session) => {
      if (!active) return;
      if (event === 'PASSWORD_RECOVERY') {
        setError('');
        setNotice('');
        setMode('reset_password');
      } else if (event === 'SIGNED_IN' && session?.access_token && !isRecoveryRedirect) {
        setLoading(true);
        completeSupabaseExchange(session.access_token)
          .catch((err) => {
            if (active) setError(formatAuthError(err, 'Could not complete sign-in.'));
          })
          .finally(() => {
            if (active) setLoading(false);
          });
      }
    });

    return () => {
      active = false;
      authSub?.subscription?.unsubscribe();
    };
  }, [completeSupabaseExchange]);

  useEffect(() => {
    const hashOrQuery = `${window.location.hash}${window.location.search}`;
    if (
      !hashOrQuery.includes('access_token=') &&
      !hashOrQuery.includes('type=recovery') &&
      !window.location.search.includes('code=') &&
      (!window.location.hash || window.location.hash === '#/')
    ) {
      window.history.replaceState({ authMode: 'login' }, '', '#login');
    }

    const onPopState = (event) => {
      const stateMode = event.state?.authMode;
      if (stateMode === 'login' || stateMode === 'register' || stateMode === 'forgot') {
        setMode(stateMode);
        setError('');
        setNotice('');
      } else if (window.location.hash === '#register') {
        setMode('register');
      } else if (window.location.hash === '#forgot') {
        setMode('forgot');
      } else if (window.location.hash === '#login' || !window.location.hash) {
        setMode('login');
      }
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setNotice('');
    setShowResendLink(false);
    setLoading(true);

    const normalizedEmail = email.trim().toLowerCase();

    try {
      if (mode === 'login') {
        if (isSupabaseConfigured && supabase) {
          const { data, error: sbErr } = await supabase.auth.signInWithPassword({
            email: normalizedEmail,
            password,
          });
          if (sbErr) {
            const msg = (sbErr.message || '').toLowerCase();
            if (msg.includes('email not confirmed')) {
              setShowResendLink(true);
              throw new Error('Please verify your email address before signing in.');
            }
            if (msg.includes('invalid login credentials')) {
              // Graceful fallback for legacy local-only PostgreSQL accounts
              const legacy = await loginUser({ email: normalizedEmail, password, rememberMe });
              onAuthSuccess(legacy.user);
              return;
            }
            throw new Error(sbErr.message || 'Authentication failed.');
          }
          if (data?.session?.access_token) {
            await completeSupabaseExchange(data.session.access_token);
            return;
          }
        } else {
          const data = await loginUser({ email: normalizedEmail, password, rememberMe });
          onAuthSuccess(data.user);
        }
        return;
      }

      if (mode === 'register') {
        if (role === 'teacher') {
          await verifyTeacherId(teacherUniqueId);
        }

        if (isSupabaseConfigured && supabase) {
          sessionStorage.setItem(
            PENDING_SIGNUP_KEY,
            JSON.stringify({
              name: name.trim(),
              role,
              teacherUniqueId: role === 'teacher' ? teacherUniqueId.trim().toUpperCase() : '',
            })
          );

          const { data, error: signUpErr } = await supabase.auth.signUp({
            email: normalizedEmail,
            password,
            options: {
              data: { full_name: name.trim() },
              emailRedirectTo: window.location.origin,
            },
          });

          if (signUpErr) {
            sessionStorage.removeItem(PENDING_SIGNUP_KEY);
            throw new Error(signUpErr.message || 'Could not create account.');
          }

          if (data?.user && Array.isArray(data.user.identities) && data.user.identities.length === 0) {
            sessionStorage.removeItem(PENDING_SIGNUP_KEY);
            throw new Error('An account with this email already exists. Please sign in instead.');
          }

          if (data?.session?.access_token) {
            await completeSupabaseExchange(data.session.access_token, {
              name: name.trim(),
              role,
              teacherUniqueId: role === 'teacher' ? teacherUniqueId : '',
            });
            return;
          }

          setPendingEmail(normalizedEmail);
          setMode('verify_notice');
          return;
        }

        const data = await registerUser({
          name,
          email: normalizedEmail,
          password,
          role,
          teacherUniqueId: role === 'teacher' ? teacherUniqueId : '',
        });
        onAuthSuccess(data.user);
      }
    } catch (err) {
      setError(formatAuthError(err, 'Authentication failed.'));
    } finally {
      setLoading(false);
    }
  };

  const handleResendVerification = async () => {
    const targetEmail = (pendingEmail || email).trim().toLowerCase();
    if (!supabase || !targetEmail) return;
    setResending(true);
    setError('');
    setNotice('');
    try {
      const { error: resendErr } = await supabase.auth.resend({
        type: 'signup',
        email: targetEmail,
        options: { emailRedirectTo: window.location.origin },
      });
      if (resendErr) throw new Error(resendErr.message);
      setNotice(`Verification link re-sent to ${targetEmail}.`);
    } catch (err) {
      setError(err.message || 'Could not resend verification email.');
    } finally {
      setResending(false);
    }
  };

  const handleForgotPassword = async (e) => {
    e.preventDefault();
    if (!supabase) return;
    setError('');
    setNotice('');
    setLoading(true);
    try {
      const targetEmail = email.trim().toLowerCase();
      const { error: resetErr } = await supabase.auth.resetPasswordForEmail(targetEmail, {
        redirectTo: window.location.origin,
      });
      if (resetErr) throw new Error(resetErr.message);
      setNotice(`Password reset link sent to ${targetEmail}. Check your inbox.`);
    } catch (err) {
      setError(err.message || 'Could not send password reset email.');
    } finally {
      setLoading(false);
    }
  };

  const handleResetPasswordSubmit = async (e) => {
    e.preventDefault();
    if (!supabase) return;
    setError('');
    setNotice('');
    if (password !== confirmPassword) {
      setError('Passwords do not match.');
      return;
    }
    setLoading(true);
    try {
      const { data, error: updErr } = await supabase.auth.updateUser({ password });
      if (updErr) throw new Error(updErr.message);
      const { data: sessionData } = await supabase.auth.getSession();
      if (sessionData?.session?.access_token) {
        window.history.replaceState({}, document.title, window.location.pathname);
        await completeSupabaseExchange(sessionData.session.access_token);
        return;
      }
      if (data?.user) {
        setMode('login');
        setNotice('Password updated! Please sign in with your new password.');
      }
    } catch (err) {
      setError(err.message || 'Failed to update password.');
    } finally {
      setLoading(false);
    }
  };

  const handleGoogleOnboardingSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      await completeSupabaseExchange(pendingToken, {
        role,
        name,
        teacherUniqueId: role === 'teacher' ? teacherUniqueId : '',
      });
    } catch (err) {
      setError(err.message || 'Could not complete registration.');
    } finally {
      setLoading(false);
    }
  };

  const handleCancelOnboarding = async () => {
    setPendingToken('');
    setPendingEmail('');
    sessionStorage.removeItem(PENDING_SIGNUP_KEY);
    await supabase?.auth.signOut().catch(() => {});
    setMode('login');
    setError('');
  };

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col justify-center py-10 px-4 sm:px-6 lg:px-8">
      <div className="sm:mx-auto sm:w-full sm:max-w-md text-center">
        <div className="mx-auto flex h-16 w-16 items-center justify-center rounded-2xl bg-[#800020] text-white shadow-md">
          <BookOpenCheck className="h-8 w-8" />
        </div>
        <h2 className="mt-4 text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
          Red<span className="text-[#800020]">ink</span>
        </h2>
        <p className="mt-1.5 text-[15px] text-slate-600">
          AI Answer Sheet Evaluator
        </p>
      </div>

      <div className="mt-8 sm:mx-auto sm:w-full sm:max-w-md">
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm sm:p-8">
          {(mode === 'login' || mode === 'register') && (
            <div className="mb-6 grid grid-cols-2 rounded-xl bg-slate-100 p-1">
              <button
                type="button"
                onClick={() => {
                  switchAuthMode('login');
                  setError('');
                  setNotice('');
                  setShowResendLink(false);
                }}
                className={`rounded-lg py-2.5 text-[15px] font-semibold transition ${
                  mode === 'login' ? 'bg-white text-[#800020] shadow-sm' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Sign In
              </button>
              <button
                type="button"
                onClick={() => {
                  switchAuthMode('register');
                  setError('');
                  setNotice('');
                  setShowResendLink(false);
                }}
                className={`rounded-lg py-2.5 text-[15px] font-semibold transition ${
                  mode === 'register' ? 'bg-white text-[#800020] shadow-sm' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Create Account
              </button>
            </div>
          )}

          {error && (
            <div className="mb-4 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-sm text-rose-700">
              <div className="flex items-start gap-2">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
                <span>{error}</span>
              </div>
              {showResendLink && isSupabaseConfigured && (
                <button
                  type="button"
                  disabled={resending}
                  onClick={handleResendVerification}
                  className="mt-2 inline-flex items-center gap-1 text-xs font-semibold text-[#800020] underline hover:opacity-80 disabled:opacity-50"
                >
                  <RefreshCw className={`h-3 w-3 ${resending ? 'animate-spin' : ''}`} />
                  {resending ? 'Sending...' : 'Resend verification email'}
                </button>
              )}
            </div>
          )}

          {notice && (
            <div className="mb-4 flex items-start gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-3.5 py-2.5 text-sm text-emerald-800">
              <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{notice}</span>
            </div>
          )}

          {mode === 'verify_notice' ? (
            <div className="space-y-4 text-center">
              <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-full bg-emerald-50 text-emerald-700">
                <Mail className="h-7 w-7" />
              </div>
              <h3 className="text-xl font-bold text-slate-900">Verify your email</h3>
              <p className="text-[15px] text-slate-600">
                We sent a confirmation link to{' '}
                <strong className="text-slate-900">{pendingEmail}</strong>. Click the link in your
                inbox, then sign in to your portal.
              </p>
              <div className="flex flex-col gap-2.5 pt-2">
                <button
                  type="button"
                  disabled={resending}
                  onClick={handleResendVerification}
                  className="inline-flex w-full items-center justify-center gap-2 rounded-xl border border-slate-300 bg-white py-3 text-[15px] font-semibold text-slate-700 transition hover:bg-slate-50 disabled:opacity-60"
                >
                  <RefreshCw className={`h-4 w-4 ${resending ? 'animate-spin' : ''}`} />
                  {resending ? 'Resending...' : 'Resend verification email'}
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setMode('login');
                    setError('');
                    setNotice('');
                  }}
                  className="w-full rounded-xl bg-[#800020] py-3 text-[15px] font-semibold text-white transition hover:bg-[#66001a]"
                >
                  Back to Sign In
                </button>
              </div>
            </div>
          ) : mode === 'forgot' ? (
            <form onSubmit={handleForgotPassword} className="space-y-4">
              <div>
                <h3 className="text-lg font-bold text-slate-900">Reset Password</h3>
                <p className="mt-1 text-[13px] text-slate-500">
                  Enter your account email and we will send you a password reset link.
                </p>
              </div>
              <div>
                <label className="mb-1.5 block text-[13px] font-semibold uppercase tracking-wide text-slate-600">
                  Email Address
                </label>
                <div className="relative">
                  <Mail className="pointer-events-none absolute left-3.5 top-3 h-[18px] w-[18px] text-slate-400" />
                  <input
                    type="email"
                    required
                    value={email}
                    onChange={(e) => setEmail(e.target.value)}
                    placeholder="Enter your email address"
                    className="w-full rounded-xl border border-slate-300 bg-white py-2.5 pl-10 pr-3.5 text-[15px] text-slate-900 focus:border-[#800020] focus:outline-none focus:ring-2 focus:ring-[#800020]/15"
                  />
                </div>
              </div>
              <button
                type="submit"
                disabled={loading}
                className="w-full rounded-xl bg-[#800020] py-3 text-[15px] font-semibold text-white shadow-sm transition hover:bg-[#66001a] disabled:opacity-60"
              >
                {loading ? 'Sending...' : 'Send Reset Link'}
              </button>
              <button
                type="button"
                onClick={() => {
                  setMode('login');
                  setError('');
                  setNotice('');
                }}
                className="w-full text-center text-[13px] font-semibold text-slate-500 hover:text-[#800020]"
              >
                Back to Sign In
              </button>
            </form>
          ) : mode === 'reset_password' ? (
            <form onSubmit={handleResetPasswordSubmit} className="space-y-4">
              <div>
                <h3 className="text-lg font-bold text-slate-900">Set New Password</h3>
                <p className="mt-1 text-[13px] text-slate-500">
                  Choose a new password for your account.
                </p>
              </div>
              <div>
                <label className="mb-1.5 block text-[13px] font-semibold uppercase tracking-wide text-slate-600">
                  New Password
                </label>
                <div className="relative">
                  <Lock className="pointer-events-none absolute left-3.5 top-3 h-[18px] w-[18px] text-slate-400" />
                  <input
                    type="password"
                    required
                    minLength={6}
                    maxLength={72}
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    placeholder="Enter new password"
                    className="w-full rounded-xl border border-slate-300 bg-white py-2.5 pl-10 pr-3.5 text-[15px] text-slate-900 focus:border-[#800020] focus:outline-none focus:ring-2 focus:ring-[#800020]/15"
                  />
                </div>
              </div>
              <div>
                <label className="mb-1.5 block text-[13px] font-semibold uppercase tracking-wide text-slate-600">
                  Confirm Password
                </label>
                <div className="relative">
                  <Lock className="pointer-events-none absolute left-3.5 top-3 h-[18px] w-[18px] text-slate-400" />
                  <input
                    type="password"
                    required
                    minLength={6}
                    maxLength={72}
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    placeholder="Confirm new password"
                    className="w-full rounded-xl border border-slate-300 bg-white py-2.5 pl-10 pr-3.5 text-[15px] text-slate-900 focus:border-[#800020] focus:outline-none focus:ring-2 focus:ring-[#800020]/15"
                  />
                </div>
              </div>
              <button
                type="submit"
                disabled={loading}
                className="w-full rounded-xl bg-[#800020] py-3 text-[15px] font-semibold text-white shadow-sm transition hover:bg-[#66001a] disabled:opacity-60"
              >
                {loading ? 'Updating...' : 'Update Password'}
              </button>
            </form>
          ) : mode === 'google_onboarding' ? (
            <form onSubmit={handleGoogleOnboardingSubmit} className="space-y-4">
              <div>
                <h3 className="text-lg font-bold text-slate-900">Complete Your Account</h3>
                <p className="mt-1 text-[13px] text-slate-500">
                  Signed in as <strong className="text-slate-800">{pendingEmail}</strong>. Select your role to continue.
                </p>
              </div>
              <div>
                <label className="mb-1.5 block text-[13px] font-semibold uppercase tracking-wide text-slate-600">
                  Full Name
                </label>
                <div className="relative">
                  <User className="pointer-events-none absolute left-3.5 top-3 h-[18px] w-[18px] text-slate-400" />
                  <input
                    type="text"
                    required
                    minLength={2}
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="FULL NAME"
                    className="w-full rounded-xl border border-slate-300 bg-white py-2.5 pl-10 pr-3.5 text-[15px] text-slate-900 focus:border-[#800020] focus:outline-none focus:ring-2 focus:ring-[#800020]/15"
                  />
                </div>
              </div>
              <div>
                <label className="mb-1.5 block text-[13px] font-semibold uppercase tracking-wide text-slate-600">
                  Account Role
                </label>
                <div className="grid grid-cols-2 gap-3">
                  <button
                    type="button"
                    onClick={() => {
                      setRole('teacher');
                      setError('');
                    }}
                    className={`flex items-center justify-center gap-2 rounded-xl border px-3 py-3 text-[15px] font-medium transition ${
                      role === 'teacher'
                        ? 'border-[#800020] bg-[#fbf0f2] text-[#800020]'
                        : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                    }`}
                  >
                    <UserCheck className="h-[18px] w-[18px]" />
                    Teacher
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setRole('student');
                      setTeacherUniqueId('');
                      setError('');
                    }}
                    className={`flex items-center justify-center gap-2 rounded-xl border px-3 py-3 text-[15px] font-medium transition ${
                      role === 'student'
                        ? 'border-[#800020] bg-[#fbf0f2] text-[#800020]'
                        : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                    }`}
                  >
                    <GraduationCap className="h-[18px] w-[18px]" />
                    Student
                  </button>
                </div>
              </div>
              {role === 'teacher' && (
                <div>
                  <label className="mb-1.5 block text-[13px] font-semibold uppercase tracking-wide text-slate-600">
                    Teacher ID
                  </label>
                  <div className="relative">
                    <KeyRound className="pointer-events-none absolute left-3.5 top-3 h-[18px] w-[18px] text-slate-400" />
                    <input
                      type="text"
                      required
                      minLength={4}
                      maxLength={64}
                      value={teacherUniqueId}
                      onChange={(e) => setTeacherUniqueId(e.target.value.toUpperCase())}
                      placeholder="Unique ID"
                      className="w-full rounded-xl border border-slate-300 bg-white py-2.5 pl-10 pr-3.5 font-mono text-[15px] uppercase placeholder:font-sans placeholder:normal-case text-slate-900 focus:border-[#800020] focus:outline-none focus:ring-2 focus:ring-[#800020]/15"
                    />
                  </div>
                  <p className="mt-1 text-xs text-slate-500">
                    Enter your authorized Teacher ID.
                  </p>
                </div>
              )}
              <button
                type="submit"
                disabled={loading}
                className="w-full rounded-xl bg-[#800020] py-3 text-[15px] font-semibold text-white shadow-sm transition hover:bg-[#66001a] disabled:opacity-60"
              >
                {loading ? 'Please wait...' : 'Continue to Portal'}
              </button>
              <button
                type="button"
                onClick={handleCancelOnboarding}
                className="w-full text-center text-[13px] font-semibold text-slate-500 hover:text-[#800020]"
              >
                Cancel &amp; Use Another Account
              </button>
            </form>
          ) : (
            <>
              <form onSubmit={handleSubmit} className="space-y-4">
                {mode === 'register' && (
                  <>
                    <div>
                      <label className="mb-1.5 block text-[13px] font-semibold uppercase tracking-wide text-slate-600">
                        Full Name
                      </label>
                      <div className="relative">
                        <User className="pointer-events-none absolute left-3.5 top-3 h-[18px] w-[18px] text-slate-400" />
                        <input
                          type="text"
                          required
                          minLength={2}
                          value={name}
                          onChange={(e) => setName(e.target.value)}
                          placeholder="FULL NAME"
                          className="w-full rounded-xl border border-slate-300 bg-white py-2.5 pl-10 pr-3.5 text-[15px] text-slate-900 focus:border-[#800020] focus:outline-none focus:ring-2 focus:ring-[#800020]/15"
                        />
                      </div>
                    </div>

                    <div>
                      <label className="mb-1.5 block text-[13px] font-semibold uppercase tracking-wide text-slate-600">
                        Account Role
                      </label>
                      <div className="grid grid-cols-2 gap-3">
                        <button
                          type="button"
                          onClick={() => {
                            setRole('teacher');
                            setError('');
                          }}
                          className={`flex items-center justify-center gap-2 rounded-xl border px-3 py-3 text-[15px] font-medium transition ${
                            role === 'teacher'
                              ? 'border-[#800020] bg-[#fbf0f2] text-[#800020]'
                              : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                          }`}
                        >
                          <UserCheck className="h-[18px] w-[18px]" />
                          Teacher
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setRole('student');
                            setTeacherUniqueId('');
                            setError('');
                          }}
                          className={`flex items-center justify-center gap-2 rounded-xl border px-3 py-3 text-[15px] font-medium transition ${
                            role === 'student'
                              ? 'border-[#800020] bg-[#fbf0f2] text-[#800020]'
                              : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                          }`}
                        >
                          <GraduationCap className="h-[18px] w-[18px]" />
                          Student
                        </button>
                      </div>
                    </div>

                    {role === 'teacher' && (
                      <div>
                        <label className="mb-1.5 block text-[13px] font-semibold uppercase tracking-wide text-slate-600">
                          Teacher ID
                        </label>
                        <div className="relative">
                          <KeyRound className="pointer-events-none absolute left-3.5 top-3 h-[18px] w-[18px] text-slate-400" />
                          <input
                            type="text"
                            required
                            minLength={4}
                            maxLength={64}
                            value={teacherUniqueId}
                            onChange={(e) => setTeacherUniqueId(e.target.value.toUpperCase())}
                            placeholder="Unique ID"
                            className="w-full rounded-xl border border-slate-300 bg-white py-2.5 pl-10 pr-3.5 font-mono text-[15px] uppercase placeholder:font-sans placeholder:normal-case text-slate-900 focus:border-[#800020] focus:outline-none focus:ring-2 focus:ring-[#800020]/15"
                          />
                        </div>
                        <p className="mt-1 text-xs text-slate-500">
                          Enter your authorized Teacher ID.
                        </p>
                      </div>
                    )}
                  </>
                )}

                <div>
                  <label className="mb-1.5 block text-[13px] font-semibold uppercase tracking-wide text-slate-600">
                    Email Address
                  </label>
                  <div className="relative">
                    <Mail className="pointer-events-none absolute left-3.5 top-3 h-[18px] w-[18px] text-slate-400" />
                    <input
                      type="email"
                      required
                      value={email}
                      onChange={(e) => setEmail(e.target.value)}
                      placeholder="Enter your email address"
                      className="w-full rounded-xl border border-slate-300 bg-white py-2.5 pl-10 pr-3.5 text-[15px] text-slate-900 focus:border-[#800020] focus:outline-none focus:ring-2 focus:ring-[#800020]/15"
                    />
                  </div>
                </div>

                <div>
                  <label className="mb-1.5 block text-[13px] font-semibold uppercase tracking-wide text-slate-600">
                    Password
                  </label>
                  <div className="relative">
                    <Lock className="pointer-events-none absolute left-3.5 top-3 h-[18px] w-[18px] text-slate-400" />
                    <input
                      type="password"
                      required
                      minLength={mode === 'register' ? 6 : undefined}
                      maxLength={72}
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                      placeholder="Enter your password"
                      className="w-full rounded-xl border border-slate-300 bg-white py-2.5 pl-10 pr-3.5 text-[15px] text-slate-900 focus:border-[#800020] focus:outline-none focus:ring-2 focus:ring-[#800020]/15"
                    />
                  </div>
                </div>

                {mode === 'login' && (
                  <div className="flex items-center justify-between">
                    <label className="inline-flex cursor-pointer select-none items-center gap-2 text-[13px] font-medium text-slate-600">
                      <input
                        type="checkbox"
                        checked={rememberMe}
                        onChange={(e) => setRememberMe(e.target.checked)}
                        className="h-4 w-4 rounded border-slate-300 accent-[#800020] focus:ring-[#800020]"
                      />
                      Remember me
                    </label>
                    {isSupabaseConfigured && (
                      <button
                        type="button"
                        onClick={() => {
                          switchAuthMode('forgot');
                          setError('');
                          setNotice('');
                        }}
                        className="text-[13px] font-semibold text-[#800020] hover:underline"
                      >
                        Forgot password?
                      </button>
                    )}
                  </div>
                )}

                <button
                  type="submit"
                  disabled={loading}
                  className="w-full rounded-xl bg-[#800020] py-3 text-[15px] font-semibold text-white shadow-sm transition hover:bg-[#66001a] disabled:cursor-not-allowed disabled:opacity-60"
                >
                  {loading
                    ? 'Please wait...'
                    : mode === 'login'
                    ? 'Sign In'
                    : 'Create Account'}
                </button>
              </form>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
