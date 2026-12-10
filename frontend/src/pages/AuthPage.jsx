import React, { useState } from 'react';
import { BookOpenCheck, GraduationCap, KeyRound, Lock, Mail, User, UserCheck, AlertCircle } from 'lucide-react';
import { loginUser, registerUser } from '../services/api';

export default function AuthPage({ onAuthSuccess }) {
  const [mode, setMode] = useState('login'); // 'login' | 'register'
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [role, setRole] = useState('teacher');
  const [teacherUniqueId, setTeacherUniqueId] = useState('');
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');
    setLoading(true);
    try {
      const data =
        mode === 'login'
          ? await loginUser({ email, password })
          : await registerUser({
              name,
              email,
              password,
              role,
              teacherUniqueId: role === 'teacher' ? teacherUniqueId : '',
            });
      onAuthSuccess(data.user);
    } catch (err) {
      setError(err.message || 'Authentication failed.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 flex flex-col justify-center py-10 px-4 sm:px-6 lg:px-8">
      <div className="sm:mx-auto sm:w-full sm:max-w-md text-center">
        <div className="mx-auto flex h-14 w-14 items-center justify-center rounded-2xl bg-[#800020] text-white shadow-md">
          <BookOpenCheck className="h-7 w-7" />
        </div>
        <h2 className="mt-4 text-2xl font-bold tracking-tight text-slate-900">
          AI Answer Sheet Evaluator
        </h2>
        <p className="mt-1 text-sm text-slate-600">
          Automated Handwritten Digitization &amp; Rubric Grading
        </p>
      </div>

      <div className="mt-8 sm:mx-auto sm:w-full sm:max-w-md">
        <div className="rounded-2xl border border-slate-200 bg-white p-6 shadow-sm sm:p-8">
          <div className="mb-6 grid grid-cols-2 rounded-xl bg-slate-100 p-1">
            <button
              type="button"
              onClick={() => {
                setMode('login');
                setError('');
              }}
              className={`rounded-lg py-2 text-sm font-semibold transition ${
                mode === 'login' ? 'bg-white text-[#800020] shadow-sm' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Sign In
            </button>
            <button
              type="button"
              onClick={() => {
                setMode('register');
                setError('');
              }}
              className={`rounded-lg py-2 text-sm font-semibold transition ${
                mode === 'register' ? 'bg-white text-[#800020] shadow-sm' : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Create Account
            </button>
          </div>

          {error && (
            <div className="mb-4 flex items-start gap-2 rounded-xl border border-rose-200 bg-rose-50 px-3.5 py-2.5 text-sm text-rose-700">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            {mode === 'register' && (
              <>
                <div>
                  <label className="block text-xs font-semibold uppercase tracking-wide text-slate-600 mb-1.5">
                    Full Name
                  </label>
                  <div className="relative">
                    <User className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
                    <input
                      type="text"
                      required
                      minLength={2}
                      value={name}
                      onChange={(e) => setName(e.target.value)}
                      placeholder="FULL NAME"
                      className="w-full rounded-xl border border-slate-300 bg-white py-2 pl-9 pr-3 text-sm text-slate-900 focus:border-[#800020] focus:outline-none focus:ring-2 focus:ring-[#800020]/15"
                    />
                  </div>
                </div>

                <div>
                  <label className="block text-xs font-semibold uppercase tracking-wide text-slate-600 mb-1.5">
                    Account Role
                  </label>
                  <div className="grid grid-cols-2 gap-2.5">
                    <button
                      type="button"
                      onClick={() => {
                        setRole('teacher');
                        setError('');
                      }}
                      className={`flex items-center justify-center gap-2 rounded-xl border px-3 py-2.5 text-sm font-medium transition ${
                        role === 'teacher'
                          ? 'border-[#800020] bg-[#fbf0f2] text-[#800020]'
                          : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                      }`}
                    >
                      <UserCheck className="h-4 w-4" />
                      Teacher
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setRole('student');
                        setTeacherUniqueId('');
                        setError('');
                      }}
                      className={`flex items-center justify-center gap-2 rounded-xl border px-3 py-2.5 text-sm font-medium transition ${
                        role === 'student'
                          ? 'border-[#800020] bg-[#fbf0f2] text-[#800020]'
                          : 'border-slate-200 bg-white text-slate-600 hover:bg-slate-50'
                      }`}
                    >
                      <GraduationCap className="h-4 w-4" />
                      Student
                    </button>
                  </div>
                </div>

                {role === 'teacher' && (
                  <div>
                    <label className="block text-xs font-semibold uppercase tracking-wide text-slate-600 mb-1.5">
                      Teacher ID
                    </label>
                    <div className="relative">
                      <KeyRound className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
                      <input
                        type="text"
                        required
                        minLength={4}
                        maxLength={64}
                        value={teacherUniqueId}
                        onChange={(e) => setTeacherUniqueId(e.target.value.toUpperCase())}
                        placeholder="Unique ID"
                        className="w-full rounded-xl border border-slate-300 bg-white py-2 pl-9 pr-3 font-mono text-sm uppercase placeholder:font-sans placeholder:normal-case text-slate-900 focus:border-[#800020] focus:outline-none focus:ring-2 focus:ring-[#800020]/15"
                      />
                    </div>
                    <p className="mt-1 text-[11px] text-slate-500">
                      Enter your authorized Teacher ID.
                    </p>
                  </div>
                )}
              </>
            )}

            <div>
              <label className="block text-xs font-semibold uppercase tracking-wide text-slate-600 mb-1.5">
                Email Address
              </label>
              <div className="relative">
                <Mail className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="Enter your email address"
                  className="w-full rounded-xl border border-slate-300 bg-white py-2 pl-9 pr-3 text-sm text-slate-900 focus:border-[#800020] focus:outline-none focus:ring-2 focus:ring-[#800020]/15"
                />
              </div>
            </div>

            <div>
              <label className="block text-xs font-semibold uppercase tracking-wide text-slate-600 mb-1.5">
                Password
              </label>
              <div className="relative">
                <Lock className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-slate-400" />
                <input
                  type="password"
                  required
                  minLength={mode === 'register' ? 6 : undefined}
                  maxLength={72}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter your password"
                  className="w-full rounded-xl border border-slate-300 bg-white py-2 pl-9 pr-3 text-sm text-slate-900 focus:border-[#800020] focus:outline-none focus:ring-2 focus:ring-[#800020]/15"
                />
              </div>
            </div>

            <button
              type="submit"
              disabled={loading}
              className="w-full rounded-xl bg-[#800020] py-2.5 text-sm font-semibold text-white shadow-sm transition hover:bg-[#66001a] disabled:cursor-not-allowed disabled:opacity-60"
            >
              {loading
                ? 'Please wait...'
                : mode === 'login'
                ? 'Sign In to Portal'
                : 'Create Account & Sign In'}
            </button>
          </form>
        </div>
      </div>
    </div>
  );
}
