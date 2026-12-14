import React from 'react';
import { BookOpenCheck, FileSearch, LayoutDashboard, LogOut, UserCircle2 } from 'lucide-react';

export default function Navbar({ user, activeMode, onSwitchMode, onLogout }) {
  return (
    <header className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur">
      <div className="flex w-full items-center justify-between px-4 py-3 sm:px-6 lg:px-8">
        <div className="flex items-center gap-3">
          <div className="flex h-11 w-11 items-center justify-center rounded-xl bg-[#800020] text-white shadow-sm">
            <BookOpenCheck className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-base font-bold tracking-tight text-slate-900 sm:text-lg">
              AI Answer Sheet Evaluator
            </h1>
            <p className="text-xs text-slate-500">
              Automated Answer Sheet Grading &amp; Rubric Evaluation
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 sm:gap-3">
          {user && user.role === 'student' && (
            <nav className="flex items-center rounded-lg border border-slate-200 bg-slate-50 p-1">
              <button
                type="button"
                onClick={() => onSwitchMode('portal')}
                className="flex items-center gap-1.5 rounded-md bg-white px-3 py-1.5 text-[13px] font-medium text-[#800020] shadow-sm"
              >
                <LayoutDashboard className="h-4 w-4" />
                Student Dashboard
              </button>
            </nav>
          )}

          {user && user.role === 'teacher' && (
            <nav className="flex items-center rounded-lg border border-slate-200 bg-slate-50 p-1">
              <button
                type="button"
                onClick={() => onSwitchMode('portal')}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-[13px] font-medium transition ${
                  activeMode === 'portal'
                    ? 'bg-white text-[#800020] shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <LayoutDashboard className="h-4 w-4" />
                Teacher Portal
              </button>
              <button
                type="button"
                onClick={() => onSwitchMode('phase1')}
                className={`flex items-center gap-1.5 rounded-md px-3 py-1.5 text-[13px] font-medium transition ${
                  activeMode === 'phase1'
                    ? 'bg-white text-[#800020] shadow-sm'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                <FileSearch className="h-4 w-4" />
                Quick Extractor
              </button>
            </nav>
          )}

          {user && (
            <div className="flex items-center gap-2 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5">
              <UserCircle2 className="h-4 w-4 text-[#800020]" />
              <div className="hidden text-left sm:block">
                <p className="text-[13px] font-semibold leading-none text-slate-800">{user.name}</p>
                <p className="mt-0.5 text-[11px] uppercase tracking-wider text-slate-500">
                  {user.role}
                  {user.role === 'teacher' && user.teacher_unique_id ? ` • ${user.teacher_unique_id}` : ''}
                </p>
              </div>
              <button
                type="button"
                onClick={onLogout}
                title="Sign out"
                className="ml-1 rounded-md p-1 text-slate-500 transition hover:bg-rose-50 hover:text-rose-700"
              >
                <LogOut className="h-4 w-4" />
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  );
}
