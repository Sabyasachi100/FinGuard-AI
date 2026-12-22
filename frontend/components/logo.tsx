import React from "react";

export function FinGuardLogo({ compact = false }: { compact?: boolean }) {
  return (
    <div className="flex items-center gap-2.5 select-none">
      <div className="relative flex h-9 w-9 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-blue-600 to-blue-800 shadow-sm ring-1 ring-blue-400/30">
        <svg
          width="22"
          height="22"
          viewBox="0 0 24 24"
          fill="none"
          aria-hidden="true"
        >
          <path
            d="M12 2.5L4.5 5.6V11.6C4.5 16.4 7.7 20.4 12 21.8C16.3 20.4 19.5 16.4 19.5 11.6V5.6L12 2.5Z"
            stroke="#E0F2FE"
            strokeWidth="1.7"
            strokeLinejoin="round"
          />
          <circle cx="12" cy="10.2" r="2" fill="#60A5FA" />
          <circle cx="8.6" cy="14.4" r="1.4" fill="#E0F2FE" />
          <circle cx="15.4" cy="14.4" r="1.4" fill="#E0F2FE" />
          <path
            d="M10.8 11.7L9.5 13.3M13.2 11.7L14.5 13.3M10 14.4H14"
            stroke="#BAE6FD"
            strokeWidth="1.3"
            strokeLinecap="round"
          />
        </svg>
      </div>
      {!compact && (
        <div className="leading-tight">
          <div className="flex items-center gap-1.5 text-[15px] font-semibold tracking-tight text-ink">
            <span>FinGuard</span>
            <span className="rounded bg-accent/15 px-1.5 py-0.5 text-[10px] font-bold tracking-wider text-accent">
              AI
            </span>
          </div>
          <p className="text-[10.5px] font-medium tracking-wide text-muted">
            Risk Intelligence
          </p>
        </div>
      )}
    </div>
  );
}
