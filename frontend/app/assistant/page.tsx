"use client";

import React, { Suspense, useState } from "react";
import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { useMutation } from "@tanstack/react-query";
import { Bot, Check, Copy, Loader2, Send, Trash2, User, Wrench } from "lucide-react";
import { apiFetch } from "@/lib/api";
import { LoadingCard, PageHeader } from "@/components/ui-primitives";

interface ChatResponse {
  answer: string;
  llm_mode: string;
  is_live_llm: boolean;
  referenced_transactions: string[];
  tools_invoked: { tool: string; status: string; target?: string; hits?: number }[];
  citations: {
    doc_id: string;
    document_name: string;
    heading: string;
    score: number;
  }[];
  latency_ms: number;
}

interface ChatMessage {
  role: "user" | "assistant";
  content: string;
  meta?: Omit<ChatResponse, "answer">;
}

const WELCOME_MSG: ChatMessage = {
  role: "assistant",
  content:
    "Welcome to the FinGuard AI Investigation Assistant. Every answer calls real backend tools (SQLAlchemy lookup, ML model + SHAP, NetworkX graph, and ChromaDB/RAG policies). Ask about a specific transaction ID (e.g. TXN-112041), compare suspicious activity, or query investigation guidelines.",
};

function renderWithTxnLinks(text: string) {
  const parts = text.split(/(TXN-\d+)/gi);
  return parts.map((part, i) =>
    /^TXN-\d+$/i.test(part) ? (
      <Link
        key={i}
        href={`/transactions/${part.toUpperCase()}`}
        className="font-mono font-semibold text-accent underline decoration-accent/40 hover:decoration-accent"
      >
        {part.toUpperCase()}
      </Link>
    ) : (
      <React.Fragment key={i}>{part}</React.Fragment>
    )
  );
}

function AssistantInner() {
  const sp = useSearchParams();
  const [focusTx, setFocusTx] = useState(sp.get("tx") || "");
  const [input, setInput] = useState("");
  const [copiedIdx, setCopiedIdx] = useState<number | null>(null);
  const [messages, setMessages] = useState<ChatMessage[]>([WELCOME_MSG]);

  const chatMutation = useMutation({
    mutationFn: (msg: string) =>
      apiFetch<ChatResponse>("/api/agent/chat", {
        method: "POST",
        body: JSON.stringify({
          message: msg,
          focus_transaction_id: focusTx.trim() || null,
        }),
      }),
    onSuccess: (res) => {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.answer,
          meta: {
            llm_mode: res.llm_mode,
            is_live_llm: res.is_live_llm,
            referenced_transactions: res.referenced_transactions,
            tools_invoked: res.tools_invoked,
            citations: res.citations,
            latency_ms: res.latency_ms,
          },
        },
      ]);
    },
    onError: (err) => {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          content: `Error reaching backend tool service: ${(err as Error).message}`,
        },
      ]);
    },
  });

  const sendMessage = (text?: string) => {
    const msg = (text ?? input).trim();
    if (!msg || chatMutation.isPending) return;
    setMessages((prev) => [...prev, { role: "user", content: msg }]);
    setInput("");
    chatMutation.mutate(msg);
  };

  const copyMessage = (text: string, idx: number) => {
    navigator.clipboard?.writeText(text);
    setCopiedIdx(idx);
    setTimeout(() => setCopiedIdx(null), 1500);
  };

  const STARTERS = [
    focusTx ? `Why was transaction ${focusTx} flagged?` : "Compare top suspicious transactions",
    focusTx ? `Find related accounts and graph links for ${focusTx}` : "Explain the escalation SOP policy",
    "How does FinGuard interpret SHAP values responsibly?",
    "What defines a mule chain layering typology?",
  ];

  return (
    <div className="space-y-5">
      <PageHeader
        eyebrow="Tool-Grounded Copilot"
        title="AI Investigation Assistant"
        subtitle="Answers strictly from real backend tools and retrieved policy passages — refuses to invent records, scores, or citations."
        actions={
          <>
            <div className="flex items-center gap-2">
              <label className="text-xs text-muted">Focus TXN:</label>
              <input
                type="text"
                value={focusTx}
                onChange={(e) => setFocusTx(e.target.value.toUpperCase())}
                placeholder="TXN-..."
                className="fg-input w-36 py-1.5 font-mono text-xs"
              />
            </div>
            <button
              onClick={() => setMessages([WELCOME_MSG])}
              className="fg-btn-secondary py-1.5 text-xs"
            >
              <Trash2 className="h-3.5 w-3.5" /> Clear
            </button>
          </>
        }
      />

      <div className="fg-card flex flex-col h-[70vh] overflow-hidden">
        <div className="flex flex-wrap gap-2 border-b border-borderline bg-elevated/50 px-4 py-3">
          {STARTERS.map((prompt) => (
            <button
              key={prompt}
              onClick={() => sendMessage(prompt)}
              className="rounded-full border border-borderline bg-surface px-3 py-1 text-xs text-muted transition hover:border-accent/50 hover:text-accent"
            >
              {prompt}
            </button>
          ))}
        </div>

        <div className="flex-1 overflow-y-auto p-5 space-y-4">
          {messages.map((m, idx) => (
            <div
              key={idx}
              className={`flex gap-3 ${m.role === "user" ? "justify-end" : "justify-start"}`}
            >
              {m.role === "assistant" && (
                <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-accent/15 text-accent">
                  <Bot className="h-4 w-4" />
                </div>
              )}
              <div
                className={`group relative max-w-3xl rounded-xl px-4 py-3 text-sm leading-relaxed ${
                  m.role === "user"
                    ? "bg-accent text-white"
                    : "border border-borderline bg-elevated/70 text-ink"
                }`}
              >
                {m.role === "assistant" && (
                  <button
                    onClick={() => copyMessage(m.content, idx)}
                    className="absolute right-2 top-2 rounded-md border border-borderline bg-surface p-1 text-muted opacity-0 transition hover:text-ink group-hover:opacity-100"
                    title="Copy response"
                    aria-label="Copy response"
                  >
                    {copiedIdx === idx ? (
                      <Check className="h-3.5 w-3.5 text-emerald-500" />
                    ) : (
                      <Copy className="h-3.5 w-3.5" />
                    )}
                  </button>
                )}
                <div className="whitespace-pre-wrap pr-6">
                  {m.role === "assistant" ? renderWithTxnLinks(m.content) : m.content}
                </div>
                {m.meta && (
                  <div className="mt-3 border-t border-borderline/70 pt-2 space-y-1.5 text-[11px] text-muted">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="inline-flex items-center gap-1 rounded bg-surface px-2 py-0.5 font-mono">
                        <Wrench className="h-3 w-3" /> {m.meta.llm_mode}
                      </span>
                      <span className="font-mono">{m.meta.latency_ms} ms</span>
                      {m.meta.tools_invoked.map((t, i) => (
                        <span
                          key={i}
                          className="rounded border border-borderline bg-surface px-1.5 py-0.5 font-mono text-[10px]"
                        >
                          {t.tool}:{t.status}
                        </span>
                      ))}
                    </div>
                    {m.meta.citations.length > 0 && (
                      <div className="flex flex-wrap gap-1.5">
                        {m.meta.citations.map((c, i) => (
                          <span
                            key={i}
                            className="rounded bg-accent/10 px-2 py-0.5 text-[10.5px] text-accent"
                          >
                            {c.doc_id}: {c.document_name} ({c.score.toFixed(2)})
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
              {m.role === "user" && (
                <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg bg-elevated text-ink">
                  <User className="h-4 w-4" />
                </div>
              )}
            </div>
          ))}
          {chatMutation.isPending && (
            <div className="flex items-center gap-2 text-xs text-muted">
              <Loader2 className="h-4 w-4 animate-spin text-accent" />
              Invoking backend tools and synthesizing grounded evidence…
            </div>
          )}
        </div>

        <form
          onSubmit={(e) => {
            e.preventDefault();
            sendMessage();
          }}
          className="flex items-center gap-2 border-t border-borderline bg-surface p-3"
        >
          <input
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask why a transaction was flagged, find related accounts, or query investigation policies…"
            className="fg-input flex-1"
          />
          <button
            type="submit"
            disabled={!input.trim() || chatMutation.isPending}
            className="fg-btn-primary"
          >
            <Send className="h-4 w-4" /> Send
          </button>
        </form>
      </div>
    </div>
  );
}

export default function AssistantPage() {
  return (
    <Suspense fallback={<LoadingCard lines={8} />}>
      <AssistantInner />
    </Suspense>
  );
}
