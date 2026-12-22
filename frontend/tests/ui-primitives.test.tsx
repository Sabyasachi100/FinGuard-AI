import React from "react";
import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { KpiCard, RiskBadge, StatusBadge } from "@/components/ui-primitives";
import { formatCurrency, formatPct } from "@/lib/api";

describe("FinGuard AI UI primitives", () => {
  it("renders KpiCard with live formatted value and hint", () => {
    render(
      <KpiCard label="PR-AUC" value="0.9142" hint="Held-out chronological test" tone="accent" />
    );
    expect(screen.getByText("PR-AUC")).toBeTruthy();
    expect(screen.getByText("0.9142")).toBeTruthy();
    expect(screen.getByText("Held-out chronological test")).toBeTruthy();
  });

  it("renders RiskBadge and StatusBadge labels cleanly", () => {
    render(
      <div>
        <RiskBadge level="HIGH" />
        <StatusBadge status="Escalated" />
        <StatusBadge status="NONE" />
      </div>
    );
    expect(screen.getByText("HIGH")).toBeTruthy();
    expect(screen.getByText("Escalated")).toBeTruthy();
    expect(screen.getByText("Unreviewed")).toBeTruthy();
  });

  it("formats currency and percentages safely including nulls", () => {
    expect(formatCurrency(12500)).toBe("$12,500");
    expect(formatCurrency(null)).toBe("—");
    expect(formatPct(0.8421)).toBe("84.2%");
    expect(formatPct(undefined)).toBe("—");
  });
});
