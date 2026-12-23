import type { Band } from "./api";

export const BANDS: Band[] = ["Critical", "High", "Watch", "Low"];

export const bandColor: Record<Band, string> = {
  Low: "var(--band-low)",
  Watch: "var(--band-watch)",
  High: "var(--band-high)",
  Critical: "var(--band-critical)",
};

export const bandChip: Record<Band, "success" | "warning" | "danger"> = {
  Low: "success",
  Watch: "warning",
  High: "danger",
  Critical: "danger",
};

export const bandAction: Record<Band, string> = {
  Low: "No action beyond normal monitoring.",
  Watch: "Review at the next quarterly update.",
  High: "Consider capping balances above the insured limit.",
  Critical: "Consider moving balances above the insured limit.",
};

export const prob = (p: number) => `${(100 * p).toFixed(p < 0.01 ? 2 : 1)}%`;
export const pct = (v: number | null | undefined, d = 1) => (v == null ? "n/a" : `${(100 * v).toFixed(d)}%`);
export const num = (v: number | null | undefined, d = 2) => (v == null ? "n/a" : v.toFixed(d));
export const usd = (v: number) =>
  v >= 1e12 ? `$${(v / 1e12).toFixed(1)}T` : v >= 1e9 ? `$${(v / 1e9).toFixed(2)}B` : v >= 1e6 ? `$${(v / 1e6).toFixed(2)}M` : `$${Math.round(v).toLocaleString()}`;
export const assets = (thousands: number | null | undefined) => (thousands == null ? "n/a" : usd(thousands * 1000));
export const months = (days: number | null) =>
  days == null ? "Not flagged" : days < 30 ? "Under 1 month" : `${Math.round(days / 30.4)} months`;

/** Billions of dollars, e.g. 25864 -> "$25.9T". */
export const billions = (bn: number) => usd(bn * 1e9);

/** FDIC standard maximum deposit insurance per depositor, per bank, per ownership category. */
export const INSURED_LIMIT = 250_000;
