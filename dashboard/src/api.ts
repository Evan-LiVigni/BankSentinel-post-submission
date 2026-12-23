// Typed client for the BankSentinel Flask API (app/app.py).
export type Band = "Low" | "Watch" | "High" | "Critical";

export interface SearchHit {
  CERT: number;
  NAME: string;
  CITY?: string;
  STALP?: string;
  ASSET?: number; // thousands of dollars
}

export interface Driver {
  feature: string;
  label: string;
  value: number | null;
  peer_median: number | null;
  effect: "raises risk" | "lowers risk";
  weight: number; // contribution to the log-odds of failure
}

export interface BankScore {
  cert: number;
  name: string;
  city: string;
  state: string;
  website?: string;
  source: "live" | "offline";
  report_quarter: string;
  probability: number;
  band: Band;
  percentile: number;
  drivers: Driver[];
  key_ratios: { feature: string; label: string; value: number | null; peer_median: number | null }[];
  history: Record<string, (number | null)[]> & { quarters: string[] };
  environment_from_older_quarter: boolean;
  assets_thousands: number | null;
}

export interface BacktestCase {
  NAME: string;
  STALP: string;
  fail_date: string;
  best_rank_pct: number;
  flagged_top2pct: boolean;
  lead_days_first_top2pct: number | null;
}

export interface ModelInfo {
  model: string;
  trained_on_quarters: string;
  training_rows: number;
  training_failures: number;
  test_metrics_2015_2025: {
    ROC_AUC: number;
    PR_AUC: number;
    recall_top2pct: number;
    banks_caught_top2pct: number;
    median_lead_days_top2pct: number;
  };
  test_failing_banks: number;
  band_cutoffs: { critical: number; high: number; watch: number };
  latest_quarter_in_bundle: string;
  cases: BacktestCase[];
}

export type Row = Record<string, string | number | null>;

export interface Performance {
  splits: Row[];
  by_year: Row[];
  test: Row[];
  v2_vs_v1: Row[];
  risk_bands: Row[];
  importance_groups: { group: string; mean_abs: number }[];
  importance: { feature: string; label: string; group: string; mean_abs: number }[];
  latest_bands: { band: Band; banks: number; assets_bn: number }[];
}

async function get<T>(url: string): Promise<T> {
  const res = await fetch(url);
  const body = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(body.error ?? `Request failed (${res.status})`);
  return body as T;
}

export const api = {
  model: () => get<ModelInfo>("/api/model"),
  performance: () => get<Performance>("/api/performance"),
  search: (q: string) => get<{ results: SearchHit[]; source: string }>(`/api/search?q=${encodeURIComponent(q)}`),
  bank: (cert: number) => get<BankScore>(`/api/bank/${cert}`),
};
