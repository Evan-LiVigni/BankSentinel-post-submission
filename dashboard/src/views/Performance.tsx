// Model performance: out-of-sample accuracy, overfitting check, benchmarks, calibration of bands, feature importance.
import { useState } from "react";
import { Table, Tabs } from "@heroui/react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, type Band, type Row } from "../api";
import { BANDS, bandColor, months, pct } from "../format";
import { BandChip, ErrorNote, Kpi, LoadingGrid, PageHeader, Panel, chart } from "../components/ui";
import { useAsync } from "../useAsync";

const MODEL_LABEL: Record<string, string> = {
  XGBoost: "XGBoost",
  Logistic: "Logistic regression",
  RandomForest: "Random forest",
  Benchmark_CAMEL_lite: "CAMEL-lite (3 ratios)",
  Benchmark_TexasRatio: "Texas ratio",
};
const SPLITS = [
  { key: "train_in_sample", label: "Train 2000–10 (in-sample)", color: "var(--muted)" },
  { key: "validation_2011_2014", label: "Validation 2011–14", color: "var(--accent)" },
  { key: "test_2015_2025", label: "Test 2015–25 (locked)", color: "var(--success)" },
];
const GROUP_COLORS = ["var(--accent)", "var(--success)", "var(--warning)", "var(--danger)", "var(--muted)"];

const n = (r: Row | undefined, k: string) => Number(r?.[k] ?? NaN);

export default function Performance() {
  const { data: p, error } = useAsync("performance", api.performance);
  const [metric, setMetric] = useState<"ROC_AUC" | "PR_AUC">("ROC_AUC");
  if (error) return <ErrorNote message={error} />;

  const header = (
    <PageHeader
      title="Model performance"
      subtitle="Every number here is out of sample unless labelled in-sample. Models were tuned on 2011–2014 and the configuration was locked before the 2015–2025 test years were scored."
    />
  );
  if (!p) return (<>{header}<LoadingGrid /></>);

  const models = ["XGBoost", "Logistic", "RandomForest", "Benchmark_CAMEL_lite"];
  const overfit = models.map((m) => ({
    model: MODEL_LABEL[m],
    ...Object.fromEntries(SPLITS.map((s) => [s.key, n(p.splits.find((r) => r.model === m && r.split === s.key), metric)])),
  }));
  const xgbTrain = p.splits.find((r) => r.model === "XGBoost" && r.split === "train_in_sample");
  const xgbVal = p.splits.find((r) => r.model === "XGBoost" && r.split === "validation_2011_2014");
  const xgbTest = p.test.find((r) => r.model === "XGBoost");
  const v2Test = p.v2_vs_v1.find((r) => r.split === "test" && String(r.model).startsWith("XGBoost_v2"));

  const years = [...new Set(p.by_year.map((r) => Number(r.year)))].sort();
  const byYear = years.map((y) => {
    const row: Record<string, number> = { year: y };
    for (const m of ["XGBoost", "Benchmark_CAMEL_lite"]) {
      const r = p.by_year.find((x) => x.model === m && Number(x.year) === y);
      row[m] = 100 * n(r, "recall_top2pct");
      row.positives = n(r, "positives");
    }
    return row;
  });

  const groups = p.importance_groups.slice(0, 8);

  return (
    <>
      {header}
      <div className="space-y-6">
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <Kpi icon="chart-line" label="Test ROC-AUC (v1 locked)" value={n(xgbTest, "ROC_AUC").toFixed(3)} hint={`95% CI ${xgbTest?.ROC_AUC_CI}`} tone="success" />
          <Kpi icon="chart-area-stacked" label="Test PR-AUC (v1 locked)" value={n(xgbTest, "PR_AUC").toFixed(3)} hint={`${(n(xgbTest, "PR_AUC") / (n(xgbTest, "base_rate_pct") / 100)).toFixed(0)}× the 0.06% base rate`} />
          <Kpi icon="shield-check" label="Failed banks in top 2%" value={`${Math.round(n(xgbTest, "banks_caught_top2pct") * 39)} of 39`} hint={`Version 2: ${Math.round(n(v2Test, "banks_caught_top2pct") * 39)} of 39`} tone="success" />
          <Kpi icon="clock" label="Median warning lead" value={months(n(xgbTest, "median_lead_days_top2pct"))} hint="First quarter in the top 2% to failure" />
        </div>

        <Panel
          title="Is the model overfitted?"
          description="Same metric on the years the model learned from (in-sample) and on years it never saw. Gaps measure how much the fit fails to carry forward."
          action={
            <Tabs selectedKey={metric} onSelectionChange={(k) => setMetric(k as "ROC_AUC" | "PR_AUC")}>
              <Tabs.ListContainer>
                <Tabs.List aria-label="Metric">
                  <Tabs.Tab id="ROC_AUC">ROC-AUC<Tabs.Indicator /></Tabs.Tab>
                  <Tabs.Tab id="PR_AUC">PR-AUC<Tabs.Indicator /></Tabs.Tab>
                </Tabs.List>
              </Tabs.ListContainer>
            </Tabs>
          }
        >
          <div className="h-72">
            <ResponsiveContainer>
              <BarChart data={overfit} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                <CartesianGrid vertical={false} {...chart.grid} />
                <XAxis dataKey="model" {...chart.axis} />
                <YAxis {...chart.axis} domain={metric === "ROC_AUC" ? [0.8, 1] : [0, 1]} width={40} />
                <Tooltip {...chart.tooltip} formatter={(v, name) => [Number(v).toFixed(3), SPLITS.find((s) => s.key === name)?.label]} />
                <Legend formatter={(v) => SPLITS.find((s) => s.key === v)?.label} wrapperStyle={{ fontSize: 12 }} />
                {SPLITS.map((s) => (
                  <Bar key={s.key} dataKey={s.key} fill={s.color} radius={[6, 6, 0, 0]} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-4 grid gap-4 text-sm text-muted md:grid-cols-2">
            <p>
              <span className="font-medium text-foreground">Ranking holds up.</span> XGBoost's ROC-AUC goes from{" "}
              {n(xgbTrain, "ROC_AUC").toFixed(3)} in-sample to {n(xgbVal, "ROC_AUC").toFixed(3)} on validation and{" "}
              {n(xgbTest, "ROC_AUC").toFixed(3)} on the locked test, so the model still ranks failing banks near the top in years it never
              saw. The simple logistic model and the 3-ratio CAMEL-lite benchmark land close behind on test.
            </p>
            <p>
              <span className="font-medium text-foreground">PR-AUC drops, and we say so.</span> In-sample PR-AUC (
              {n(xgbTrain, "PR_AUC").toFixed(2)}) is far above validation ({n(xgbVal, "PR_AUC").toFixed(2)}) and test (
              {n(xgbTest, "PR_AUC").toFixed(2)}): the trees memorise part of the 2000–2010 crisis. Part of the drop is also the base rate,
              which falls from {pct(n(xgbTrain, "base_rate_pct") / 100, 2)} to {pct(n(xgbTest, "base_rate_pct") / 100, 2)}. That is why
              every decision in the app rests on out-of-sample numbers only.
            </p>
          </div>
        </Panel>

        <div className="grid gap-6 lg:grid-cols-2">
          <Panel title="Locked test, 2015–2025: model vs. benchmarks" description="220,753 bank-quarters, 39 failed banks. Confidence intervals from 500 bootstrap draws by bank.">
            <Table>
              <Table.ScrollContainer>
                <Table.Content aria-label="Test metrics by model">
                  <Table.Header>
                    <Table.Column isRowHeader>Model</Table.Column>
                    <Table.Column className="text-right">ROC-AUC</Table.Column>
                    <Table.Column className="text-right">PR-AUC</Table.Column>
                    <Table.Column className="text-right">Banks in top 2%</Table.Column>
                  </Table.Header>
                  <Table.Body>
                    {p.test.map((r) => (
                      <Table.Row key={String(r.model)}>
                        <Table.Cell className={r.model === "XGBoost" ? "font-medium" : ""}>{MODEL_LABEL[String(r.model)] ?? r.model}</Table.Cell>
                        <Table.Cell className="tabular text-right">{n(r, "ROC_AUC").toFixed(3)}</Table.Cell>
                        <Table.Cell className="tabular text-right">
                          {n(r, "PR_AUC").toFixed(3)}
                          <span className="block text-xs text-muted">{r.PR_AUC_CI}</span>
                        </Table.Cell>
                        <Table.Cell className="tabular text-right">{Math.round(n(r, "banks_caught_top2pct") * 39)} / 39</Table.Cell>
                      </Table.Row>
                    ))}
                  </Table.Body>
                </Table.Content>
              </Table.ScrollContainer>
            </Table>
            <p className="mt-3 text-xs text-muted">
              XGBoost beats CAMEL-lite on PR-AUC by {n(xgbTest, "PR_AUC_minus_CAMEL_lite").toFixed(3)} (CI {xgbTest?.PR_AUC_minus_CAMEL_lite_CI}); the
              gap is not statistically significant. The Texas ratio alone is clearly worse.
            </p>
          </Panel>

          <Panel title="Recall in the top 2%, by year" description="Share of failure quarters that ranked among the riskiest 2% of banks. 2008–10 is an extra early check.">
            <div className="h-72">
              <ResponsiveContainer>
                <LineChart data={byYear} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                  <CartesianGrid vertical={false} {...chart.grid} />
                  <XAxis dataKey="year" {...chart.axis} />
                  <YAxis {...chart.axis} domain={[0, 100]} tickFormatter={(v) => `${v}%`} width={44} />
                  <Tooltip
                    {...chart.tooltip}
                    formatter={(v, name) => [`${Number(v).toFixed(0)}%`, MODEL_LABEL[String(name)]]}
                    labelFormatter={(y) => {
                      const r = byYear.find((x) => x.year === y);
                      return `${y} · ${r?.positives} failure quarters`;
                    }}
                  />
                  <Legend formatter={(v) => MODEL_LABEL[v]} wrapperStyle={{ fontSize: 12 }} />
                  <Line dataKey="XGBoost" stroke="var(--accent)" strokeWidth={2} dot={{ r: 3 }} />
                  <Line dataKey="Benchmark_CAMEL_lite" stroke="var(--muted)" strokeWidth={2} strokeDasharray="4 4" dot={{ r: 3 }} />
                </LineChart>
              </ResponsiveContainer>
            </div>
            <p className="mt-3 text-xs text-muted">Years with few failures (2017, 2021, 2022) swing widely: 2 to 15 failure quarters each.</p>
          </Panel>
        </div>

        <div className="grid gap-6 lg:grid-cols-2">
          <Panel title="Risk bands on the test years" description="Cutoffs fixed on validation. Version 2 walk-forward predictions, 2015–2025.">
            <Table>
              <Table.ScrollContainer>
                <Table.Content aria-label="Risk band outcomes">
                  <Table.Header>
                    <Table.Column isRowHeader>Band</Table.Column>
                    <Table.Column className="text-right">Share of banks</Table.Column>
                    <Table.Column className="text-right">Failed within 12m</Table.Column>
                    <Table.Column className="text-right">Failed banks</Table.Column>
                  </Table.Header>
                  <Table.Body>
                    {BANDS.map((b) => {
                      const r = p.risk_bands.find((x) => x.band === b);
                      return (
                        <Table.Row key={b}>
                          <Table.Cell><BandChip band={b as Band} /></Table.Cell>
                          <Table.Cell className="tabular text-right">{n(r, "share_of_bank_quarters_pct").toFixed(2)}%</Table.Cell>
                          <Table.Cell className="tabular text-right font-medium" style={{ color: bandColor[b] }}>
                            {n(r, "failure_rate_pct").toFixed(n(r, "failure_rate_pct") < 1 ? 3 : 1)}%
                          </Table.Cell>
                          <Table.Cell className="tabular text-right">{n(r, "failing_banks")}</Table.Cell>
                        </Table.Row>
                      );
                    })}
                  </Table.Body>
                </Table.Content>
              </Table.ScrollContainer>
            </Table>
          </Panel>

          <Panel title="What the model relies on" description="Mean absolute SHAP value on the test years, grouped by risk area.">
            <div className="h-64">
              <ResponsiveContainer>
                <BarChart data={groups} layout="vertical" margin={{ left: 8, right: 16 }}>
                  <CartesianGrid horizontal={false} {...chart.grid} />
                  <XAxis type="number" {...chart.axis} />
                  <YAxis type="category" dataKey="group" width={150} {...chart.axis} tick={{ fontSize: 12, fill: "var(--foreground)" }} />
                  <Tooltip {...chart.tooltip} formatter={(v) => [Number(v).toFixed(2), "Mean |SHAP|"]} />
                  <Bar dataKey="mean_abs" radius={4} barSize={16}>
                    {groups.map((g, i) => (
                      <Cell key={g.group} fill={GROUP_COLORS[i % GROUP_COLORS.length]} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            <p className="mt-2 text-xs text-muted">
              Top single features: {p.importance.slice(0, 5).map((f) => f.label).join("; ")}.
            </p>
          </Panel>
        </div>

        <Panel
          title="Version 2 vs. the locked version 1"
          description="Version 2 (the app's model) adds 8 call-report features, each with a stated reason. Its test score was computed after the lock, so treat it as a sensitivity check."
        >
          <Table>
            <Table.ScrollContainer>
              <Table.Content aria-label="Version comparison">
                <Table.Header>
                  <Table.Column isRowHeader>Split</Table.Column>
                  <Table.Column>Model</Table.Column>
                  <Table.Column className="text-right">ROC-AUC</Table.Column>
                  <Table.Column className="text-right">PR-AUC</Table.Column>
                  <Table.Column className="text-right">PR-AUC gain vs v1 (95% CI)</Table.Column>
                </Table.Header>
                <Table.Body>
                  {p.v2_vs_v1.map((r, i) => (
                    <Table.Row key={i}>
                      <Table.Cell>{{ validation: "Validation 2011–14", test: "Test 2015–25", early_2008_2010: "Early check 2008–10" }[String(r.split)] ?? r.split}</Table.Cell>
                      <Table.Cell>{String(r.model).replace("XGBoost_", "").replace("_locked", " (locked)")}</Table.Cell>
                      <Table.Cell className="tabular text-right">{n(r, "ROC_AUC").toFixed(3)}</Table.Cell>
                      <Table.Cell className="tabular text-right">{n(r, "PR_AUC").toFixed(3)}</Table.Cell>
                      <Table.Cell className="tabular text-right text-muted">
                        {r.vs_v1_PR_AUC_diff == null ? "—" : `${n(r, "vs_v1_PR_AUC_diff") > 0 ? "+" : ""}${n(r, "vs_v1_PR_AUC_diff").toFixed(3)} ${r.vs_v1_PR_AUC_diff_CI}`}
                      </Table.Cell>
                    </Table.Row>
                  ))}
                </Table.Body>
              </Table.Content>
            </Table.ScrollContainer>
          </Table>
        </Panel>
      </div>
    </>
  );
}
