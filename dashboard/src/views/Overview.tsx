// Overview: how the US banking system looks to the model this quarter, and how well the model works.
import { Button, Card, Meter } from "@heroui/react";
import { Icon } from "@iconify/react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, type Band } from "../api";
import { BANDS, bandColor, billions, months, pct } from "../format";
import { BandChip, ErrorNote, Kpi, LoadingGrid, PageHeader, Panel, chart } from "../components/ui";
import { useAsync } from "../useAsync";
import type { View } from "../App";

const BAND_RULE: Record<Band, string> = {
  Critical: "Riskiest 0.5% of banks",
  High: "Next 1.5%",
  Watch: "Next 3%",
  Low: "Everything else",
};

export default function Overview({ go }: { go: (v: View) => void; openBank: (c: number) => void }) {
  const model = useAsync("model", api.model);
  const perf = useAsync("performance", api.performance);
  const error = model.error ?? perf.error;
  if (error) return <ErrorNote message={error} />;

  const m = model.data;
  const p = perf.data;
  const latest = p ? BANDS.map((b) => p.latest_bands.find((x) => x.band === b)!).filter(Boolean) : [];
  const totalBanks = latest.reduce((s, x) => s + x.banks, 0);
  const flagged = latest.filter((x) => x.band !== "Low");
  const flaggedBanks = flagged.reduce((s, x) => s + x.banks, 0);
  const flaggedAssets = flagged.reduce((s, x) => s + x.assets_bn, 0);
  const bandRows = p
    ? BANDS.map((b) => {
        const r = p.risk_bands.find((x) => x.band === b)!;
        return { band: b, rate: Number(r.failure_rate_pct), failing: Number(r.failing_banks), share: Number(r.share_of_bank_quarters_pct) };
      })
    : [];

  return (
    <>
      <PageHeader
        title="Partner bank risk, at a glance"
        subtitle={
          <>
            BankSentinel estimates the chance that a US bank fails within 12 months from its latest FDIC call report.
            It is built for wealth managers, broker-dealers and fintechs that sweep client cash into partner banks.
          </>
        }
        action={
          <div className="flex gap-2">
            <Button variant="secondary" onPress={() => go("portfolio")}>
              <Icon icon="gravity-ui:briefcase" className="size-4" /> Review my sweep banks
            </Button>
            <Button onPress={() => go("lookup")}>
              <Icon icon="gravity-ui:magnifier" className="size-4" /> Look up a bank
            </Button>
          </div>
        }
      />

      {!m || !p ? (
        <LoadingGrid />
      ) : (
        <div className="space-y-6">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Kpi
              icon="globe"
              label={`Banks scored, ${m.latest_quarter_in_bundle}`}
              value={totalBanks.toLocaleString()}
              hint="Every active FDIC-insured bank"
            />
            <Kpi
              icon="triangle-exclamation"
              tone="warning"
              label="Banks on watch or worse"
              value={flaggedBanks}
              hint={`${billions(flaggedAssets)} in assets`}
            />
            <Kpi
              icon="shield-check"
              tone="success"
              label="Failed banks flagged in test"
              value={`${Math.round(m.test_metrics_2015_2025.banks_caught_top2pct * m.test_failing_banks)} of ${m.test_failing_banks}`}
              hint="Riskiest 2% of banks, 2015–2025"
            />
            <Kpi
              icon="clock"
              label="Median warning lead time"
              value={months(m.test_metrics_2015_2025.median_lead_days_top2pct)}
              hint={`Test ROC-AUC ${m.test_metrics_2015_2025.ROC_AUC.toFixed(3)}`}
            />
          </div>

          <div className="grid gap-6 lg:grid-cols-5">
            <Panel
              className="lg:col-span-3"
              title="Do the risk bands mean something?"
              description="Share of bank-quarters that failed within 12 months, by band, on the 2015–2025 test years. Log scale."
            >
              <div className="h-72">
                <ResponsiveContainer>
                  <BarChart data={bandRows} margin={{ top: 20, right: 8, left: 0, bottom: 0 }}>
                    <CartesianGrid vertical={false} {...chart.grid} />
                    <XAxis dataKey="band" {...chart.axis} />
                    <YAxis
                      scale="log"
                      domain={[0.01, 100]}
                      ticks={[0.01, 0.1, 1, 10, 100]}
                      tickFormatter={(v) => `${v}%`}
                      {...chart.axis}
                      width={48}
                    />
                    <Tooltip
                      {...chart.tooltip}
                      formatter={(v) => [`${Number(v).toFixed(2)}%`, "Failed within 12 months"]}
                    />
                    <Bar dataKey="rate" radius={[8, 8, 0, 0]} label={{ position: "top", fontSize: 12, fill: "var(--foreground)", formatter: (v: unknown) => `${Number(v).toFixed(Number(v) < 1 ? 2 : 1)}%` }}>
                      {bandRows.map((r) => (
                        <Cell key={r.band} fill={bandColor[r.band]} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <p className="mt-3 text-sm text-muted">
                A Critical bank failed about {Math.round(bandRows[0].rate / bandRows[3].rate).toLocaleString()} times as often as a Low
                bank. Bands were fixed on the 2011–2014 validation years, before the test.
              </p>
            </Panel>

            <Panel className="lg:col-span-2" title={`This quarter, ${m.latest_quarter_in_bundle}`} description="Banks and total assets in each band.">
              <div className="space-y-5">
                {latest.map((x) => (
                  <div key={x.band} className="space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <BandChip band={x.band} />
                        <span className="text-xs text-muted">{BAND_RULE[x.band]}</span>
                      </div>
                      <span className="tabular text-sm font-medium">
                        {x.banks.toLocaleString()} banks · {billions(x.assets_bn)}
                      </span>
                    </div>
                    <Meter
                      aria-label={`${x.band} share of banks`}
                      value={(100 * x.banks) / totalBanks}
                      size="sm"
                      color={x.band === "Low" ? "success" : x.band === "Watch" ? "warning" : "danger"}
                    >
                      <Meter.Track>
                        <Meter.Fill />
                      </Meter.Track>
                    </Meter>
                  </div>
                ))}
              </div>
            </Panel>
          </div>

          <div className="grid gap-6 md:grid-cols-3">
            {[
              {
                icon: "circle-info",
                title: "The pain point",
                body: "Sweep programs spread client cash across partner banks to stay under the $250,000 FDIC limit. When a partner bank fails, access can be delayed and uninsured balances are at risk. Examiner ratings (CAMELS) are confidential, so advisors have to rely on public data.",
              },
              {
                icon: "chart-line",
                title: "The model",
                body: `XGBoost on 66 call-report ratios (capital, problem loans, earnings, funding, unrealized securities losses, loan mix, growth and local stress), trained on ${(m.training_rows / 1000).toFixed(0)}k bank-quarters with ${m.training_failures.toLocaleString()} failure quarters.`,
              },
              {
                icon: "shield-check",
                title: "Honest validation",
                body: `Strictly chronological: train 2000–2010, tune 2011–2014, test 2015–2025 (including SVB, Signature and First Republic). Test PR-AUC ${m.test_metrics_2015_2025.PR_AUC.toFixed(3)} against a 0.06% base rate; ${pct(m.test_metrics_2015_2025.recall_top2pct, 0)} of failure quarters land in the top 2%.`,
              },
            ].map((c) => (
              <Card key={c.title} className="rounded-2xl" variant="secondary">
                <Card.Content className="space-y-2">
                  <Icon icon={`gravity-ui:${c.icon}`} className="size-5 text-accent" />
                  <p className="font-semibold">{c.title}</p>
                  <p className="text-sm leading-relaxed text-muted">{c.body}</p>
                </Card.Content>
              </Card>
            ))}
          </div>
        </div>
      )}
    </>
  );
}
