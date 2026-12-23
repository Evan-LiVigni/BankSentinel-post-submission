// Backtest: what BankSentinel would have said, at the time, about every bank that failed 2015–2025.
import { useMemo, useState } from "react";
import { Chip, Table, Tabs } from "@heroui/react";
import { Icon } from "@iconify/react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { months } from "../format";
import { ErrorNote, Kpi, LoadingGrid, PageHeader, Panel, chart } from "../components/ui";
import { useAsync } from "../useAsync";

type Filter = "all" | "flagged" | "missed";

export default function Backtest() {
  const { data: m, error } = useAsync("model", api.model);
  const [filter, setFilter] = useState<Filter>("all");
  const cases = useMemo(
    () => (m?.cases ?? []).filter((c) => (filter === "all" ? true : filter === "flagged" ? c.flagged_top2pct : !c.flagged_top2pct)),
    [m, filter],
  );
  if (error) return <ErrorNote message={error} />;

  const header = (
    <PageHeader
      title="Backtest: banks that failed, 2015–2025"
      subtitle="Each row is a bank that failed in the test period. Ranks come from a model trained only on earlier years, so they show what BankSentinel would have said at the time."
    />
  );
  if (!m) return (<>{header}<LoadingGrid /></>);

  const all = m.cases;
  const flagged = all.filter((c) => c.flagged_top2pct);
  const lead = flagged.map((c) => c.lead_days_first_top2pct ?? 0).sort((a, b) => a - b);
  const median = lead.length ? lead[Math.floor(lead.length / 2)] : null;
  const leadData = flagged
    .map((c) => ({ name: c.NAME, months: Math.round((c.lead_days_first_top2pct ?? 0) / 30.4), date: c.fail_date }))
    .sort((a, b) => a.date.localeCompare(b.date));
  // One axis tick per year (the first failure in that year), skipped when it would crowd the previous label.
  const yearTicks: string[] = [];
  let lastTick = -99;
  leadData.forEach((d, i) => {
    const newYear = i === 0 || d.date.slice(0, 4) !== leadData[i - 1].date.slice(0, 4);
    if (newYear && i - lastTick >= 3) {
      yearTicks.push(d.date);
      lastTick = i;
    }
  });

  return (
    <>
      {header}
      <div className="space-y-6">
        <div className="grid gap-4 sm:grid-cols-3">
          <Kpi icon="shield-check" tone="success" label="Flagged in the riskiest 2%" value={`${flagged.length} of ${all.length}`} hint="Before the failure date" />
          <Kpi icon="clock" label="Median warning lead" value={months(median)} hint="From first flag to failure" />
          <Kpi icon="triangle-exclamation" tone="warning" label="Missed" value={all.length - flagged.length} hint="Includes the 2023 runs on SVB, Signature and First Republic" />
        </div>

        <Panel title="Warning lead time for each flagged failure" description="Months between the first quarter a bank entered the riskiest 2% and its failure, in order of failure date.">
          <div className="h-64">
            <ResponsiveContainer>
              <BarChart data={leadData} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                <CartesianGrid vertical={false} {...chart.grid} />
                <XAxis dataKey="date" {...chart.axis} ticks={yearTicks} interval={0} tickFormatter={(d: string) => d.slice(0, 4)} />
                <YAxis {...chart.axis} width={36} tickFormatter={(v) => `${v}m`} />
                <Tooltip {...chart.tooltip} labelFormatter={(_, p) => `${p?.[0]?.payload?.name ?? ""} · failed ${p?.[0]?.payload?.date ?? ""}`} formatter={(v) => [`${v} months`, "Lead time"]} />
                <Bar dataKey="months" radius={[4, 4, 0, 0]}>
                  {leadData.map((d) => (
                    <Cell key={d.name} fill={d.months >= 6 ? "var(--success)" : "var(--warning)"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Panel>

        <Panel
          title="Every failed bank"
          action={
            <Tabs selectedKey={filter} onSelectionChange={(k) => setFilter(k as Filter)}>
              <Tabs.ListContainer>
                <Tabs.List aria-label="Filter failed banks">
                  <Tabs.Tab id="all">All<Tabs.Indicator /></Tabs.Tab>
                  <Tabs.Tab id="flagged">Flagged<Tabs.Indicator /></Tabs.Tab>
                  <Tabs.Tab id="missed">Missed<Tabs.Indicator /></Tabs.Tab>
                </Tabs.List>
              </Tabs.ListContainer>
            </Tabs>
          }
        >
          <Table>
            <Table.ScrollContainer>
              <Table.Content aria-label="Failed banks in the test period">
                <Table.Header>
                  <Table.Column isRowHeader>Bank</Table.Column>
                  <Table.Column>State</Table.Column>
                  <Table.Column>Failed</Table.Column>
                  <Table.Column className="text-right">Best rank before failure</Table.Column>
                  <Table.Column className="text-right">Warning lead</Table.Column>
                  <Table.Column>Result</Table.Column>
                </Table.Header>
                <Table.Body>
                  {cases.map((c) => (
                    <Table.Row key={`${c.NAME}-${c.fail_date}`}>
                      <Table.Cell className="font-medium">{c.NAME}</Table.Cell>
                      <Table.Cell>{c.STALP}</Table.Cell>
                      <Table.Cell className="tabular">{c.fail_date}</Table.Cell>
                      <Table.Cell className="tabular text-right">top {c.best_rank_pct < 1 ? c.best_rank_pct.toFixed(2) : c.best_rank_pct.toFixed(1)}%</Table.Cell>
                      <Table.Cell className="tabular text-right">{months(c.lead_days_first_top2pct)}</Table.Cell>
                      <Table.Cell>
                        <Chip size="sm" variant="soft" color={c.flagged_top2pct ? "success" : "warning"}>
                          <Icon icon={`gravity-ui:${c.flagged_top2pct ? "circle-check" : "circle-xmark"}`} className="size-3.5" />
                          {c.flagged_top2pct ? "Flagged" : "Missed"}
                        </Chip>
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
