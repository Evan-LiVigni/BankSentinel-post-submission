// Sweep portfolio: score every partner bank in a cash sweep program and size the uninsured exposure.
import { useEffect, useMemo, useState } from "react";
import { Button, Card, Input, Spinner, Table, Tooltip } from "@heroui/react";
import { Icon } from "@iconify/react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip as ChartTooltip, XAxis, YAxis } from "recharts";
import { api, type BankScore } from "../api";
import { BANDS, INSURED_LIMIT, bandAction, bandColor, prob, usd } from "../format";
import { BandChip, Kpi, PageHeader, Panel, chart } from "../components/ui";
import type { Watchlist, WatchItem } from "../watchlist";
import type { View } from "../App";
import { SAMPLE_PROGRAM } from "../sample";

type Scored = WatchItem & { score?: BankScore; error?: string };

export default function Portfolio({
  watchlist,
  openBank,
  go,
}: {
  watchlist: Watchlist;
  openBank: (c: number) => void;
  go: (v: View) => void;
}) {
  const [scores, setScores] = useState<Record<number, BankScore | string>>({});
  const certs = watchlist.items.map((x) => x.cert).join(",");

  // Score every bank in the program (in parallel) whenever the list changes.
  useEffect(() => {
    const missing = watchlist.items.filter((x) => !(x.cert in scores));
    missing.forEach((x) =>
      api
        .bank(x.cert)
        .then((s) => setScores((m) => ({ ...m, [x.cert]: s })))
        .catch((e: Error) => setScores((m) => ({ ...m, [x.cert]: e.message }))),
    );
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [certs]);

  const rows: Scored[] = useMemo(
    () =>
      watchlist.items
        .map((x) => {
          const s = scores[x.cert];
          return { ...x, score: typeof s === "object" ? s : undefined, error: typeof s === "string" ? s : undefined };
        })
        .sort((a, b) => (b.score?.probability ?? -1) - (a.score?.probability ?? -1)),
    [watchlist.items, scores],
  );

  const total = rows.reduce((s, r) => s + r.balance, 0);
  const uninsured = rows.reduce((s, r) => s + Math.max(0, r.balance - INSURED_LIMIT), 0);
  const atRisk = rows.filter((r) => r.score && (r.score.band === "High" || r.score.band === "Critical"));
  const atRiskUninsured = atRisk.reduce((s, r) => s + Math.max(0, r.balance - INSURED_LIMIT), 0);
  const expected = rows.reduce((s, r) => s + (r.score ? r.score.probability * Math.max(0, r.balance - INSURED_LIMIT) : 0), 0);
  const byBand = BANDS.map((b) => ({
    band: b,
    balance: rows.filter((r) => r.score?.band === b).reduce((s, r) => s + r.balance, 0),
  }));

  if (watchlist.items.length === 0) {
    return (
      <>
        <PageHeader
          title="Sweep portfolio"
          subtitle="Track the partner banks in a cash sweep program and how much client cash sits above the FDIC insurance limit at each."
        />
        <Card className="rounded-2xl">
          <Card.Content className="flex flex-col items-center gap-4 py-16 text-center">
            <span className="flex size-12 items-center justify-center rounded-2xl bg-accent-soft text-accent">
              <Icon icon="gravity-ui:briefcase" className="size-6" />
            </span>
            <div>
              <p className="font-semibold">No partner banks yet</p>
              <p className="mt-1 max-w-md text-sm text-muted">
                Add banks from the lookup page, or load a sample program of real banks across every risk band.
              </p>
            </div>
            <div className="flex gap-2">
              <Button variant="secondary" onPress={() => go("lookup")}>
                <Icon icon="gravity-ui:magnifier" className="size-4" /> Find a bank
              </Button>
              <Button onPress={() => watchlist.replace(SAMPLE_PROGRAM)}>Load sample program</Button>
            </div>
          </Card.Content>
        </Card>
      </>
    );
  }

  return (
    <>
      <PageHeader
        title="Sweep portfolio"
        subtitle="Each partner bank is re-scored live from its latest call report. Edit balances to see how much client cash sits above the $250,000 FDIC limit at risky banks."
        action={
          <div className="flex gap-2">
            <Button variant="tertiary" onPress={() => setScores({})}>
              <Icon icon="gravity-ui:arrow-rotate-right" className="size-4" /> Re-score
            </Button>
            <Button variant="secondary" onPress={() => go("lookup")}>
              <Icon icon="gravity-ui:plus" className="size-4" /> Add bank
            </Button>
          </div>
        }
      />

      <div className="space-y-6">
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <Kpi icon="briefcase" label="Client cash swept" value={usd(total)} hint={`${rows.length} partner banks`} />
          <Kpi icon="shield" label="Above the insured limit" value={usd(uninsured)} hint={`${total ? ((100 * uninsured) / total).toFixed(0) : 0}% of the program`} tone="warning" />
          <Kpi
            icon="triangle-exclamation"
            tone={atRiskUninsured > 0 ? "danger" : "success"}
            label="Uninsured at High or Critical banks"
            value={usd(atRiskUninsured)}
            hint={`${atRisk.length} bank${atRisk.length === 1 ? "" : "s"} to act on`}
          />
          <Kpi
            icon="chart-line"
            label="Probability-weighted uninsured exposure"
            value={usd(expected)}
            hint="Σ P(fail) × uninsured balance, before recoveries"
          />
        </div>

        <div className="grid gap-6 lg:grid-cols-3">
          <Panel className="lg:col-span-2" title="Partner banks" description="Sorted by failure probability. Balances are saved in this browser.">
            <Table>
              <Table.ScrollContainer>
                <Table.Content aria-label="Partner banks in the sweep program">
                  <Table.Header>
                    <Table.Column isRowHeader>Bank</Table.Column>
                    <Table.Column>Band</Table.Column>
                    <Table.Column className="text-right">P(fail, 12m)</Table.Column>
                    <Table.Column className="text-right">Balance</Table.Column>
                    <Table.Column className="text-right">Uninsured</Table.Column>
                    <Table.Column>
                      <span className="sr-only">Actions</span>
                    </Table.Column>
                  </Table.Header>
                  <Table.Body>
                    {rows.map((r) => {
                      const over = Math.max(0, r.balance - INSURED_LIMIT);
                      return (
                        <Table.Row key={r.cert}>
                          <Table.Cell>
                            <button type="button" className="text-left hover:underline" onClick={() => openBank(r.cert)}>
                              <span className="font-medium">{r.name}</span>
                              <span className="block text-xs text-muted">
                                Cert {r.cert}
                                {r.score && ` · ${r.score.state} · ${r.score.report_quarter}`}
                              </span>
                            </button>
                          </Table.Cell>
                          <Table.Cell>
                            {r.score ? (
                              <Tooltip delay={200}>
                                <Tooltip.Trigger>
                                  <BandChip band={r.score.band} />
                                </Tooltip.Trigger>
                                <Tooltip.Content>{bandAction[r.score.band]}</Tooltip.Content>
                              </Tooltip>
                            ) : r.error ? (
                              <span className="text-xs text-danger">{r.error}</span>
                            ) : (
                              <Spinner size="sm" />
                            )}
                          </Table.Cell>
                          <Table.Cell className="tabular text-right">{r.score ? prob(r.score.probability) : "…"}</Table.Cell>
                          <Table.Cell className="text-right">
                            <Input
                              aria-label={`Balance at ${r.name}`}
                              type="number"
                              min={0}
                              step={50000}
                              value={String(r.balance)}
                              onChange={(e) => watchlist.setBalance(r.cert, Math.max(0, Number(e.target.value) || 0))}
                              className="tabular ml-auto w-36 text-right"
                            />
                          </Table.Cell>
                          <Table.Cell className={`tabular text-right ${over > 0 && r.score && r.score.band !== "Low" ? "font-medium text-danger" : ""}`}>
                            {usd(over)}
                          </Table.Cell>
                          <Table.Cell>
                            <Button isIconOnly size="sm" variant="ghost" aria-label={`Remove ${r.name}`} onPress={() => watchlist.remove(r.cert)}>
                              <Icon icon="gravity-ui:trash-bin" className="size-4" />
                            </Button>
                          </Table.Cell>
                        </Table.Row>
                      );
                    })}
                  </Table.Body>
                </Table.Content>
              </Table.ScrollContainer>
            </Table>
          </Panel>

          <div className="space-y-6">
            <Panel title="Cash by risk band" description="Where the program's client cash sits today.">
              <div className="h-52">
                <ResponsiveContainer>
                  <BarChart data={byBand} margin={{ top: 4, right: 4, left: 4, bottom: 0 }}>
                    <CartesianGrid vertical={false} {...chart.grid} />
                    <XAxis dataKey="band" {...chart.axis} />
                    <YAxis {...chart.axis} tickFormatter={(v) => usd(Number(v))} width={64} />
                    <ChartTooltip {...chart.tooltip} formatter={(v) => [usd(Number(v)), "Balance"]} />
                    <Bar dataKey="balance" radius={[8, 8, 0, 0]}>
                      {byBand.map((r) => (
                        <Cell key={r.band} fill={bandColor[r.band]} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Panel>
            <Panel title="Recommended moves">
              {atRisk.length === 0 ? (
                <p className="text-sm text-muted">No partner bank is in the High or Critical band. Keep monitoring quarterly.</p>
              ) : (
                <ul className="space-y-3">
                  {atRisk.map((r) => (
                    <li key={r.cert} className="flex items-start gap-2 text-sm">
                      <Icon icon="gravity-ui:arrow-right-arrow-left" className="mt-0.5 size-4 shrink-0 text-danger" />
                      <span>
                        <span className="font-medium">{r.name}</span>: {r.score!.band === "Critical" ? "move" : "cap"}{" "}
                        <span className="tabular font-medium">{usd(Math.max(0, r.balance - INSURED_LIMIT))}</span> above the insured
                        limit to a Low-band bank.
                      </span>
                    </li>
                  ))}
                </ul>
              )}
              <p className="mt-4 text-xs text-muted">
                Assumes one depositor and one ownership category per bank. Pass-through insurance in a real sweep program applies the
                limit per underlying client.
              </p>
            </Panel>
          </div>
        </div>
      </div>
    </>
  );
}
