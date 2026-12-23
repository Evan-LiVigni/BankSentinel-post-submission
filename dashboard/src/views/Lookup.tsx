// Bank lookup: search the FDIC API, score a bank live and explain the score.
import { useEffect, useState } from "react";
import { Alert, Button, Card, Chip, Link, Meter, SearchField, Skeleton, Spinner, Table } from "@heroui/react";
import { Icon } from "@iconify/react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api, type BankScore, type SearchHit } from "../api";
import { assets, bandAction, bandColor, num, prob } from "../format";
import { BandChip, ErrorNote, PageHeader, Panel, chart } from "../components/ui";
import type { Watchlist } from "../watchlist";
import type { View } from "../App";

const TRENDS: [string, string][] = [
  ["leverage_ratio", "Tier 1 leverage ratio"],
  ["noncurrent_loans_ratio", "Problem loans / loans"],
  ["roa", "Return on assets"],
  ["uninsured_to_deposits", "Uninsured deposits"],
  ["texas_ratio", "Texas ratio"],
  ["htm_unrealized_to_equity", "HTM unrealized loss / equity"],
];

const EXAMPLES = ["Valley National", "Cache Valley", "Citizens", "First Republic"];

function useDebounced<T>(value: T, ms = 350) {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}

export default function Lookup({
  cert,
  setCert,
  watchlist,
  go,
}: {
  cert: number | null;
  setCert: (c: number | null) => void;
  watchlist: Watchlist;
  go: (v: View) => void;
}) {
  const [query, setQuery] = useState("");
  const q = useDebounced(query.trim());
  const [hits, setHits] = useState<SearchHit[]>([]);
  const [source, setSource] = useState<string>();
  const [searching, setSearching] = useState(false);
  const [bank, setBank] = useState<BankScore>();
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string>();

  useEffect(() => {
    if (q.length < 2) {
      setHits([]);
      return;
    }
    let live = true;
    setSearching(true);
    api
      .search(q)
      .then((r) => live && (setHits(r.results), setSource(r.source)))
      .catch((e: Error) => live && setError(e.message))
      .finally(() => live && setSearching(false));
    return () => {
      live = false;
    };
  }, [q]);

  useEffect(() => {
    if (cert == null) return;
    let live = true;
    setLoading(true);
    setError(undefined);
    api
      .bank(cert)
      .then((b) => live && setBank(b))
      .catch((e: Error) => live && (setError(e.message), setBank(undefined)))
      .finally(() => live && setLoading(false));
    return () => {
      live = false;
    };
  }, [cert]);

  return (
    <>
      <PageHeader
        title="Bank lookup"
        subtitle="Search any active FDIC-insured bank. Its latest six call reports are pulled live from the FDIC BankFind API and scored in about a second."
      />

      <Card className="mb-6 rounded-2xl">
        <Card.Content className="space-y-3">
          <SearchField aria-label="Search banks by name" value={query} onChange={setQuery} fullWidth autoFocus={cert == null}>
            <SearchField.Group>
              <SearchField.SearchIcon />
              <SearchField.Input placeholder="Bank name, for example Valley National" />
              {searching ? <Spinner size="sm" className="mr-2" /> : <SearchField.ClearButton />}
            </SearchField.Group>
          </SearchField>

          {q.length < 2 && (
            <div className="flex flex-wrap items-center gap-2 text-sm text-muted">
              Try:
              {EXAMPLES.map((e) => (
                <Button key={e} size="sm" variant="tertiary" onPress={() => setQuery(e)}>
                  {e}
                </Button>
              ))}
            </div>
          )}

          {hits.length > 0 && (
            <div className="divide-y divide-separator overflow-hidden rounded-xl border border-separator">
              {hits.map((h) => (
                <button
                  key={h.CERT}
                  type="button"
                  onClick={() => {
                    setCert(h.CERT);
                    setQuery("");
                    setHits([]);
                  }}
                  className="flex w-full items-center justify-between gap-4 px-4 py-3 text-left transition-colors hover:bg-surface-secondary focus-visible:bg-surface-secondary focus-visible:outline-none"
                >
                  <span>
                    <span className="font-medium">{h.NAME}</span>
                    <span className="ml-2 text-sm text-muted">
                      {h.CITY}, {h.STALP}
                    </span>
                  </span>
                  <span className="tabular shrink-0 text-sm text-muted">
                    Cert {h.CERT} · {assets(h.ASSET)}
                  </span>
                </button>
              ))}
            </div>
          )}
          {q.length >= 2 && !searching && hits.length === 0 && <p className="text-sm text-muted">No active banks match “{q}”.</p>}
          {source === "offline" && hits.length > 0 && (
            <p className="text-xs text-warning">FDIC API unreachable; showing the bundled offline snapshot.</p>
          )}
        </Card.Content>
      </Card>

      {error && <ErrorNote message={error} />}
      {loading && <DetailSkeleton />}
      {!loading && bank && <BankDetail bank={bank} watchlist={watchlist} go={go} />}
      {!loading && !bank && !error && (
        <div className="flex flex-col items-center gap-2 py-16 text-center text-muted">
          <Icon icon="gravity-ui:magnifier" className="size-8" />
          <p>Search for a bank to see its failure probability, risk band and what drives the score.</p>
        </div>
      )}
    </>
  );
}

function DetailSkeleton() {
  return (
    <div className="grid gap-6 lg:grid-cols-3">
      <Skeleton className="h-64 rounded-2xl" />
      <Skeleton className="h-64 rounded-2xl lg:col-span-2" />
      <Skeleton className="h-56 rounded-2xl lg:col-span-3" />
    </div>
  );
}

function BankDetail({ bank: b, watchlist, go }: { bank: BankScore; watchlist: Watchlist; go: (v: View) => void }) {
  const inList = watchlist.has(b.cert);
  const drivers = [...b.drivers].reverse();
  const peer = Object.fromEntries(b.key_ratios.map((k) => [k.feature, k.peer_median]));

  return (
    <div className="space-y-6">
      {/* Identity */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-xl font-semibold tracking-tight">{b.name}</h2>
            <Chip size="sm" variant="soft" color={b.source === "live" ? "success" : "warning"}>
              {b.source === "live" ? "Live FDIC data" : "Offline snapshot"}
            </Chip>
          </div>
          <p className="tabular mt-1 text-sm text-muted">
            {b.city}, {b.state} · FDIC cert {b.cert} · {assets(b.assets_thousands)} assets · call report {b.report_quarter}
            {b.website && (
              <>
                {" · "}
                <Link href={b.website.startsWith("http") ? b.website : `https://${b.website}`} target="_blank" className="no-underline">
                  Website
                </Link>
              </>
            )}
          </p>
        </div>
        <Button
          variant={inList ? "secondary" : "primary"}
          onPress={() => (inList ? go("portfolio") : watchlist.add(b.cert, b.name))}
        >
          <Icon icon={`gravity-ui:${inList ? "briefcase" : "plus"}`} className="size-4" />
          {inList ? "In sweep portfolio" : "Add to sweep portfolio"}
        </Button>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        {/* Score */}
        <Card className="rounded-2xl">
          <Card.Content className="flex h-full flex-col items-center justify-center gap-3 py-6 text-center">
            <p className="text-sm text-muted">Chance of failure in the next 12 months</p>
            <p className="tabular text-5xl font-semibold tracking-tight" style={{ color: bandColor[b.band] }}>
              {prob(b.probability)}
            </p>
            <BandChip band={b.band} size="lg" />
            <div className="w-full max-w-xs space-y-1.5 pt-2">
              <Meter aria-label="Risk percentile among US banks" value={b.percentile} size="sm" color={b.band === "Low" ? "success" : b.band === "Watch" ? "warning" : "danger"}>
                <Meter.Track>
                  <Meter.Fill />
                </Meter.Track>
              </Meter>
              <p className="text-xs text-muted">Riskier than {b.percentile.toFixed(0)}% of US banks this quarter</p>
            </div>
            <Alert status={b.band === "Low" ? "success" : b.band === "Watch" ? "warning" : "danger"} className="mt-2 text-left">
              <Alert.Indicator />
              <Alert.Content>
                <Alert.Title>Suggested action</Alert.Title>
                <Alert.Description>{bandAction[b.band]}</Alert.Description>
              </Alert.Content>
            </Alert>
          </Card.Content>
        </Card>

        {/* Drivers */}
        <Panel
          className="lg:col-span-2"
          title="What moves this score"
          description="The six biggest contributions to this bank's score (XGBoost SHAP values, log-odds). Red raises risk, green lowers it."
        >
          <div className="h-56">
            <ResponsiveContainer>
              <BarChart data={drivers} layout="vertical" margin={{ left: 8, right: 24 }}>
                <CartesianGrid horizontal={false} {...chart.grid} />
                <XAxis type="number" {...chart.axis} />
                <YAxis type="category" dataKey="label" width={210} {...chart.axis} tick={{ fontSize: 12, fill: "var(--foreground)" }} />
                <ReferenceLine x={0} stroke="var(--border)" />
                <Tooltip {...chart.tooltip} formatter={(v) => [Number(v).toFixed(3), "Contribution (log-odds)"]} />
                <Bar dataKey="weight" radius={4} barSize={18}>
                  {drivers.map((d) => (
                    <Cell key={d.feature} fill={d.weight > 0 ? "var(--danger)" : "var(--success)"} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          <Table className="mt-4">
            <Table.ScrollContainer>
              <Table.Content aria-label="Score drivers">
                <Table.Header>
                  <Table.Column isRowHeader>Factor</Table.Column>
                  <Table.Column className="text-right">This bank</Table.Column>
                  <Table.Column className="text-right">Typical bank</Table.Column>
                  <Table.Column>Effect</Table.Column>
                </Table.Header>
                <Table.Body>
                  {b.drivers.map((d) => (
                    <Table.Row key={d.feature}>
                      <Table.Cell>{d.label}</Table.Cell>
                      <Table.Cell className="tabular text-right">{num(d.value)}</Table.Cell>
                      <Table.Cell className="tabular text-right text-muted">{num(d.peer_median)}</Table.Cell>
                      <Table.Cell>
                        <span className={`inline-flex items-center gap-1 text-sm font-medium ${d.weight > 0 ? "text-danger" : "text-success"}`}>
                          <Icon icon={`gravity-ui:arrow-${d.weight > 0 ? "up" : "down"}`} className="size-3.5" />
                          {d.effect}
                        </span>
                      </Table.Cell>
                    </Table.Row>
                  ))}
                </Table.Body>
              </Table.Content>
            </Table.ScrollContainer>
          </Table>
        </Panel>
      </div>

      {/* Trends */}
      <Panel title="Trends over the last six quarters" description="Dashed line: the median US bank in the latest quarter, where available. Values in percent.">
        <div className="grid gap-6 sm:grid-cols-2 lg:grid-cols-3">
          {TRENDS.map(([key, title]) => {
            const data = b.history.quarters.map((q, i) => ({ q, v: b.history[key]?.[i] }));
            return (
              <div key={key}>
                <p className="mb-2 text-sm font-medium">{title}</p>
                <div className="h-36">
                  <ResponsiveContainer>
                    <LineChart data={data} margin={{ top: 4, right: 8, left: -12, bottom: 0 }}>
                      <CartesianGrid vertical={false} {...chart.grid} />
                      <XAxis dataKey="q" {...chart.axis} fontSize={10} />
                      <YAxis {...chart.axis} fontSize={10} domain={["auto", "auto"]} width={44} />
                      <Tooltip {...chart.tooltip} formatter={(v) => [num(Number(v)), title]} />
                      {peer[key] != null && <ReferenceLine y={peer[key]!} stroke="var(--muted)" strokeDasharray="4 4" />}
                      <Line type="monotone" dataKey="v" stroke="var(--accent)" strokeWidth={2} dot={{ r: 3 }} connectNulls />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>
            );
          })}
        </div>
      </Panel>

      {/* Key ratios */}
      <Panel title="Key ratios vs. the typical US bank" description="Percent unless noted. The typical bank is the median across all US banks in the latest quarter.">
        <Table>
          <Table.ScrollContainer>
            <Table.Content aria-label="Key ratios">
              <Table.Header>
                <Table.Column isRowHeader>Ratio</Table.Column>
                <Table.Column className="text-right">This bank</Table.Column>
                <Table.Column className="text-right">Typical bank</Table.Column>
              </Table.Header>
              <Table.Body>
                {b.key_ratios.map((k) => (
                  <Table.Row key={k.feature}>
                    <Table.Cell>{k.label}</Table.Cell>
                    <Table.Cell className="tabular text-right font-medium">{num(k.value)}</Table.Cell>
                    <Table.Cell className="tabular text-right text-muted">{num(k.peer_median)}</Table.Cell>
                  </Table.Row>
                ))}
              </Table.Body>
            </Table.Content>
          </Table.ScrollContainer>
        </Table>
        {b.environment_from_older_quarter && (
          <p className="mt-3 text-xs text-muted">State conditions come from the latest quarter in the model bundle.</p>
        )}
      </Panel>
    </div>
  );
}
