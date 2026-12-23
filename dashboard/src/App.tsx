// BankSentinel dashboard shell: sidebar navigation, theme toggle and view routing.
import { useEffect, useState } from "react";
import { Button, Chip, Separator, Tooltip } from "@heroui/react";
import { Icon } from "@iconify/react";
import { useWatchlist } from "./watchlist";
import Overview from "./views/Overview";
import Lookup from "./views/Lookup";
import Portfolio from "./views/Portfolio";
import Performance from "./views/Performance";
import Backtest from "./views/Backtest";

export type View = "overview" | "lookup" | "portfolio" | "performance" | "backtest";

const NAV: { id: View; label: string; icon: string }[] = [
  { id: "overview", label: "Overview", icon: "house" },
  { id: "lookup", label: "Bank lookup", icon: "magnifier" },
  { id: "portfolio", label: "Sweep portfolio", icon: "briefcase" },
  { id: "performance", label: "Model performance", icon: "chart-line" },
  { id: "backtest", label: "Backtest", icon: "clock-arrow-rotate-left" },
];

function useTheme() {
  const [dark, setDark] = useState(
    () => localStorage.getItem("banksentinel.theme") === "dark" ||
      (!localStorage.getItem("banksentinel.theme") && matchMedia("(prefers-color-scheme: dark)").matches),
  );
  useEffect(() => {
    document.documentElement.classList.toggle("dark", dark);
    document.documentElement.dataset.theme = dark ? "dark" : "light";
    localStorage.setItem("banksentinel.theme", dark ? "dark" : "light");
  }, [dark]);
  return [dark, setDark] as const;
}

export default function App() {
  const [view, setView] = useState<View>(() => (location.hash.slice(1) as View) || "overview");
  const [cert, setCert] = useState<number | null>(null);
  const [dark, setDark] = useTheme();
  const watchlist = useWatchlist();

  useEffect(() => {
    if (location.hash !== `#${view}`) history.pushState(null, "", `#${view}`);
    window.scrollTo({ top: 0 });
  }, [view]);

  // Back/forward buttons and pasted #links switch views too.
  useEffect(() => {
    const onHash = () => {
      const v = location.hash.slice(1) as View;
      if (NAV.some((n) => n.id === v)) setView(v);
    };
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const openBank = (c: number) => {
    setCert(c);
    setView("lookup");
  };

  return (
    <div className="flex min-h-dvh bg-background">
      {/* Sidebar (desktop) */}
      <aside className="sticky top-0 hidden h-dvh w-64 shrink-0 flex-col border-r border-separator bg-surface px-3 py-5 md:flex">
        <div className="flex items-center gap-2.5 px-2">
          <span className="flex size-9 items-center justify-center rounded-xl bg-accent text-accent-foreground">
            <Icon icon="gravity-ui:shield-check" className="size-5" />
          </span>
          <div>
            <p className="font-semibold leading-tight">BankSentinel</p>
            <p className="text-xs text-muted">Bank failure early warning</p>
          </div>
        </div>
        <Separator className="my-5" />
        <nav className="flex flex-col gap-1" aria-label="Main">
          {NAV.map((n) => (
            <Button
              key={n.id}
              variant={view === n.id ? "secondary" : "ghost"}
              className="justify-start"
              onPress={() => setView(n.id)}
              aria-current={view === n.id ? "page" : undefined}
            >
              <Icon icon={`gravity-ui:${n.icon}`} className="size-4" />
              <span className="flex-1 text-left">{n.label}</span>
              {n.id === "portfolio" && watchlist.items.length > 0 && (
                <Chip size="sm" variant="soft">{watchlist.items.length}</Chip>
              )}
            </Button>
          ))}
        </nav>
        <div className="mt-auto space-y-3 px-2">
          <p className="text-xs leading-relaxed text-muted">
            XGBoost v2 · 66 call-report features · trained 2000–2025 on FDIC BankFind data.
          </p>
          <p className="text-xs leading-relaxed text-muted">
            Educational project (FINA 4390). Scores are statistical estimates, not ratings or investment advice.
          </p>
        </div>
      </aside>

      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top bar */}
        <header className="sticky top-0 z-20 flex items-center gap-2 border-b border-separator bg-background/80 px-4 py-3 backdrop-blur md:px-8">
          <div className="flex gap-1 overflow-x-auto md:hidden">
            {NAV.map((n) => (
              <Tooltip key={n.id} delay={300}>
                <Button
                  isIconOnly
                  size="sm"
                  variant={view === n.id ? "secondary" : "ghost"}
                  aria-label={n.label}
                  onPress={() => setView(n.id)}
                >
                  <Icon icon={`gravity-ui:${n.icon}`} className="size-4" />
                </Button>
                <Tooltip.Content>{n.label}</Tooltip.Content>
              </Tooltip>
            ))}
          </div>
          <p className="hidden text-sm text-muted md:block">{NAV.find((n) => n.id === view)?.label}</p>
          <div className="ml-auto flex items-center gap-2">
            <Chip size="sm" variant="soft" color="success">
              <Icon icon="gravity-ui:database-arrow-right" className="size-3.5" />
              FDIC BankFind API
            </Chip>
            <Button
              isIconOnly
              size="sm"
              variant="ghost"
              aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}
              onPress={() => setDark(!dark)}
            >
              <Icon icon={`gravity-ui:${dark ? "sun" : "moon"}`} className="size-4" />
            </Button>
          </div>
        </header>

        <main className="mx-auto w-full max-w-7xl flex-1 px-4 py-8 md:px-8">
          {view === "overview" && <Overview go={setView} openBank={openBank} />}
          {view === "lookup" && <Lookup cert={cert} setCert={setCert} watchlist={watchlist} go={setView} />}
          {view === "portfolio" && <Portfolio watchlist={watchlist} openBank={openBank} go={setView} />}
          {view === "performance" && <Performance />}
          {view === "backtest" && <Backtest />}
        </main>
      </div>
    </div>
  );
}
