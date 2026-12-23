// Small building blocks shared by every dashboard view.
import type { ReactNode } from "react";
import { Card, Chip, Skeleton, Alert } from "@heroui/react";
import { Icon } from "@iconify/react";
import type { Band } from "../api";
import { bandChip } from "../format";

export function BandChip({ band, size = "sm" }: { band: Band; size?: "sm" | "md" | "lg" }) {
  return (
    <Chip color={bandChip[band]} variant={band === "Critical" ? "primary" : "soft"} size={size}>
      {band}
    </Chip>
  );
}

export function Kpi({
  label,
  value,
  hint,
  icon,
  tone,
}: {
  label: string;
  value: ReactNode;
  hint?: ReactNode;
  icon?: string;
  tone?: "danger" | "warning" | "success" | "accent";
}) {
  const toneClass = {
    danger: "bg-danger-soft text-danger",
    warning: "bg-warning-soft text-warning",
    success: "bg-success-soft text-success",
    accent: "bg-accent-soft text-accent",
  }[tone ?? "accent"];
  return (
    <Card className="rounded-2xl">
      <Card.Content className="flex flex-row items-start gap-3">
        {icon && (
          <span className={`flex size-9 shrink-0 items-center justify-center rounded-xl ${toneClass}`}>
            <Icon icon={`gravity-ui:${icon}`} className="size-[18px]" />
          </span>
        )}
        <div className="min-w-0">
          <p className="text-sm text-muted">{label}</p>
          <p className="tabular text-2xl font-semibold tracking-tight">{value}</p>
          {hint && <p className="mt-0.5 text-xs text-muted">{hint}</p>}
        </div>
      </Card.Content>
    </Card>
  );
}

export function Panel({
  title,
  description,
  action,
  children,
  className = "",
}: {
  title: string;
  description?: ReactNode;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <Card className={`rounded-2xl ${className}`}>
      <Card.Header className="flex flex-row items-start justify-between gap-4">
        <div>
          <Card.Title className="text-base font-semibold">{title}</Card.Title>
          {description && <Card.Description className="text-sm text-muted">{description}</Card.Description>}
        </div>
        {action}
      </Card.Header>
      <Card.Content>{children}</Card.Content>
    </Card>
  );
}

export function PageHeader({ title, subtitle, action }: { title: string; subtitle: ReactNode; action?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div>
        <h1 className="text-2xl font-semibold tracking-tight">{title}</h1>
        <p className="mt-1 max-w-3xl text-sm text-muted">{subtitle}</p>
      </div>
      {action}
    </div>
  );
}

export function LoadingGrid({ count = 4 }: { count?: number }) {
  return (
    <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
      {Array.from({ length: count }, (_, i) => (
        <Skeleton key={i} className="h-24 rounded-2xl" />
      ))}
    </div>
  );
}

export function ErrorNote({ message }: { message: string }) {
  return (
    <Alert status="danger">
      <Alert.Indicator />
      <Alert.Content>
        <Alert.Title>Something went wrong</Alert.Title>
        <Alert.Description>{message}</Alert.Description>
      </Alert.Content>
    </Alert>
  );
}

/** Shared Recharts styling that follows the HeroUI theme in light and dark mode. */
export const chart = {
  grid: { stroke: "var(--separator)", strokeDasharray: "3 3" },
  axis: { stroke: "var(--muted)", fontSize: 12, tickLine: false, axisLine: false },
  tooltip: {
    contentStyle: {
      background: "var(--overlay)",
      color: "var(--overlay-foreground)",
      border: "1px solid var(--border)",
      borderRadius: 12,
      fontSize: 12,
      boxShadow: "var(--overlay-shadow)",
    },
    labelStyle: { color: "var(--muted)" },
    cursor: { fill: "var(--default)", opacity: 0.4 },
  },
};
