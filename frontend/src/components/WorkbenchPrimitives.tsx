import type { ComponentPropsWithoutRef, ReactNode } from "react";

type HeaderProps = {
  eyebrow: string;
  title: string;
  subtitle?: string;
  status?: string;
  actions?: ReactNode;
  className?: string;
};

function joinClasses(...values: Array<string | false | null | undefined>) {
  return values.filter(Boolean).join(" ");
}

export function StatusBadge({
  children,
  tone = "default",
  pulse = false,
  className,
}: {
  children: ReactNode;
  tone?: "default" | "ok" | "warn" | "danger" | "active";
  pulse?: boolean;
  className?: string;
}) {
  return <span className={joinClasses("statusBadge", `statusBadge-${tone}`, pulse && "statusBadge-pulse", className)}>{children}</span>;
}

export function PageHeader({ eyebrow, title, subtitle, status, actions, className }: HeaderProps) {
  return (
    <section className={joinClasses("pageHeader", className)}>
      <div className="pageHeaderBody">
        <p className="eyebrow">{eyebrow}</p>
        <h1 className="pageTitle">{title}</h1>
        {subtitle ? <p className="pageSubtitle">{subtitle}</p> : null}
      </div>
      <div className="pageHeaderRail">
        {status ? <StatusBadge tone="active">{status}</StatusBadge> : null}
        {actions ? <div className="pageHeaderActions">{actions}</div> : null}
      </div>
    </section>
  );
}

export function SectionHeader({ eyebrow, title, subtitle, status, actions, className }: HeaderProps) {
  return (
    <header className={joinClasses("sectionHeader", className)}>
      <div>
        <p className="eyebrow">{eyebrow}</p>
        <h2>{title}</h2>
        {subtitle ? <p className="subtitle">{subtitle}</p> : null}
      </div>
      <div className="sectionHeaderRail">
        {status ? <StatusBadge tone="active">{status}</StatusBadge> : null}
        {actions}
      </div>
    </header>
  );
}

export function Panel({
  children,
  variant = "primary",
  className,
  ...props
}: ComponentPropsWithoutRef<"section"> & {
  variant?: "primary" | "secondary" | "warning" | "interactive" | "metric";
}) {
  return (
    <section
      className={joinClasses("workbenchPanel", `workbenchPanel-${variant}`, className)}
      {...props}
    >
      {children}
    </section>
  );
}

export function PanelBody({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={joinClasses("panelBody", className)}>{children}</div>;
}

export function MetricCard({
  label,
  value,
  note,
  tone = "default",
}: {
  label: string;
  value: ReactNode;
  note?: ReactNode;
  tone?: "default" | "ok" | "warn" | "danger";
}) {
  return (
    <article className={joinClasses("metricCard", `metricCard-${tone}`)}>
      <span>{label}</span>
      <strong>{value}</strong>
      {note ? <small>{note}</small> : null}
    </article>
  );
}

export function ActionButton({
  children,
  tone = "primary",
  busy = false,
  className,
  ...props
}: ComponentPropsWithoutRef<"button"> & {
  tone?: "primary" | "secondary" | "ghost" | "danger";
  busy?: boolean;
}) {
  return (
    <button
      className={joinClasses("actionButton", `actionButton-${tone}`, busy && "actionButton-busy", className)}
      {...props}
    >
      {children}
    </button>
  );
}

export function ControlGroup({ title, children, className }: { title?: string; children: ReactNode; className?: string }) {
  return (
    <div className={joinClasses("controlGroup", className)}>
      {title ? <p className="micro">{title}</p> : null}
      {children}
    </div>
  );
}

export function DataGrid({ children, className }: { children: ReactNode; className?: string }) {
  return <div className={joinClasses("dataGrid", className)}>{children}</div>;
}

export function TraceCard({
  title,
  subtitle,
  meta,
  children,
}: {
  title: string;
  subtitle?: string;
  meta?: ReactNode;
  children?: ReactNode;
}) {
  return (
    <article className="traceCard">
      <div className="cardTop">
        <div>
          <h3>{title}</h3>
          {subtitle ? <p className="mutedLine">{subtitle}</p> : null}
        </div>
        {meta}
      </div>
      {children}
    </article>
  );
}

export function EmptyState({ title, note }: { title: string; note: string }) {
  return (
    <div className="emptyState workbenchEmptyState">
      <h3>{title}</h3>
      <p>{note}</p>
    </div>
  );
}

export function LoadingState({ label = "Loading workbench surface..." }: { label?: string }) {
  return (
    <div className="loadingState" aria-live="polite">
      <div className="loadingBar shimmerBlock" />
      <div className="loadingBar shimmerBlock short" />
      <p className="mutedLine">{label}</p>
    </div>
  );
}

export function ErrorState({ title, note }: { title: string; note: string }) {
  return (
    <div className="alertBlock errorState">
      <h3>{title}</h3>
      <p>{note}</p>
    </div>
  );
}

export function CodeBlock({ children, className }: { children: ReactNode; className?: string }) {
  return <pre className={joinClasses("jsonBlock workbenchCodeBlock", className)}>{children}</pre>;
}

export function PathLabel({ value, className }: { value: string; className?: string }) {
  return <span className={joinClasses("pathLabel truncatePath", className)} title={value}>{value}</span>;
}

export function ComparisonPanel({
  title,
  note,
  children,
  variant = "secondary",
}: {
  title: string;
  note?: string;
  children: ReactNode;
  variant?: "primary" | "secondary" | "warning";
}) {
  return (
    <article className={joinClasses("comparisonPanel", `comparisonPanel-${variant}`)}>
      <p className="micro">{title}</p>
      {note ? <p className="mutedLine">{note}</p> : null}
      {children}
    </article>
  );
}

export function VisualizationFrame({
  title,
  children,
  note,
}: {
  title: string;
  children: ReactNode;
  note?: string;
}) {
  return (
    <article className="visualizationFrame">
      <div className="cardTop">
        <p className="micro">{title}</p>
        {note ? <p className="mutedLine">{note}</p> : null}
      </div>
      <div className="visualizationFrameBody">{children}</div>
    </article>
  );
}
