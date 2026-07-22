"use client";

import { motion, useReducedMotion } from "framer-motion";
import type { ReactNode } from "react";
import { useState } from "react";

import { ActionButton, StatusBadge } from "@/components/WorkbenchPrimitives";

type Tab = {
  id: string;
  label: string;
  eyebrow: string;
  description: string;
  content: ReactNode;
};

const whereThingsMoved = [
  {
    label: "Playground",
    detail: "Free Generation Lab and Next Token Inspector now live here for live prompt iteration.",
  },
  {
    label: "Evals",
    detail: "Cloze, sentence suite, eval dashboard, and post-training eval suite definitions live here.",
  },
  {
    label: "Diagnostics",
    detail: "Entropy, confidence, diversity, and failure-trace surfaces live here.",
  },
  {
    label: "Interpretability",
    detail: "3D Geometry Lab and exploratory projection tooling live here.",
  },
  {
    label: "Training",
    detail: "Training observatory, copied telemetry, and run-log evidence live here.",
  },
];

export function TransformerRoom({
  tabs,
  initialTab,
}: {
  tabs: Tab[];
  initialTab?: string;
}) {
  const initial = tabs.find((tab) => tab.id === initialTab)?.id ?? tabs[0]?.id ?? "overview";
  const [active, setActive] = useState<string>(initial);
  const reduceMotion = useReducedMotion();
  const current = tabs.find((tab) => tab.id === active) ?? tabs[0];
  const actionableTabs = tabs.filter((tab) => tab.id !== "overview");

  return (
    <section className="panel transformerRoomShell">
      <header className="panelHeader">
        <div>
          <p className="eyebrow">TRANSFORMER ROOM MAP</p>
          <h2>Internal Workbench Navigation</h2>
          <p className="subtitle">
            Separate overview, playground, evaluation, diagnostics, interpretability, and training surfaces without breaking the live runtime path.
          </p>
        </div>
        <span className="statusPill">{current?.label ?? "TRANSFORMER"}</span>
      </header>
      <div className="subnavPills stickySubnav transformerTabs" role="tablist" aria-label="Transformer room navigation">
        {tabs.map((tab) => (
          <button
            type="button"
            key={tab.id}
            className={`subnavPill ${active === tab.id ? "active" : ""}`}
            onClick={() => setActive(tab.id)}
            role="tab"
            aria-selected={active === tab.id}
          >
            {active === tab.id ? <motion.span layoutId={reduceMotion ? undefined : "transformer-tab-indicator"} className="tabIndicatorGlow" aria-hidden="true" /> : null}
            <span>{tab.label}</span>
            <small>{tab.eyebrow}</small>
          </button>
        ))}
      </div>
      {current ? (
        <motion.div
          className="tabSurface"
          role="tabpanel"
          initial={reduceMotion ? false : { opacity: 0, y: 8 }}
          animate={reduceMotion ? { opacity: 1 } : { opacity: 1, y: 0 }}
          transition={{ duration: reduceMotion ? 0 : 0.2, ease: "easeOut" }}
          key={current.id}
        >
          <div className="tabBanner">
            <p className="micro">{current.eyebrow}</p>
            <div className="tabBannerRow">
              <p className="mutedLine">{current.description}</p>
              <StatusBadge tone="active">{current.label}</StatusBadge>
            </div>
          </div>
          {current.id === "overview" ? (
            <>
              <section className="overviewGuidanceGrid">
                <article className="modelCard">
                  <p className="micro">Quick Actions</p>
                  <div className="quickActionGrid">
                    {actionableTabs.map((tab) => (
                      <ActionButton
                        type="button"
                        key={tab.id}
                        className="quickActionCard"
                        onClick={() => setActive(tab.id)}
                        tone="secondary"
                      >
                        <strong>{tab.id === "playground" ? "Open Playground" : tab.id === "evals" ? "Open Evals" : tab.id === "diagnostics" ? "Open Diagnostics" : tab.id === "interpretability" ? "Open Geometry Lab" : "Open Training Observatory"}</strong>
                        <span>{tab.description}</span>
                      </ActionButton>
                    ))}
                    <ActionButton type="button" tone="secondary" className="quickActionCard" onClick={() => setActive("playground")}>
                      <strong>Run Next Token Inspector</strong>
                      <span>Jump straight to the live prompt iteration room where next-token probing now lives.</span>
                    </ActionButton>
                    <ActionButton type="button" tone="secondary" className="quickActionCard" onClick={() => setActive("evals")}>
                      <strong>Run Cloze Suite</strong>
                      <span>Open the eval room for cloze, sentence suite, dashboard, and saved suite surfaces.</span>
                    </ActionButton>
                  </div>
                </article>
                <article className="modelCard">
                  <p className="micro">Where Things Moved</p>
                  <div className="whereMovedList">
                    {whereThingsMoved.map((item) => (
                      <div key={item.label}>
                        <strong>{item.label}</strong>
                        <p className="mutedLine">{item.detail}</p>
                      </div>
                    ))}
                  </div>
                </article>
              </section>
            </>
          ) : null}
          {current.content}
        </motion.div>
      ) : null}
    </section>
  );
}
