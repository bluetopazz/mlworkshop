"use client";

import { motion, useReducedMotion } from "framer-motion";
import Link from "next/link";
import { usePathname } from "next/navigation";

import { StatusBadge } from "@/components/WorkbenchPrimitives";

const links = [
  { href: "/", label: "Overview", eyebrow: "Mission" },
  { href: "/transformer", label: "Transformer", eyebrow: "LLM Lab" },
  { href: "/hpc", label: "HPC", eyebrow: "Cluster" },
  { href: "/physics-ai", label: "Physics-AI", eyebrow: "Scientific ML" },
  { href: "/ledger", label: "Ledger", eyebrow: "Memory" },
];

export function RouteNav() {
  const pathname = usePathname();
  const reduceMotion = useReducedMotion();

  return (
    <nav className="topNav appNav" aria-label="ML Workshop suite navigation">
      <div className="appNavBrand">
        <span className="appNavMonogram">ML</span>
        <div>
          <strong>ML Workshop</strong>
          <small>Ronnie&apos;s Lab Workbench</small>
        </div>
      </div>
      <div className="appNavLinks">
      {links.map((link) => {
        const active = pathname === link.href;
        return (
          <Link
            href={link.href}
            key={link.href}
            className={active ? "activeRoute appNavLink" : "appNavLink"}
          >
            {active ? (
              <motion.span
                layoutId={reduceMotion ? undefined : "route-nav-indicator"}
                className="appNavLinkGlow"
                aria-hidden="true"
              />
            ) : null}
            <span>{link.label}</span>
            <small>{link.eyebrow}</small>
          </Link>
        );
      })}
      </div>
      <StatusBadge tone="active" pulse>Live Workbench</StatusBadge>
    </nav>
  );
}
