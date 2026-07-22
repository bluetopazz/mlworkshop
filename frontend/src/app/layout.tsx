import type { Metadata } from "next";

import { AppShell } from "@/components/AppShell";
import { RouteNav } from "@/components/RouteNav";

import "./globals.css";

export const metadata: Metadata = {
  title: "ML Workshop Intelligence Suite | Ronnie's Lab",
  description: "Multi-room intelligence engineering suite for transformer evaluation, HPC control, scientific ML research, and artifact provenance.",
  icons: {
    icon: "/brand/logo-monogram.png",
    apple: "/brand/logo-monogram.png",
  },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>
        <RouteNav />
        <AppShell>{children}</AppShell>
      </body>
    </html>
  );
}
