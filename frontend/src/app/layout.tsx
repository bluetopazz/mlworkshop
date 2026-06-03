import type { Metadata } from "next";

import "./globals.css";

export const metadata: Metadata = {
  title: "ML Workshop Intelligence Cockpit | Ronnie's Lab",
  description: "Snapshot-based research cockpit for ML Workshop transformer and scientific ML runs.",
  icons: {
    icon: "/brand/logo-monogram.png",
    apple: "/brand/logo-monogram.png",
  },
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
