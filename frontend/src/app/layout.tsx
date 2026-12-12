import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "NEPSE Smart Investor | Simple Stock Guide & Investment Planner",
  description:
    "Easy-to-understand NEPSE stock guide with stock-specific buy/sell plans, real broker/DP/CGT fee calculation, and historical track records.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-50 text-slate-900 antialiased selection:bg-emerald-100 selection:text-emerald-900">
        {children}
      </body>
    </html>
  );
}
