import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "NEPSE Quant Terminal | Market Prediction & Microstructure Analytics",
  description:
    "Institutional quantitative analytics, Smart Money floorsheet tracking, TreeSHAP explainability, and NEPSE T+2 backtesting terminal.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-[#060911] text-slate-100 antialiased selection:bg-sky-500/30 selection:text-sky-200">
        {children}
      </body>
    </html>
  );
}
