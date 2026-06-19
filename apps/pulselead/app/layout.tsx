import type { Metadata } from "next";
import { Inter } from "next/font/google";
import "./globals.css";
import Nav from "@/components/Nav";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
});

export const metadata: Metadata = {
  title: "PulseLead | KOL Lead-Lag Strategy Skill",
  description:
    "PulseLead measures the empirical lag between KOL mention spikes, social heat buildup, and price moves. A backtestable CMC Strategy Skill.",
  openGraph: {
    title: "PulseLead | KOL Lead-Lag Strategy Skill",
    description:
      "Enter at the earliest detectable point in the KOL-to-price cascade.",
    type: "website",
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={inter.variable}>
      <body className="bg-white text-ink font-sans antialiased">
        <Nav />
        {children}
      </body>
    </html>
  );
}
