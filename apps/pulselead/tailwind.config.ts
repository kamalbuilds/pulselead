import type { Config } from "tailwindcss";
const config: Config = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "ui-sans-serif", "system-ui", "sans-serif"],
        mono: ["JetBrains Mono", "Fira Code", "ui-monospace", "monospace"],
      },
      colors: {
        ink: "#1a1a1a",
        muted: "#6b7280",
        signal: "#10b981",
        "signal-dim": "#d1fae5",
        surface: "#f9fafb",
        border: "#e5e7eb",
      },
    },
  },
  plugins: [],
};
export default config;
