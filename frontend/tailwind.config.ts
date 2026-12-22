import type { Config } from "tailwindcss";

const config: Config = {
  darkMode: "class",
  content: [
    "./app/**/*.{ts,tsx}",
    "./components/**/*.{ts,tsx}",
    "./lib/**/*.{ts,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        canvas: "rgb(var(--fg-canvas) / <alpha-value>)",
        surface: "rgb(var(--fg-surface) / <alpha-value>)",
        elevated: "rgb(var(--fg-elevated) / <alpha-value>)",
        borderline: "rgb(var(--fg-border) / <alpha-value>)",
        ink: "rgb(var(--fg-ink) / <alpha-value>)",
        muted: "rgb(var(--fg-muted) / <alpha-value>)",
        accent: "rgb(var(--fg-accent) / <alpha-value>)",
        "accent-soft": "rgb(var(--fg-accent-soft) / <alpha-value>)",
      },
      fontFamily: {
        sans: ["Inter", "Segoe UI", "ui-sans-serif", "system-ui", "-apple-system", "sans-serif"],
        mono: ["JetBrains Mono", "Cascadia Code", "ui-monospace", "SFMono-Regular", "monospace"],
      },
    },
  },
  plugins: [],
};

export default config;
