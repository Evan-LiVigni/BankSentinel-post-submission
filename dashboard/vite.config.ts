// BankSentinel dashboard build config.
// Dev: `npm run dev` proxies /api to the Flask backend on :5000.
// Prod: `npm run build` writes dist/, which Flask serves at /dashboard/.
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

export default defineConfig({
  base: "/dashboard/",
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: { "/api": "http://127.0.0.1:5000" },
  },
});
