import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  build: {
    // The production composer is committed as package data so users only need
    // Python at runtime; Node and Vite remain development-time dependencies.
    outDir: "../omnipiano/task_config/static",
    emptyOutDir: true,
  },
  server: {
    host: "127.0.0.1",
    fs: { allow: [".."] },
    proxy: {
      "/api": "http://127.0.0.1:8765",
    },
  },
});
