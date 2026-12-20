import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
// The app is served at /play/ on the portfolio, which forwards /play/* to this project.
// vercel.json maps /play/* back to the files and the function on this project's own domain.
const BASE = "/play/";

export default defineConfig({
  base: BASE,
  plugins: [react()],
  // In development, /play/api goes to the local move server (python api/move.py); on Vercel it is
  // the Python function itself. If the local server isn't running, the app uses the browser model.
  server: {
    proxy: { [`${BASE}api`]: "http://127.0.0.1:8788" },
  },
})
