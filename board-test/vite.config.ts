import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // In development, /api goes to the local move server (python api/move.py); on Vercel it is the
  // Python function itself. If the local server isn't running, the app uses the browser model.
  server: {
    proxy: { "/api": "http://127.0.0.1:8788" },
  },
})
