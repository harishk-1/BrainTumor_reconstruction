import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import basicSsl from '@vitejs/plugin-basic-ssl'

// `npm run dev`        -> http://localhost:5173  (desktop + Immersive Web Emulator)
// `npm run dev:https`  -> https://<your-pc-ip>:5173 (needed for a real headset browser)
export default defineConfig(({ mode }) => ({
  plugins: [react(), ...(mode === 'https' ? [basicSsl()] : [])],
  server: {
    host: true,
    port: 5173,
    proxy: { '/api': 'http://127.0.0.1:8000' },   // FastAPI backend (uvicorn server:app --port 8000)
  },
}))
