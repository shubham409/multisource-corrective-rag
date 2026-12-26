import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// During dev, requests to /api/* are forwarded to FastAPI on port 8000.
export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        timeout: 600000,
        proxyTimeout: 600000,
        rewrite: (path) => path.replace(/^\/api/, ''),
      },
    },
  },
})
