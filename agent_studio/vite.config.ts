import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      // 开发时将 API 请求代理到 FastAPI 服务
      '/api': 'http://localhost:8000',
    },
  },
})
