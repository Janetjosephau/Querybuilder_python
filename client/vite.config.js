import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { spawn } from 'node:child_process';
import net from 'node:net';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
let backendProcess = null;
let isStartingBackend = false;

function ensurePythonBackend() {
  if (isStartingBackend || backendProcess) return;
  isStartingBackend = true;

  const client = new net.Socket();
  client.setTimeout(1000);

  client.once('connect', () => {
    client.destroy();
    isStartingBackend = false;
  });

  const startBackend = () => {
    client.destroy();
    const backendDir = path.resolve(__dirname, '../backend');
    console.log('[Backend Auto-Launcher] Starting Python FastAPI backend on port 5000...');
    backendProcess = spawn('python', ['main.py'], {
      cwd: backendDir,
      env: { ...process.env, PYTHONIOENCODING: 'utf-8', PORT: '5000' },
      stdio: 'inherit',
      shell: true
    });

    backendProcess.on('exit', () => {
      backendProcess = null;
      isStartingBackend = false;
    });
    isStartingBackend = false;
  };

  client.once('error', startBackend);
  client.once('timeout', startBackend);
  client.connect(5000, '127.0.0.1');
}

function autoStartPythonBackendPlugin() {
  return {
    name: 'auto-start-python-backend',
    configureServer() {
      ensurePythonBackend();
    }
  };
}

export default defineConfig({
  plugins: [react(), autoStartPythonBackendPlugin()],
  server: {
    port: 3000,
    host: true,
    allowedHosts: true,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:5000',
        changeOrigin: true,
        configure: (proxy) => {
          proxy.on('error', () => {
            ensurePythonBackend();
          });
        }
      }
    }
  }
});
