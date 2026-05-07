const { app, BrowserWindow, ipcMain } = require('electron');
const path = require('path');
const { spawn } = require('child_process');
const { randomUUID } = require('crypto');

let mainWindow;
const CLAUDE_BIN = path.join(
  process.env.HOME || process.env.USERPROFILE,
  '.vscode/extensions/anthropic.claude-code-2.1.129-win32-x64/resources/native-binary/claude.exe'
);
const SESSION_ID = randomUUID();
let currentProcess = null;

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 420,
    height: 720,
    minWidth: 360,
    minHeight: 600,
    frame: false,
    transparent: false,
    backgroundColor: '#1a1a2e',
    resizable: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  mainWindow.loadFile(path.join(__dirname, 'renderer', 'index.html'));

  mainWindow.on('closed', () => {
    mainWindow = null;
    killCurrentProcess();
  });
}

function killCurrentProcess() {
  if (currentProcess) {
    currentProcess.kill();
    currentProcess = null;
  }
}

function sendToClaude(message) {
  killCurrentProcess();

  const args = [
    '-p', message,
    '--session-id', SESSION_ID,
    '--output-format', 'text',
  ];

  currentProcess = spawn(CLAUDE_BIN, args, {
    stdio: ['ignore', 'pipe', 'pipe'],
    env: { ...process.env },
  });

  let buffer = '';

  currentProcess.stdout.on('data', (data) => {
    buffer += data.toString();
    mainWindow?.webContents.send('claude-response', data.toString());
  });

  currentProcess.stderr.on('data', (data) => {
    mainWindow?.webContents.send('claude-response', data.toString());
  });

  currentProcess.on('close', (code) => {
    currentProcess = null;
    if (code !== 0) {
      mainWindow?.webContents.send('claude-response', `\n[进程退出，代码: ${code}]`);
    }
    mainWindow?.webContents.send('claude-done');
  });

  currentProcess.on('error', (err) => {
    mainWindow?.webContents.send('claude-response', `[启动 Claude 失败: ${err.message}]\n检查路径: ${CLAUDE_BIN}`);
    mainWindow?.webContents.send('claude-done');
    currentProcess = null;
  });
}

// IPC Handlers
ipcMain.handle('window-minimize', () => mainWindow?.minimize());
ipcMain.handle('window-maximize', () => {
  if (mainWindow?.isMaximized()) {
    mainWindow.unmaximize();
  } else {
    mainWindow?.maximize();
  }
});
ipcMain.handle('window-close', () => {
  killCurrentProcess();
  mainWindow?.close();
});

ipcMain.handle('claude-send', (_event, message) => {
  sendToClaude(message);
});

ipcMain.handle('claude-restart', () => {
  killCurrentProcess();
  mainWindow?.webContents.send('claude-response', '[会话已重置]');
  mainWindow?.webContents.send('claude-done');
});

app.whenReady().then(() => {
  createWindow();

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) createWindow();
  });
});

app.on('window-all-closed', () => {
  killCurrentProcess();
  app.quit();
});
