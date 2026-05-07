const { contextBridge, ipcRenderer } = require('electron');

contextBridge.exposeInMainWorld('electronAPI', {
  minimize: () => ipcRenderer.invoke('window-minimize'),
  maximize: () => ipcRenderer.invoke('window-maximize'),
  close: () => ipcRenderer.invoke('window-close'),

  sendMessage: (message) => ipcRenderer.invoke('claude-send', message),
  restartClaude: () => ipcRenderer.invoke('claude-restart'),

  onClaudeResponse: (callback) => {
    ipcRenderer.on('claude-response', (_event, text) => callback(text));
  },
  onClaudeDone: (callback) => {
    ipcRenderer.on('claude-done', () => callback());
  },
});
