console.log('=== Quick Test ===');
const e = require('electron');
console.log('type:', typeof e);
if (typeof e === 'object') {
  console.log('has app:', typeof e.app === 'object');
  console.log('has BrowserWindow:', typeof e.BrowserWindow === 'function');
  console.log('has ipcMain:', typeof e.ipcMain === 'object');
  console.log('SUCCESS: Electron API works!');
} else {
  console.log('FAIL: got', typeof e, 'instead of object');
}
process.exit(0);
