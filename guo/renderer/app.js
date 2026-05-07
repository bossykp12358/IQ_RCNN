// ===== DOM 元素 =====
const chatMessages = document.getElementById('chat-messages');
const chatInput = document.getElementById('chat-input');
const sendBtn = document.getElementById('send-btn');
const petContainer = document.getElementById('pet-container');
const petStatus = document.getElementById('pet-status');
const btnClose = document.getElementById('btn-close');

// ===== 状态 =====
let isThinking = false;
const API = 'http://127.0.0.1:8520/api/chat';

// ===== 窗口控制 =====
btnClose.addEventListener('click', () => window.close());

// ===== 宠物状态 =====
function setPetState(state) {
  petContainer.className = 'pet-container';
  if (state === 'thinking') {
    petContainer.classList.add('pet-thinking');
    petStatus.textContent = '思考中...';
  } else if (state === 'excited') {
    petContainer.classList.add('pet-excited');
    petStatus.textContent = '汪！';
    setTimeout(() => {
      if (!isThinking) {
        petContainer.className = 'pet-container';
        petStatus.textContent = '汪！有什么可以帮你的？';
      }
    }, 500);
  } else {
    petStatus.textContent = '汪！有什么可以帮你的？';
  }
}

// ===== 聊天 =====
function addMessage(text, sender) {
  const msgDiv = document.createElement('div');
  msgDiv.className = `msg ${sender}`;

  const bubble = document.createElement('div');
  bubble.className = `msg-bubble ${sender}-bubble`;
  bubble.textContent = text;

  msgDiv.appendChild(bubble);
  chatMessages.appendChild(msgDiv);
  scrollToBottom();
  return bubble;
}

function scrollToBottom() {
  chatMessages.scrollTop = chatMessages.scrollHeight;
}

function finishResponse() {
  isThinking = false;
  sendBtn.disabled = false;
  chatInput.disabled = false;
  chatInput.focus();
  petContainer.className = 'pet-container';
  petStatus.textContent = '汪！有什么可以帮你的？';
}

async function sendMessage() {
  const message = chatInput.value.trim();
  if (!message || isThinking) return;

  addMessage(message, 'user');
  chatInput.value = '';

  setPetState('excited');

  isThinking = true;
  sendBtn.disabled = true;
  chatInput.disabled = true;

  setTimeout(() => setPetState('thinking'), 400);

  // 移除欢迎消息
  const welcome = chatMessages.querySelector('.welcome-msg');
  if (welcome) welcome.remove();

  // 创建 Claude 回复气泡（带加载动画）
  const responseBubble = addMessage('汪汪...', 'claude');

  try {
    const res = await fetch(API, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message }),
    });
    const data = await res.json();
    responseBubble.textContent = data.response || '[无回复]';
  } catch (err) {
    responseBubble.textContent = '[连接服务器失败，请确认 server.py 已启动]';
  }

  finishResponse();
}

// 发送按钮
sendBtn.addEventListener('click', sendMessage);

// Enter 发送
chatInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    sendMessage();
  }
});

// ===== 初始化 =====
chatInput.focus();
