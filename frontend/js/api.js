const API_BASE = '';
const CHAT_TIMEOUT_MS = 120_000;
const HEALTH_TIMEOUT_MS = 5_000;

async function fetchWithTimeout(url, options = {}, timeoutMs = CHAT_TIMEOUT_MS) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, {
      ...options,
      signal: controller.signal,
    });
    return response;
  } finally {
    clearTimeout(timer);
  }
}

export async function fetchHealth() {
  const response = await fetchWithTimeout(
    `${API_BASE}/health`,
    { method: 'GET' },
    HEALTH_TIMEOUT_MS,
  );
  if (!response.ok) {
    throw new Error(`Health check failed: HTTP ${response.status}`);
  }
  return response.json();
}

export async function sendChat(message, sessionId = null) {
  const body = { message };
  if (sessionId) {
    body.session_id = sessionId;
  }
  const response = await fetchWithTimeout(
    `${API_BASE}/api/chat`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    },
    CHAT_TIMEOUT_MS,
  );
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const err = await response.json();
      if (err.detail) detail = err.detail;
      else if (err.error) detail = err.error;
    } catch (_) {}
    throw new Error(detail);
  }
  return response.json();
}
