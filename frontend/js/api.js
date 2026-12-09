/**
 * Cliente HTTP para la API de 343 Guilty Spark (Etapa 4).
 *
 * - fetchHealth(): GET /health
 * - sendChat(): POST /api/chat (retrocompatible, respuesta completa)
 * - sendChatStream(): POST /api/chat/stream (SSE con fetch + ReadableStream)
 */

const API_BASE = '';
const CHAT_TIMEOUT_MS = 120_000;
const HEALTH_TIMEOUT_MS = 5_000;
const STREAM_TIMEOUT_MS = 180_000;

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

export async function sendChat(message, sessionId = null, generateAudio = null) {
  const body = { message };
  if (sessionId) {
    body.session_id = sessionId;
  }
  if (generateAudio !== null) {
    body.generate_audio = generateAudio;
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

/**
 * Envía un mensaje usando SSE streaming. Parsea eventos start/chunk/audio/done/error.
 *
 * @param {string} message
 * @param {string|null} sessionId
 * @param {boolean|null} generateAudio
 * @param {object} callbacks
 * @param {function} [callbacks.onStart] - ({session_id}) => void
 * @param {function} [callbacks.onChunk] - ({text}) => void
 * @param {function} [callbacks.onAudio] - ({audio_url}) => void
 * @param {function} [callbacks.onDone] - (data) => void  — data = payload completo
 * @param {function} [callbacks.onError] - ({error, detail}) => void
 */
export async function sendChatStream(message, sessionId, generateAudio, callbacks) {
  const body = { message };
  if (sessionId) body.session_id = sessionId;
  if (generateAudio !== null && generateAudio !== undefined) {
    body.generate_audio = generateAudio;
  }

  const response = await fetchWithTimeout(
    `${API_BASE}/api/chat/stream`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    },
    STREAM_TIMEOUT_MS,
  );

  if (!response.ok) {
    // Fallback: intentar parsear error JSON normal (p. ej. 422, 429).
    let detail = `HTTP ${response.status}`;
    try {
      const err = await response.json();
      if (err.detail) detail = err.detail;
      else if (err.error) detail = err.error;
    } catch (_) {}
    if (callbacks.onError) {
      callbacks.onError({ error: 'http_error', detail });
    }
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;

      buffer += decoder.decode(value, { stream: true });

      // Parsear eventos SSE del buffer.
      let eventEnd;
      while ((eventEnd = buffer.indexOf('\n\n')) !== -1) {
        const rawEvent = buffer.slice(0, eventEnd);
        buffer = buffer.slice(eventEnd + 2);

        const parsed = parseSSEEvent(rawEvent);
        if (!parsed) continue;

        switch (parsed.event) {
          case 'start':
            if (callbacks.onStart) callbacks.onStart(parsed.data);
            break;
          case 'chunk':
            if (callbacks.onChunk) callbacks.onChunk(parsed.data);
            break;
          case 'audio':
            if (callbacks.onAudio) callbacks.onAudio(parsed.data);
            break;
          case 'done':
            if (callbacks.onDone) callbacks.onDone(parsed.data);
            break;
          case 'error':
            if (callbacks.onError) callbacks.onError(parsed.data);
            break;
          default:
            break;
        }
      }
    }
  } catch (err) {
    if (callbacks.onError) {
      callbacks.onError({
        error: 'stream_error',
        detail: err.message || 'Error de streaming.',
      });
    }
  } finally {
    reader.releaseLock();
  }
}

/**
 * Parsea un evento SSE crudo en {event, data}.
 * Formato: "event: <name>\ndata: <json>\n"
 */
function parseSSEEvent(raw) {
  const lines = raw.split('\n');
  let event = '';
  let dataStr = '';

  for (const line of lines) {
    if (line.startsWith('event: ')) {
      event = line.slice(7).trim();
    } else if (line.startsWith('data: ')) {
      dataStr = line.slice(6);
    } else if (line.startsWith('data:')) {
      dataStr = line.slice(5);
    }
  }

  if (!event) return null;

  let data = dataStr;
  try {
    data = JSON.parse(dataStr);
  } catch (_) {
    // data puede ser string plano en algunos casos.
  }

  return { event, data };
}
