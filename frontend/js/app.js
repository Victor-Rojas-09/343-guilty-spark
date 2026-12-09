/**
 * Controlador principal de la interfaz 343 Guilty Spark (Etapa 4).
 *
 * Integra: chat streaming SSE, reproducción de audio TTS con Web Audio API,
 * avatar reactivo sincronizado con volumen, historial y fuentes.
 */

import { fetchHealth, sendChat, sendChatStream } from './api.js';
import {
  setMood,
  setSpeaking,
  initAvatar,
  startAudioReactiveLoop,
  stopAudioReactiveLoop,
} from './avatar.js';
import {
  initAudio,
  playResponse,
  pauseAudio,
  resumeAudio,
  stopAudio,
  getVolume,
  isPlaying,
  isPaused,
} from './audio.js';

const SESSION_KEY = 'spark_session_id';
const VOICE_KEY = 'spark_voice_enabled';
const TYPING_SPEED_MS = 18;
const USE_STREAMING = true; // Fallback a /api/chat si falla.

let currentSessionId = localStorage.getItem(SESSION_KEY) || null;
let conversationHistory = [];
let lastSourceDetails = [];
let isSending = false;
let typewriterTimer = null;
let voiceEnabled = localStorage.getItem(VOICE_KEY) !== 'false'; // Default: true.
let currentAudioUrl = null;

const els = {};

function cacheElements() {
  els.statusDot = document.getElementById('status-dot');
  els.statusText = document.getElementById('status-text');
  els.hudModel = document.getElementById('hud-model');
  els.subtitleContainer = document.getElementById('subtitle-container');
  els.subtitleText = document.getElementById('subtitle-text');
  els.subtitleThinking = document.getElementById('subtitle-thinking');
  els.historySection = document.getElementById('history-section');
  els.historyList = document.getElementById('history-list');
  els.drawer = document.getElementById('drawer');
  els.drawerClose = document.getElementById('drawer-close');
  els.drawerHistoryList = document.getElementById('drawer-history-list');
  els.drawerSourcesList = document.getElementById('drawer-sources-list');
  els.btnNewSession = document.getElementById('btn-new-session');
  els.btnDrawer = document.getElementById('btn-drawer');
  els.btnVoiceToggle = document.getElementById('btn-voice-toggle');
  els.btnAudioToggle = document.getElementById('btn-audio-toggle');
  els.chatInput = document.getElementById('chat-input');
  els.btnSend = document.getElementById('btn-send');
  els.errorBanner = document.getElementById('error-banner');
}

function initDrawerTabs() {
  const tabs = document.querySelectorAll('.drawer-tab');
  tabs.forEach(tab => {
    tab.addEventListener('click', () => {
      const target = tab.getAttribute('data-tab');
      tabs.forEach(t => t.classList.remove('active'));
      tab.classList.add('active');
      document.querySelectorAll('.drawer-panel').forEach(p => p.classList.remove('active'));
      const panel = document.getElementById(target);
      if (panel) panel.classList.add('active');
    });
  });
}

function initEventListeners() {
  els.btnSend.addEventListener('click', handleSend);
  els.chatInput.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  });
  els.btnNewSession.addEventListener('click', handleNewSession);
  els.btnDrawer.addEventListener('click', () => toggleDrawer(true));
  els.drawerClose.addEventListener('click', () => toggleDrawer(false));

  // Voice toggle
  if (els.btnVoiceToggle) {
    els.btnVoiceToggle.addEventListener('click', handleVoiceToggle);
    updateVoiceButton();
  }

  // Audio play/pause toggle
  if (els.btnAudioToggle) {
    els.btnAudioToggle.addEventListener('click', handleAudioToggle);
    els.btnAudioToggle.classList.add('hidden');
  }
}

function toggleDrawer(open) {
  if (open) {
    els.drawer.classList.remove('closed');
    els.drawer.classList.add('open');
    renderDrawerHistory();
    renderDrawerSources();
  } else {
    els.drawer.classList.remove('open');
    els.drawer.classList.add('closed');
  }
}

function showError(message) {
  els.errorBanner.textContent = message;
  els.errorBanner.classList.remove('hidden');
  setTimeout(() => {
    els.errorBanner.classList.add('hidden');
  }, 8000);
}

function hideError() {
  els.errorBanner.classList.add('hidden');
}

function setStatus(online, text) {
  els.statusDot.className = 'status-dot ' + (online ? 'online' : 'offline');
  els.statusText.textContent = text;
}

function setModelInfo(data) {
  const parts = [];
  if (data.llm_provider) parts.push(`LLM: ${data.llm_provider}`);
  if (data.llm_model) parts.push(data.llm_model);
  els.hudModel.textContent = parts.join(' / ');
}

function showThinking() {
  els.subtitleContainer.classList.add('hidden');
  els.subtitleThinking.classList.remove('hidden');
  setMood('thinking');
  setSpeaking(true);
}

function hideThinking() {
  els.subtitleThinking.classList.add('hidden');
}

function showSubtitle() {
  els.subtitleContainer.classList.remove('hidden');
}

function hideSubtitle() {
  els.subtitleContainer.classList.add('hidden');
}

function clearTypewriter() {
  if (typewriterTimer) {
    clearTimeout(typewriterTimer);
    typewriterTimer = null;
  }
}

/**
 * Revela texto con efecto typewriter (usado en fallback non-streaming).
 */
function typewriterReveal(text, element, callback) {
  clearTypewriter();
  element.textContent = '';
  let index = 0;
  const cursor = document.createElement('span');
  cursor.className = 'cursor';
  element.appendChild(cursor);

  function step() {
    if (index >= text.length) {
      cursor.remove();
      if (callback) callback();
      return;
    }
    const char = text.charAt(index);
    element.insertBefore(document.createTextNode(char), cursor);
    index++;
    const delay = char === '\n' ? TYPING_SPEED_MS * 4 : TYPING_SPEED_MS;
    typewriterTimer = setTimeout(step, delay);
  }

  step();
}

function revealFullText(text, element) {
  clearTypewriter();
  element.textContent = text;
}

function addHistoryTurn(role, content) {
  conversationHistory.push({ role, content });
  renderMainHistory();
}

function renderMainHistory() {
  els.historyList.textContent = '';
  if (conversationHistory.length === 0) {
    els.historySection.classList.add('hidden');
    return;
  }
  els.historySection.classList.remove('hidden');

  const displayTurns = conversationHistory.slice(-6);
  for (const turn of displayTurns) {
    const div = document.createElement('div');
    div.className = 'history-turn ' + turn.role;

    const roleEl = document.createElement('div');
    roleEl.className = 'history-role';
    roleEl.textContent = turn.role === 'user' ? 'Reclamador' : '343 Guilty Spark';

    const contentEl = document.createElement('div');
    contentEl.className = 'history-content';
    contentEl.textContent = turn.content;

    div.appendChild(roleEl);
    div.appendChild(contentEl);
    els.historyList.appendChild(div);
  }
}

function renderDrawerHistory() {
  els.drawerHistoryList.textContent = '';
  if (conversationHistory.length === 0) {
    const p = document.createElement('p');
    p.className = 'drawer-empty';
    p.textContent = 'Sin historial en esta sesion.';
    els.drawerHistoryList.appendChild(p);
    return;
  }

  for (const turn of conversationHistory) {
    const div = document.createElement('div');
    div.className = 'history-turn ' + turn.role;

    const roleEl = document.createElement('div');
    roleEl.className = 'history-role';
    roleEl.textContent = turn.role === 'user' ? 'Reclamador' : '343 Guilty Spark';

    const contentEl = document.createElement('div');
    contentEl.className = 'history-content';
    contentEl.textContent = turn.content;

    div.appendChild(roleEl);
    div.appendChild(contentEl);
    els.drawerHistoryList.appendChild(div);
  }
}

function renderDrawerSources() {
  els.drawerSourcesList.textContent = '';
  if (!lastSourceDetails || lastSourceDetails.length === 0) {
    const p = document.createElement('p');
    p.className = 'drawer-empty';
    p.textContent = 'Sin fuentes registradas en el ultimo turno.';
    els.drawerSourcesList.appendChild(p);
    return;
  }

  for (const src of lastSourceDetails) {
    const div = document.createElement('div');
    div.className = 'drawer-source';

    const nameEl = document.createElement('div');
    nameEl.className = 'drawer-source-name';
    nameEl.textContent = src.source || 'Fuente desconocida';

    const metaEl = document.createElement('div');
    metaEl.className = 'drawer-source-meta';

    const metaFields = [
      { label: 'Clase', value: src.source_class },
      { label: 'Pagina', value: src.page },
      { label: 'Categoria', value: src.category },
      { label: 'Obra', value: src.work },
      { label: 'Edicion', value: src.edition },
      { label: 'Nivel', value: src.level },
      { label: 'Terminal', value: src.terminal },
      { label: 'Escena', value: src.scene },
      { label: 'Similitud', value: src.similarity != null ? src.similarity.toFixed(4) : null },
    ];

    for (const field of metaFields) {
      if (field.value == null || field.value === '') continue;
      const span = document.createElement('span');
      const labelSpan = document.createElement('span');
      labelSpan.className = 'meta-label';
      labelSpan.textContent = field.label + ': ';
      span.appendChild(labelSpan);
      span.appendChild(document.createTextNode(String(field.value)));
      metaEl.appendChild(span);
    }

    div.appendChild(nameEl);
    div.appendChild(metaEl);
    els.drawerSourcesList.appendChild(div);
  }
}

function setSendingState(sending) {
  isSending = sending;
  els.btnSend.disabled = sending;
  els.chatInput.disabled = sending;
  if (sending) {
    els.btnSend.textContent = 'Transmitiendo...';
  } else {
    els.btnSend.textContent = 'Transmitir';
  }
}

// ── Audio / Voice ──────────────────────────────────────────────────

function updateVoiceButton() {
  if (!els.btnVoiceToggle) return;
  els.btnVoiceToggle.textContent = voiceEnabled ? 'Voz ON' : 'Voz OFF';
  els.btnVoiceToggle.classList.toggle('voice-off', !voiceEnabled);
}

function handleVoiceToggle() {
  voiceEnabled = !voiceEnabled;
  localStorage.setItem(VOICE_KEY, String(voiceEnabled));
  updateVoiceButton();
  if (!voiceEnabled) {
    stopAudio();
    stopAudioReactiveLoop();
    setSpeaking(false);
    if (els.btnAudioToggle) els.btnAudioToggle.classList.add('hidden');
  }
}

function handleAudioToggle() {
  if (isPlaying()) {
    pauseAudio();
    if (els.btnAudioToggle) els.btnAudioToggle.textContent = '▶ Reanudar';
  } else if (isPaused()) {
    resumeAudio();
    startAudioReactiveLoop(getVolume);
    if (els.btnAudioToggle) els.btnAudioToggle.textContent = '⏸ Pausar';
  }
}

function playResponseAudio(audioUrl) {
  if (!voiceEnabled || !audioUrl) return;

  currentAudioUrl = audioUrl;
  initAudio(); // Asegurar AudioContext inicializado tras gesto de usuario.

  playResponse(audioUrl, {
    onEnd: () => {
      stopAudioReactiveLoop();
      setSpeaking(false);
      setMood('idle');
      if (els.btnAudioToggle) {
        els.btnAudioToggle.classList.add('hidden');
      }
      currentAudioUrl = null;
    },
    onError: (err) => {
      console.warn('Audio playback error:', err);
      stopAudioReactiveLoop();
      setSpeaking(false);
      if (els.btnAudioToggle) els.btnAudioToggle.classList.add('hidden');
    },
  });

  // Mostrar botón play/pause y arrancar loop reactivo.
  if (els.btnAudioToggle) {
    els.btnAudioToggle.classList.remove('hidden');
    els.btnAudioToggle.textContent = '⏸ Pausar';
  }
  setSpeaking(true);
  startAudioReactiveLoop(getVolume);
}

// ── Chat (streaming + fallback) ───────────────────────────────────

async function handleSend() {
  if (isSending) return;

  const message = els.chatInput.value.trim();
  if (!message) return;

  hideError();
  setSendingState(true);
  showThinking();

  const generateAudio = voiceEnabled ? true : false;

  if (USE_STREAMING) {
    await handleSendStream(message, generateAudio);
  } else {
    await handleSendFallback(message, generateAudio);
  }
}

async function handleSendStream(message, generateAudio) {
  let accumulatedText = '';
  let finalData = null;

  await sendChatStream(message, currentSessionId, generateAudio, {
    onStart: (data) => {
      if (data.session_id) {
        currentSessionId = data.session_id;
        localStorage.setItem(SESSION_KEY, currentSessionId);
      }
    },

    onChunk: (data) => {
      const text = data.text || '';
      accumulatedText += (accumulatedText ? ' ' : '') + text;

      // Mostrar texto progresivamente (seguro: solo textContent).
      hideThinking();
      showSubtitle();
      els.subtitleText.textContent = accumulatedText;
    },

    onAudio: (data) => {
      if (data.audio_url) {
        currentAudioUrl = data.audio_url;
      }
    },

    onDone: (data) => {
      finalData = data;

      currentSessionId = data.session_id;
      localStorage.setItem(SESSION_KEY, currentSessionId);

      addHistoryTurn('user', message);
      els.chatInput.value = '';

      lastSourceDetails = data.source_details || [];

      hideThinking();
      showSubtitle();

      // Mostrar texto completo final.
      const reply = data.reply || accumulatedText;
      els.subtitleText.textContent = reply;

      setMood(data.mood || 'idle');

      addHistoryTurn('assistant', reply);

      // Reproducir audio si disponible y voz activada.
      const audioUrl = data.audio_url || currentAudioUrl;
      if (audioUrl) {
        playResponseAudio(audioUrl);
      } else {
        setSpeaking(false);
      }

      setSendingState(false);
    },

    onError: async (err) => {
      console.warn('Streaming error, attempting fallback:', err);

      if (finalData) return; // Ya completado.

      // Fallback a /api/chat si el streaming falló.
      await handleSendFallback(message, generateAudio);
    },
  });
}

async function handleSendFallback(message, generateAudio) {
  try {
    const data = await sendChat(message, currentSessionId, generateAudio);
    currentSessionId = data.session_id;
    localStorage.setItem(SESSION_KEY, currentSessionId);

    addHistoryTurn('user', message);
    els.chatInput.value = '';

    lastSourceDetails = data.source_details || [];

    hideThinking();
    showSubtitle();

    setMood(data.mood || 'idle');

    typewriterReveal(data.reply, els.subtitleText, () => {
      addHistoryTurn('assistant', data.reply);

      if (data.audio_url) {
        playResponseAudio(data.audio_url);
      } else {
        setSpeaking(false);
      }
    });
  } catch (err) {
    hideThinking();
    setMood('idle');
    setSpeaking(false);
    showError('Error de protocolo: ' + err.message);
  } finally {
    setSendingState(false);
  }
}

function handleNewSession() {
  currentSessionId = null;
  localStorage.removeItem(SESSION_KEY);
  conversationHistory = [];
  lastSourceDetails = [];

  stopAudio();
  stopAudioReactiveLoop();

  els.historyList.textContent = '';
  els.historySection.classList.add('hidden');
  els.drawerHistoryList.textContent = '';
  els.drawerSourcesList.textContent = '';

  hideSubtitle();
  setMood('idle');
  setSpeaking(false);
  hideError();
  els.chatInput.value = '';

  if (els.btnAudioToggle) els.btnAudioToggle.classList.add('hidden');
  currentAudioUrl = null;

  els.chatInput.focus();
}

async function loadHealthStatus() {
  try {
    const data = await fetchHealth();
    const dbOk = data.database === true;
    setStatus(dbOk, dbOk ? 'Enlace activo' : 'Conexion degradada');
    setModelInfo(data);
  } catch (_) {
    setStatus(false, 'Sin conexion');
  }
}

async function init() {
  cacheElements();
  initAvatar();
  initDrawerTabs();
  initEventListeners();
  await loadHealthStatus();
  setInterval(loadHealthStatus, 30000);
}

document.addEventListener('DOMContentLoaded', init);
