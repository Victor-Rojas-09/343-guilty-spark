const VALID_MOODS = new Set(['idle', 'thinking', 'enthusiastic', 'rampant']);

let _glowEl = null;

function getGlowElement() {
  if (_glowEl) return _glowEl;
  _glowEl = document.getElementById('monitor-glow');
  return _glowEl;
}

export function setMood(mood) {
  const el = getGlowElement();
  if (!el) return;
  const normalized = VALID_MOODS.has(mood) ? mood : 'idle';
  el.setAttribute('data-mood', normalized);
}

export function setSpeaking(isSpeaking) {
  const el = getGlowElement();
  if (!el) return;
  el.setAttribute('data-speaking', isSpeaking ? 'true' : 'false');
}

export function initAvatar() {
  setMood('idle');
  setSpeaking(false);
}
