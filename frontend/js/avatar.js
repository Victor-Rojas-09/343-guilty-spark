/**
 * Avatar reactivo del Monitor 343 Guilty Spark (Etapa 4).
 *
 * Mantiene los 4 moods (idle, thinking, enthusiastic, rampant) como data-attributes
 * CSS. Añade un loop requestAnimationFrame que sincroniza el brillo/pulso del
 * núcleo con el volumen del audio en tiempo real, sin bloquear la UI.
 */

const VALID_MOODS = new Set(['idle', 'thinking', 'enthusiastic', 'rampant']);

let _glowEl = null;
let _avatarEl = null;
let _reactiveLoopId = null;
let _currentMood = 'idle';
let _isSpeaking = false;

function getGlowElement() {
  if (_glowEl) return _glowEl;
  _glowEl = document.getElementById('monitor-glow');
  return _glowEl;
}

function getAvatarElement() {
  if (_avatarEl) return _avatarEl;
  _avatarEl = document.getElementById('monitor-avatar');
  return _avatarEl;
}

/**
 * Establece el mood visual del Monitor.
 * @param {string} mood - 'idle' | 'thinking' | 'enthusiastic' | 'rampant'
 */
export function setMood(mood) {
  const el = getGlowElement();
  if (!el) return;
  const normalized = VALID_MOODS.has(mood) ? mood : 'idle';
  _currentMood = normalized;
  el.setAttribute('data-mood', normalized);
}

/**
 * Indica si el Monitor está "hablando" (reproduciendo respuesta).
 * Activa animaciones de pulso adicionales sobre el mood base.
 * @param {boolean} speaking
 */
export function setSpeaking(isSpeaking) {
  const el = getGlowElement();
  if (!el) return;
  _isSpeaking = isSpeaking;
  el.setAttribute('data-speaking', isSpeaking ? 'true' : 'false');
}

/**
 * Inicia el loop reactivo de audio: sincroniza brillo/escala del avatar con
 * el volumen entregado por audio.js usando requestAnimationFrame.
 * @param {function(): number} getVolumeFn - Función que devuelve volumen 0.0–1.0.
 */
export function startAudioReactiveLoop(getVolumeFn) {
  stopAudioReactiveLoop(); // Cancelar loop previo si existe.

  function frame() {
    const volume = getVolumeFn();
    const glow = getGlowElement();
    const avatar = getAvatarElement();

    if (glow) {
      // Intensidad del glow: 0.3 (mínimo) + volume * 0.7
      const intensity = 0.3 + volume * 0.7;
      glow.style.setProperty('--reactive-intensity', intensity.toFixed(3));

      // Escala del halo exterior
      const scale = 1.0 + volume * 0.12;
      glow.style.setProperty('--reactive-scale', scale.toFixed(3));
    }

    if (avatar) {
      // Brillo del avatar: 0.8 + volume * 0.4
      const brightness = 0.8 + volume * 0.4;
      avatar.style.setProperty('--reactive-brightness', brightness.toFixed(3));

      // Sutil vibración vertical
      const translateY = Math.sin(Date.now() * 0.003) * volume * 2;
      avatar.style.setProperty('--reactive-offset-y', `${translateY.toFixed(1)}px`);
    }

    _reactiveLoopId = requestAnimationFrame(frame);
  }

  _reactiveLoopId = requestAnimationFrame(frame);
}

/**
 * Detiene el loop reactivo y restaura los valores CSS por defecto.
 */
export function stopAudioReactiveLoop() {
  if (_reactiveLoopId !== null) {
    cancelAnimationFrame(_reactiveLoopId);
    _reactiveLoopId = null;
  }

  const glow = getGlowElement();
  if (glow) {
    glow.style.removeProperty('--reactive-intensity');
    glow.style.removeProperty('--reactive-scale');
  }

  const avatar = getAvatarElement();
  if (avatar) {
    avatar.style.removeProperty('--reactive-brightness');
    avatar.style.removeProperty('--reactive-offset-y');
  }
}

/**
 * Inicializa el avatar en estado idle.
 */
export function initAvatar() {
  setMood('idle');
  setSpeaking(false);
  stopAudioReactiveLoop();
}

export function getCurrentMood() {
  return _currentMood;
}

export function getIsSpeaking() {
  return _isSpeaking;
}
