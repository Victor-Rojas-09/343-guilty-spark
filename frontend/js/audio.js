/**
 * AudioEngine — Reproducción de audio TTS con Web Audio API (Etapa 4).
 *
 * Gestiona play/pause/stop de archivos de audio generados por el backend,
 * expone un nivel de volumen normalizado (0.0–1.0) en tiempo real para que
 * avatar.js pueda sincronizar las animaciones, y libera recursos al terminar.
 */

class AudioEngine {
  constructor() {
    this._ctx = null;
    this._analyser = null;
    this._source = null;
    this._buffer = null;
    this._gainNode = null;
    this._playing = false;
    this._paused = false;
    this._startedAt = 0;
    this._pausedAt = 0;
    this._volume = 0.0;
    this._dataArray = null;
    this._onEndCallback = null;
    this._onErrorCallback = null;
    this._currentUrl = null;
  }

  /**
   * Inicializa el AudioContext. Debe llamarse tras un gesto de usuario
   * (click, keydown) por las políticas de autoplay de los navegadores.
   */
  init() {
    if (this._ctx) return;
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) {
      console.warn('Web Audio API no disponible.');
      return;
    }
    this._ctx = new AudioCtx();
    this._analyser = this._ctx.createAnalyser();
    this._analyser.fftSize = 256;
    this._analyser.smoothingTimeConstant = 0.7;
    this._gainNode = this._ctx.createGain();
    this._gainNode.connect(this._analyser);
    this._analyser.connect(this._ctx.destination);
    const bufferLength = this._analyser.frequencyBinCount;
    this._dataArray = new Float32Array(bufferLength);
  }

  /**
   * Reproduce audio desde una URL. Si ya hay audio, lo detiene primero.
   * @param {string} url - URL del archivo de audio (p. ej. "/api/audio/{uuid}.mp3").
   * @param {object} [callbacks] - { onEnd, onError }
   */
  async play(url, callbacks = {}) {
    this.stop();
    this._onEndCallback = callbacks.onEnd || null;
    this._onErrorCallback = callbacks.onError || null;
    this._currentUrl = url;

    try {
      this.init();
      if (!this._ctx) throw new Error('AudioContext no disponible.');

      // Reanudar contexto si estaba suspendido (política de autoplay).
      if (this._ctx.state === 'suspended') {
        await this._ctx.resume();
      }

      const response = await fetch(url);
      if (!response.ok) {
        throw new Error(`Error al cargar audio: HTTP ${response.status}`);
      }
      const arrayBuffer = await response.arrayBuffer();
      this._buffer = await this._ctx.decodeAudioData(arrayBuffer);
    } catch (err) {
      console.warn('AudioEngine: error al cargar/decodificar audio:', err.message);
      if (this._onErrorCallback) this._onErrorCallback(err);
      return;
    }

    this._playFromStart();
  }

  _playFromStart() {
    if (!this._buffer || !this._ctx) return;

    this._source = this._ctx.createBufferSource();
    this._source.buffer = this._buffer;
    this._source.connect(this._gainNode);
    this._source.onended = () => this._handleEnded();
    this._source.start(0);
    this._playing = true;
    this._paused = false;
    this._startedAt = this._ctx.currentTime;
  }

  /**
   * Pausa la reproducción actual. Si no hay audio o ya está pausado, no hace nada.
   */
  pause() {
    if (!this._playing || this._paused) return;
    this._pausedAt = this._ctx.currentTime - this._startedAt;
    this._source.onended = null; // Evitar que onended dispare al pausar.
    this._source.stop();
    this._source = null;
    this._playing = false;
    this._paused = true;
    this._volume = 0.0;
  }

  /**
   * Reanuda la reproducción desde donde se pausó.
   */
  resume() {
    if (!this._paused || !this._buffer) return;
    this._source = this._ctx.createBufferSource();
    this._source.buffer = this._buffer;
    this._source.connect(this._gainNode);
    this._source.onended = () => this._handleEnded();
    this._source.start(0, this._pausedAt);
    this._startedAt = this._ctx.currentTime - this._pausedAt;
    this._playing = true;
    this._paused = false;
  }

  /**
   * Detiene la reproducción y libera recursos.
   */
  stop() {
    if (this._source) {
      try {
        this._source.onended = null;
        this._source.stop();
      } catch (_) { /* ya detenido */ }
      this._source.disconnect();
      this._source = null;
    }
    this._playing = false;
    this._paused = false;
    this._volume = 0.0;
    this._buffer = null;
    this._currentUrl = null;
  }

  _handleEnded() {
    this._playing = false;
    this._paused = false;
    this._volume = 0.0;
    if (this._source) {
      this._source.disconnect();
      this._source = null;
    }
    if (this._onEndCallback) {
      this._onEndCallback();
    }
  }

  /**
   * Devuelve el nivel de volumen/amplitud normalizado (0.0–1.0) en tiempo real.
   * Calcula el RMS (root mean square) de los datos de tiempo del AnalyserNode.
   * Llamar desde un loop requestAnimationFrame para animaciones reactivas.
   * @returns {number} Volumen normalizado 0.0–1.0.
   */
  getVolume() {
    if (!this._playing || !this._analyser || !this._dataArray) {
      this._volume = 0.0;
      return 0.0;
    }

    this._analyser.getFloatTimeDomainData(this._dataArray);

    // RMS de la señal de tiempo.
    let sum = 0;
    for (let i = 0; i < this._dataArray.length; i++) {
      sum += this._dataArray[i] * this._dataArray[i];
    }
    const rms = Math.sqrt(sum / this._dataArray.length);

    // Normalizar: el RMS de voz suele estar en 0.01–0.3. Escalar a 0–1.
    const normalized = Math.min(1.0, rms * 4.0);
    this._volume = normalized;
    return normalized;
  }

  get isPlaying() {
    return this._playing;
  }

  get isPaused() {
    return this._paused;
  }

  get currentVolume() {
    return this._volume;
  }
}

// Singleton global.
const audioEngine = new AudioEngine();

// ── API pública ────────────────────────────────────────────────────

export function initAudio() {
  audioEngine.init();
}

export function playResponse(audioUrl, callbacks = {}) {
  return audioEngine.play(audioUrl, callbacks);
}

export function pauseAudio() {
  audioEngine.pause();
}

export function resumeAudio() {
  audioEngine.resume();
}

export function stopAudio() {
  audioEngine.stop();
}

export function getVolume() {
  return audioEngine.getVolume();
}

export function isPlaying() {
  return audioEngine.isPlaying;
}

export function isPaused() {
  return audioEngine.isPaused;
}

export { audioEngine };
