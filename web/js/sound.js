// Web Audio port of tla/rendering/sound.py's play(name, config): lazily
// loads + caches a decoded buffer per name, played through a GainNode at
// config.volume -- same cache-per-name pattern, same three names
// ("your_turn", "attack", "sink"). The .wav files themselves are copied
// from tla/rendering/assets/sfx/ (that's the source of truth -- see its
// own generate_sfx.py for how they were synthesized) rather than
// generated here, since they're static and rarely change; re-copy them
// if that script is ever re-run.
//
// Browsers require a user gesture before audio can actually play, so the
// AudioContext is created lazily on first use rather than at module load
// -- the very first call may be silently dropped by the browser until
// then, same as any other autoplay-restricted page.

const SFX_DIR = "./assets/sfx/";

let audioCtx = null;
const bufferPromises = new Map(); // name -> Promise<AudioBuffer>

function getContext() {
  if (!audioCtx) {
    const Ctor = window.AudioContext || window.webkitAudioContext;
    audioCtx = new Ctor();
  }
  if (audioCtx.state === "suspended") {
    audioCtx.resume().catch(() => {});
  }
  return audioCtx;
}

function loadBuffer(name) {
  let promise = bufferPromises.get(name);
  if (!promise) {
    promise = fetch(`${SFX_DIR}${name}.wav`)
      .then((response) => response.arrayBuffer())
      .then((data) => getContext().decodeAudioData(data));
    bufferPromises.set(name, promise);
  }
  return promise;
}

export function play(name, config) {
  if (!config || !config.enabled) return;
  loadBuffer(name)
    .then((buffer) => {
      const ctx = getContext();
      const source = ctx.createBufferSource();
      source.buffer = buffer;
      const gain = ctx.createGain();
      gain.gain.value = config.volume;
      source.connect(gain).connect(ctx.destination);
      source.start();
    })
    .catch((err) => console.warn(`sound "${name}" failed to play`, err));
}
