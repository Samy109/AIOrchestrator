"""Web Audio API studio chime synthesizer (no external audio assets required)."""
from __future__ import annotations

from nicegui import ui

AUDIO_JS_INIT = """
<script>
window.StudioAudio = (function() {
  let ctx = null;
  function getCtx() {
    if (!ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (AC) ctx = new AC();
    }
    if (ctx && ctx.state === 'suspended') ctx.resume();
    return ctx;
  }

  function playNote(freq, startOffset, duration, volume, type = 'sine') {
    const c = getCtx();
    if (!c) return;
    const now = c.currentTime + startOffset;
    const osc = c.createOscillator();
    const gain = c.createGain();
    osc.type = type;
    osc.frequency.setValueAtTime(freq, now);

    gain.gain.setValueAtTime(0.0001, now);
    gain.gain.exponentialRampToValueAtTime(Math.max(0.001, volume), now + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.0001, now + duration);

    osc.connect(gain);
    gain.connect(c.destination);
    osc.start(now);
    osc.stop(now + duration + 0.03);
  }

  return {
    play: function(sound, volume = 0.25) {
      try {
        const v = Math.min(0.6, Math.max(0.02, volume));
        if (sound === 'task_passed') {
          playNote(523.25, 0.00, 0.28, v, 'sine');     // C5
          playNote(783.99, 0.11, 0.42, v * 0.9, 'sine'); // G5
        } else if (sound === 'qa_failed') {
          playNote(329.63, 0.00, 0.16, v * 0.85, 'triangle'); // E4
          playNote(293.66, 0.14, 0.24, v * 0.75, 'triangle'); // D4
        } else if (sound === 'review_rejected') {
          playNote(440.00, 0.00, 0.20, v * 0.85, 'triangle'); // A4
          playNote(349.23, 0.16, 0.20, v * 0.80, 'triangle'); // F4
          playNote(293.66, 0.32, 0.34, v * 0.75, 'triangle'); // D4
        } else if (sound === 'design_approved') {
          playNote(523.25, 0.00, 0.45, v * 0.85, 'sine'); // C5
          playNote(659.25, 0.09, 0.48, v * 0.80, 'sine'); // E5
          playNote(783.99, 0.18, 0.52, v * 0.80, 'sine'); // G5
          playNote(987.77, 0.27, 0.65, v * 0.70, 'sine'); // B5
          playNote(1174.66, 0.36, 0.80, v * 0.65, 'sine'); // D6
        } else if (sound === 'error') {
          playNote(220.00, 0.00, 0.22, v * 0.8, 'sawtooth');
          playNote(185.00, 0.18, 0.32, v * 0.7, 'sawtooth');
        }
      } catch (e) {}
    }
  };
})();
</script>
"""


def trigger_chime(sound: str, enabled: bool = True, volume: float = 0.25) -> None:
    if not enabled:
        return
    try:
        ui.run_javascript(f"window.StudioAudio && window.StudioAudio.play({sound!r}, {volume:.2f});")
    except Exception:
        pass
