// Languages and speech-detection tuning. All AI models run on the BridgeCall server;
// the browser only captures audio, plays the translated voice and carries the call.

export const LANGS = {
  zh: { label: '中文', name: 'Chinese' },
  en: { label: 'English', name: 'English' },
  ta: { label: 'தமிழ்', name: 'Tamil' },
};

// Energy-based voice activity detection (audio.js), tuned for conversation.
export const VAD = {
  marginDb: 12, // speech must be this far above the room's noise floor
  minDb: -50, // ...and at least this loud (dBFS)
  startMs: 60, // sustained loudness before a turn starts
  preRollMs: 300, // audio kept from just before the start (first syllable)
  endSilenceMs: 450, // a pause this long ends the turn
  tailMs: 120, // silence kept after the last word
  minSpeechMs: 250, // shorter blips (clicks, coughs) are ignored
  maxSegmentMs: 8000, // long monologues are cut so translation keeps flowing
};
