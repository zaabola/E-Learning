// ===== WILDVALE — Web Audio sound effects =====
// All sounds are synthesized; no audio assets. Toggle with M.
const Sfx = (() => {
  let ctx = null;
  let enabled = true;
  try {
    const savedSound = localStorage.getItem('pokelearn_sound');
    if (savedSound === '0') enabled = false;
  } catch {}

  function ac() {
    if (!ctx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      if (!AC) return null;
      ctx = new AC();
    }
    if (ctx.state === 'suspended') ctx.resume();
    return ctx;
  }

  // Basic oscillator tone. slide = target frequency to glide to over dur.
  function tone(freq, dur, type = 'square', vol = 0.06, when = 0, slide = 0) {
    if (!enabled) return;
    const a = ac(); if (!a) return;
    const t = a.currentTime + when;
    const o = a.createOscillator();
    const g = a.createGain();
    o.type = type;
    o.frequency.setValueAtTime(freq, t);
    if (slide) o.frequency.linearRampToValueAtTime(slide, t + dur);
    g.gain.setValueAtTime(vol, t);
    g.gain.exponentialRampToValueAtTime(0.001, t + dur);
    o.connect(g); g.connect(a.destination);
    o.start(t); o.stop(t + dur + 0.03);
  }

  // White-noise burst for impacts.
  function noise(dur, vol = 0.1, when = 0, lowpass = 0) {
    if (!enabled) return;
    const a = ac(); if (!a) return;
    const t = a.currentTime + when;
    const len = Math.max(1, Math.floor(a.sampleRate * dur));
    const buf = a.createBuffer(1, len, a.sampleRate);
    const d = buf.getChannelData(0);
    for (let i = 0; i < len; i++) d[i] = (Math.random() * 2 - 1) * (1 - i / len);
    const src = a.createBufferSource();
    src.buffer = buf;
    const g = a.createGain();
    g.gain.setValueAtTime(vol, t);
    let node = src;
    if (lowpass) {
      const f = a.createBiquadFilter();
      f.type = 'lowpass'; f.frequency.value = lowpass;
      src.connect(f); node = f;
    }
    node.connect(g); g.connect(a.destination);
    src.start(t);
  }

  function jingle(notes, step = 0.11, type = 'square', vol = 0.06) {
    notes.forEach((n, i) => tone(n, step * 0.92, type, vol, i * step));
  }

  // Real local Pokemon Void .ogg tracks (Web Audio fallback always preserved)
  const BGM_FILES = {
    title:          'assets/audio/bgm/title.ogg',
    intro:          'assets/audio/bgm/intro.ogg',
    house:          'assets/audio/bgm/house.ogg',
    saudade:        'assets/audio/bgm/saudade.ogg',
    pecan:          'assets/audio/bgm/pecan.ogg',
    lab:            'assets/audio/bgm/lab.ogg',
    route1:         'assets/audio/bgm/route1.ogg',
    limerico:       'assets/audio/bgm/limerico.ogg',
    center:         'assets/audio/bgm/center.ogg',
    library:        'assets/audio/bgm/library.ogg',
    mart:           'assets/audio/bgm/mart.ogg',
    gym:            'assets/audio/bgm/gym.ogg',
    battle_wild:    'assets/audio/bgm/battle_wild.ogg',
    battle_trainer: 'assets/audio/bgm/battle_trainer.ogg',
    battle_rival:   'assets/audio/bgm/battle_rival.ogg',
    battle_gym:     'assets/audio/bgm/battle_gym.ogg',
    victory:        'assets/audio/bgm/victory.ogg',
  };

  const MAP_BGM = {
    bedroom: 'house', upstairs_hall: 'house', moms_room: 'house', house: 'house',
    rexhouse: 'house', seren_house: 'house', saudade_h1: 'house', saudade_h2: 'house', saudade_h3: 'house',
    hometown: 'saudade', old_gym: 'saudade',
    lab_grounds: 'lab', lab: 'lab',
    radio_studio: 'library', study_library: 'library', limerico_h4: 'library',
    route1: 'route1',
    stonegate: 'limerico', limerico_barn: 'limerico', limerico_h1: 'limerico', limerico_h2: 'limerico', limerico_h3: 'limerico',
    healstone: 'center', mart: 'mart', gym: 'gym',
  };

  const ME_FILES = {
    badge_get:      'assets/audio/me/badge_get.ogg',
    heal:           'assets/audio/me/heal.ogg',
    item_get:       'assets/audio/me/item_get.ogg',
    pkmn_get:       'assets/audio/me/pkmn_get.ogg',
    quest_complete: 'assets/audio/me/quest_complete.ogg',
    quest_received: 'assets/audio/me/quest_received.ogg',
    save:           'assets/audio/me/save.ogg',
  };

  const SE_FILES = {
    bump:       'assets/audio/se/bump.ogg',
    cancel:     'assets/audio/se/cancel.ogg',
    cursor:     'assets/audio/se/cursor.ogg',
    door_enter: 'assets/audio/se/door_enter.ogg',
    door_exit:  'assets/audio/se/door_exit.ogg',
    exclaim:    'assets/audio/se/exclaim.ogg',
    menu_open:  'assets/audio/se/menu_open.ogg',
    select:     'assets/audio/se/select.ogg',
  };

  const bgmCache = {};
  const seCache = {};
  const seStamp = {};
  let currentBgmKey = null;
  let currentBgmAudio = null;
  let currentBgmVol = 0.42;
  let pendingBgm = null;
  let activeMe = null;
  let meRestoreTimer = null;

  function restoreBgmVol() {
    if (meRestoreTimer) { clearTimeout(meRestoreTimer); meRestoreTimer = null; }
    if (currentBgmAudio) currentBgmAudio.volume = currentBgmVol;
  }

  function playBgm(key, opts = {}) {
    const loop = opts.loop !== false;
    const vol = typeof opts.vol === 'number' ? opts.vol : 0.42;
    const url = BGM_FILES[key];
    if (!url || typeof Audio === 'undefined') return;
    if (currentBgmKey === key && currentBgmAudio) {
      currentBgmAudio.loop = loop;
      currentBgmVol = vol;
      if (!activeMe) currentBgmAudio.volume = vol;
      if (!enabled) { pendingBgm = { key, loop, vol }; return; }
      if (currentBgmAudio.paused) {
        try {
          const p = currentBgmAudio.play();
          if (p && p.catch) p.catch(() => { pendingBgm = { key, loop, vol }; });
          else pendingBgm = null;
        } catch { pendingBgm = { key, loop, vol }; }
      }
      return;
    }
    if (currentBgmAudio) {
      try { currentBgmAudio.pause(); currentBgmAudio.currentTime = 0; } catch {}
    }
    let el = bgmCache[key];
    if (!el) { el = new Audio(url); el.preload = 'auto'; bgmCache[key] = el; }
    el.loop = loop;
    el.currentTime = 0;
    currentBgmKey = key;
    currentBgmAudio = el;
    currentBgmVol = vol;
    el.volume = activeMe ? Math.min(vol, 0.1) : vol;
    if (!enabled) { pendingBgm = { key, loop, vol }; return; }
    pendingBgm = null;
    try {
      const p = el.play();
      if (p && p.catch) p.catch(() => { pendingBgm = { key, loop, vol }; });
    } catch { pendingBgm = { key, loop, vol }; }
  }

  function playMapBgm(mapId) {
    playBgm(MAP_BGM[mapId] || 'saudade');
  }

  function stopBgm() {
    pendingBgm = null;
    currentBgmKey = null;
    if (currentBgmAudio) {
      try { currentBgmAudio.pause(); currentBgmAudio.currentTime = 0; } catch {}
      currentBgmAudio = null;
    }
  }

  function playMe(key, fallbackFn, vol = 0.58) {
    if (!enabled) return;
    const url = ME_FILES[key];
    if (!url || typeof Audio === 'undefined') { if (fallbackFn) fallbackFn(); return; }
    if (activeMe) { try { activeMe.pause(); } catch {} activeMe = null; }
    if (currentBgmAudio) currentBgmAudio.volume = Math.min(currentBgmVol, 0.1);
    const el = new Audio(url);
    el.volume = vol;
    activeMe = el;
    const done = () => {
      if (activeMe === el) activeMe = null;
      restoreBgmVol();
    };
    el.addEventListener('ended', done, { once: true });
    el.addEventListener('error', () => { done(); if (fallbackFn) fallbackFn(); }, { once: true });
    if (meRestoreTimer) clearTimeout(meRestoreTimer);
    meRestoreTimer = setTimeout(done, 5200);
    try {
      const p = el.play();
      if (p && p.catch) p.catch(() => { done(); if (fallbackFn) fallbackFn(); });
    } catch { done(); if (fallbackFn) fallbackFn(); }
  }

  function playSe(key, fallbackFn, vol = 0.5, minGapMs = 0) {
    if (!enabled) return;
    const now = Date.now();
    if (minGapMs && seStamp[key] && (now - seStamp[key]) < minGapMs) return;
    seStamp[key] = now;
    const url = SE_FILES[key];
    if (!url || typeof Audio === 'undefined') { if (fallbackFn) fallbackFn(); return; }
    let el = seCache[key];
    if (!el) { el = new Audio(url); el.preload = 'auto'; seCache[key] = el; }
    try {
      el.currentTime = 0;
      el.volume = vol;
      const p = el.play();
      if (p && p.catch) p.catch(() => { if (fallbackFn) fallbackFn(); });
    } catch { if (fallbackFn) fallbackFn(); }
  }

  return {
    toggle() {
      enabled = !enabled;
      try { localStorage.setItem('pokelearn_sound', enabled ? '1' : '0'); } catch {}
      if (!enabled) {
        if (activeMe) { try { activeMe.pause(); } catch {} activeMe = null; }
        if (currentBgmAudio) {
          pendingBgm = { key: currentBgmKey, loop: currentBgmAudio.loop, vol: currentBgmVol };
          try { currentBgmAudio.pause(); } catch {}
        }
      } else {
        ac();
        if (pendingBgm) {
          const p = pendingBgm; pendingBgm = null;
          playBgm(p.key, { loop: p.loop, vol: p.vol });
        } else if (currentBgmKey) {
          playBgm(currentBgmKey, { vol: currentBgmVol });
        }
      }
      try { window.dispatchEvent(new CustomEvent('pokelearn-sound-change', { detail: { enabled } })); } catch {}
      return enabled;
    },
    isOn() { return enabled; },
    unlock() {
      ac();
      if (enabled && pendingBgm) {
        const p = pendingBgm; pendingBgm = null;
        playBgm(p.key, { loop: p.loop, vol: p.vol });
      }
    },

    playBgm,
    playMapBgm,
    stopBgm,
    playMe,
    playSe,

    blip()          { tone(900, 0.025, 'square', 0.018); },          // typewriter tick
    cursor()        { playSe('cursor',     () => tone(540, 0.045, 'square', 0.04), 0.42, 28); },
    select()        { playSe('select',     () => tone(740, 0.07, 'square', 0.05), 0.48); },
    cancel()        { playSe('cancel',     () => tone(360, 0.07, 'square', 0.04), 0.45); },
    bump()          { playSe('bump',       () => tone(120, 0.06, 'triangle', 0.05), 0.42, 240); },
    door()          { playSe('door_enter', () => tone(300, 0.12, 'triangle', 0.06, 0, 180), 0.52); },
    doorExit()      { playSe('door_exit',  () => tone(240, 0.12, 'triangle', 0.06, 0, 320), 0.52); },
    menuOpen()      { playSe('menu_open',  () => tone(620, 0.06, 'square', 0.04), 0.48); },
    exclaim()       { playSe('exclaim',    () => { tone(220, 0.1, 'sawtooth', 0.07); tone(220, 0.1, 'sawtooth', 0.07, 0.13); }, 0.52); },
    questReceived() { playMe('quest_received', () => jingle([523, 659, 784, 1047], 0.09)); },
    questComplete() { playMe('quest_complete', () => jingle([523, 659, 784, 1047, 1319], 0.1)); },
    itemGet()       { playMe('item_get',       () => jingle([659, 784, 1047], 0.09)); },
    saveChime()     { playMe('save',           () => jingle([784, 1047, 1319], 0.08)); },

    hit()       { noise(0.13, 0.12, 0, 1800); },
    superHit()  { noise(0.2, 0.16, 0, 1200); tone(120, 0.22, 'sawtooth', 0.08); },
    weakHit()   { noise(0.08, 0.06, 0, 2600); },
    statusFx()  { tone(330, 0.16, 'sine', 0.06, 0, 180); },
    statUp()    { jingle([392, 523, 659], 0.07, 'square', 0.05); },
    statDown()  { jingle([659, 523, 392], 0.07, 'square', 0.05); },
    faint()     { tone(420, 0.45, 'sawtooth', 0.09, 0, 55); },
    heal()      { playMe('heal',      () => jingle([523, 659, 784, 1047], 0.1)); },
    levelUp()   { jingle([523, 659, 784, 1047, 1319], 0.09); },
    evolve()    { jingle([392, 494, 587, 784, 988, 1175], 0.12, 'triangle', 0.07); },
    expTick()   { tone(1100, 0.03, 'square', 0.02); },

    thrown()    { tone(420, 0.25, 'sine', 0.06, 0, 980); },
    shake()     { tone(620, 0.05, 'square', 0.09); tone(340, 0.1, 'square', 0.07, 0.06); },
    catchClick(){ tone(1250, 0.1, 'square', 0.07); tone(620, 0.18, 'square', 0.05, 0.08); },
    breakout()  { noise(0.16, 0.12, 0, 2000); tone(500, 0.15, 'square', 0.05, 0, 300); },
    caught()    { playMe('pkmn_get',  () => jingle([784, 784, 880, 1047, 1319], 0.12)); },

    run()       { noise(0.22, 0.07, 0, 900); },
    encounter() { tone(220, 0.1, 'sawtooth', 0.07); tone(220, 0.1, 'sawtooth', 0.07, 0.13); },
    // Title-screen dragon roar: layered descending growls + a breathy rumble.
    roar() {
      tone(170, 0.75, 'sawtooth', 0.12, 0, 52);
      tone(96, 0.85, 'sawtooth', 0.1, 0.05, 38);
      tone(250, 0.3, 'square', 0.05, 0, 120);
      noise(0.8, 0.09, 0.05, 600);
      noise(0.35, 0.06, 0.55, 300);
    },
    badge()     { playMe('badge_get', () => jingle([523, 659, 784, 659, 784, 1047, 1319], 0.13, 'triangle', 0.08)); },
    buy()       { jingle([880, 1175], 0.08); },
  };
})();
