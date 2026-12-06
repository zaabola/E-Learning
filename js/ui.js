// ===== WILDVALE — input + UI layer (dialog, menus, screens, battle HUD) =====

const wait = ms => new Promise(r => setTimeout(r, ms));
const randInt = (lo, hi) => lo + Math.floor(Math.random() * (hi - lo + 1)); // inclusive

// ---------------- Input ----------------
const Input = (() => {
  const held = {};
  const pressed = {};
  const listeners = [];

  function mapKey(key) {
    switch (key) {
      case 'ArrowUp': case 'w': case 'W': return 'up';
      case 'ArrowDown': case 's': case 'S': return 'down';
      case 'ArrowLeft': case 'a': case 'A': return 'left';
      case 'ArrowRight': case 'd': case 'D': return 'right';
      case 'z': case 'Z': case ' ': return 'a';
      case 'x': case 'X': case 'Escape': case 'Backspace': return 'b';
      case 'Enter': return 'start';
      case 'm': case 'M': return 'mute';
      default: return null;
    }
  }

  // Shared entry point for keyboard AND touch controls — both produce the
  // exact same press/release semantics (held state + one-shot dispatch).
  function press(name) {
    held[name] = true;
    Sfx.unlock();
    if (name === 'mute') { UI.toast(Sfx.toggle() ? 'SOUND: ON' : 'SOUND: OFF'); return; }
    // A waiting async flow consumes the press first.
    for (let i = 0; i < listeners.length; i++) {
      const li = listeners[i];
      if (!li.keys || li.keys.includes(name)) {
        listeners.splice(i, 1);
        li.resolve(name);
        return;
      }
    }
    pressed[name] = true;
  }
  function release(name) {
    held[name] = false;
  }

  window.addEventListener('keydown', (e) => {
    if (e.target && (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'INPUT') && e.key !== 'Escape') return;
    const name = mapKey(e.key);
    if (!name) return;
    e.preventDefault();
    if (e.repeat) { held[name] = true; return; }
    press(name);
  });
  window.addEventListener('keyup', (e) => {
    const name = mapKey(e.key);
    if (name) release(name);
  });

  return {
    held,
    dirHeld() {
      for (const d of ['up', 'down', 'left', 'right']) if (held[d]) return d;
      return null;
    },
    consume(name) {
      if (pressed[name]) { pressed[name] = false; return true; }
      return false;
    },
    clearPressed() { for (const k of Object.keys(pressed)) pressed[k] = false; },
    waitButton(...keys) {
      return new Promise(resolve => listeners.push({ keys: keys.length ? keys : null, resolve }));
    },
    // Register a one-shot listener; returns an unsubscribe function.
    listen(keys, cb) {
      const li = { keys, resolve: cb };
      listeners.push(li);
      return () => { const i = listeners.indexOf(li); if (i >= 0) listeners.splice(i, 1); };
    },
    // Touch-control entry points (same semantics as keydown/keyup).
    press, release,
  };
})();

// ---------------- UI ----------------
const UI = (() => {
  const $ = id => document.getElementById(id);
  let dlg, dlgText, dlgArrow, dlgPortraitWrap, dlgPortrait, dlgName, menuLayer, fadeEl;

  let audioUnlockBound = false;
  function init() {
    dlg = $('dialog'); dlgText = $('dialog-text'); dlgArrow = $('dialog-arrow');
    dlgPortraitWrap = $('dialog-portrait-wrap');
    dlgPortrait = $('dialog-portrait');
    dlgName = $('dialog-name');
    menuLayer = $('menu-layer'); fadeEl = $('fade');
    if (!audioUnlockBound) {
      audioUnlockBound = true;
      window.addEventListener('pointerdown', () => {
        if (typeof Sfx !== 'undefined' && Sfx.unlock) Sfx.unlock();
      }, { passive: true });
    }
  }

  // Speaker profile map for portraits and badges (official Pokémon Void 90x90 & Trainer art)
  const SPEAKER_PROFILES = {
    'HICKORY':      { name: 'Prof. Hickory',   portrait: 'assets/portraits/prof.png' },
    'PROF':         { name: 'Prof. Hickory',   portrait: 'assets/portraits/prof.png' },
    'ADA':          { name: 'Prof. Hickory',   portrait: 'assets/portraits/prof.png' },
    'PECAN':        { name: 'Assistant Pecan', portrait: 'assets/portraits/pecan.png' },
    'MOM':          { name: 'Mom',             portrait: 'assets/portraits/mom.png' },
    'REX':          { name: 'Rival Ronan',     portrait: 'assets/portraits/rival.png' },
    'RONAN':        { name: 'Rival Ronan',     portrait: 'assets/portraits/rival.png' },
    'NYA':          { name: 'Rival Nya',       portrait: 'assets/portraits/nia.png' },
    'SEREN':        { name: 'Rival Seren',     portrait: 'assets/portraits/seren.png' },
    'CLARA':        { name: 'Leader Clara',    portrait: 'assets/trainers/leader_clara.png' },
    'MASON':        { name: 'Leader Clara',    portrait: 'assets/trainers/leader_clara.png' },
    'KAIA':         { name: 'Coach Kaia',      portrait: 'assets/trainers/student_f.png' },
    'ELLA':         { name: 'Host Ella',       portrait: 'assets/trainers/florist.png' },
    'KAYDEN':       { name: 'Kayden',          portrait: 'assets/portraits/kaden.png' },
    'LEO':          { name: 'Co-Host Leo',     portrait: 'assets/portraits/kaden.png' },
    'SAM':          { name: 'Scholar Sam',     portrait: 'assets/trainers/student_m.png' },
    'NURSE':        { name: 'Nurse Joyce',     portrait: 'assets/portraits/nurse.png' },
    'JOYCE':        { name: 'Nurse Joyce',     portrait: 'assets/portraits/nurse.png' },
    'CLERK':        { name: 'Clerk Otto',      portrait: 'assets/trainers/student_m.png' },
    'OTTO':         { name: 'Clerk Otto',      portrait: 'assets/trainers/student_m.png' },
    'TOMAS':        { name: 'Lab Aide Tomas',  portrait: 'assets/trainers/scientist.png' },
    'AIDE':         { name: 'Lab Aide Tomas',  portrait: 'assets/trainers/scientist.png' },
    'AIDE_TOMAS':   { name: 'Lab Aide Tomas',  portrait: 'assets/trainers/scientist.png' },
    'CAL':          { name: 'Scout Cal',       portrait: 'assets/trainers/schoolboy.png' },
    'MIRA':         { name: 'Picnicker Mira',  portrait: 'assets/trainers/lass.png' },
    'SIESTA':       { name: 'Rancher Siesta',  portrait: 'assets/trainers/herder.png' },
    'FOREST':       { name: 'Rancher Forest',  portrait: 'assets/trainers/farmer.png' },
    'HEIMSKUR':     { name: 'Heimskur',        portrait: 'assets/trainers/farmer.png' },
    'BORIS':        { name: 'Farmer Boris',    portrait: 'assets/trainers/farmer.png' },
    'FARMER_BORIS': { name: 'Farmer Boris',    portrait: 'assets/trainers/farmer.png' },
    'RYKER':        { name: 'Ryker',           portrait: 'assets/trainers/herder.png' },
    'YUI':          { name: 'Yui',             portrait: 'assets/trainers/florist.png' },
    'MAPLE':        { name: 'Maple',           portrait: 'assets/trainers/lass.png' },
    'DR_VANCE':     { name: 'Dr. Vance',       portrait: 'assets/trainers/scientist.png' },
    'VANCE':        { name: 'Dr. Vance',       portrait: 'assets/trainers/scientist.png' },
    'LUMI':         { name: 'Lumi',            portrait: 'assets/trainers/schoolboy.png' },
    'LILLIA':       { name: 'Lillia',          portrait: 'assets/portraits/rival_mom.png' },
    'LINDA':        { name: 'Linda',           portrait: 'assets/portraits/rival_mom.png' },
    'ZERYN':        { name: 'Zeryn',           portrait: 'assets/trainers/student_m.png' },
    'JINJOE':       { name: 'Jinjoe',          portrait: 'assets/trainers/student_f.png' },
    'DAISY':        { name: 'Daisy',           portrait: 'assets/trainers/lass.png' },
    'STEFAN':       { name: 'Stefan',          portrait: 'assets/trainers/kayden.png' },
    'SCHOLAR_TIM':  { name: 'Scholar Tim',     portrait: 'assets/trainers/student_m.png' },
    'TIM':          { name: 'Scholar Tim',     portrait: 'assets/trainers/student_m.png' },
    'RONAN_S_MOM':  { name: "Ronan's Mom",     portrait: 'assets/portraits/rival_mom.png' },
    'OLWEN':        { name: 'Olwen',           portrait: 'assets/portraits/rival_mom.png' },
    'RIVAL_MOM':    { name: "Ronan's Mom",     portrait: 'assets/portraits/rival_mom.png' },
    'MOTHER':       { name: "Ronan's Mom",     portrait: 'assets/portraits/rival_mom.png' },
  };

  // Creature thumbnail: real front sprite if loaded, else the drawn fallback.
  function creatureThumb(species, px, shiny) {
    const img = GameAssets.frontFor(species, shiny);
    if (img) {
      const el = document.createElement('img');
      el.src = img.src;
      el.style.cssText = `width:${px}px;height:${px}px;image-rendering:pixelated;object-fit:contain`;
      return el;
    }
    const cv = document.createElement('canvas');
    cv.width = 16; cv.height = 16;
    cv.getContext('2d').drawImage(Sprites.creature(species), 0, 0);
    cv.style.cssText = `width:${px}px;height:${px}px;image-rendering:pixelated`;
    return cv;
  }

  // Item icon HTML (empty string when no icon is available).
  function itemIconHtml(itemId) {
    const url = GameAssets.itemIconUrl(itemId);
    return url ? `<img src="${url}" class="item-icon" onerror="this.remove()" alt="">` : '';
  }

  // ----- dialog / typewriter -----
  async function say(rawText, opts = {}) {
    dlg.classList.remove('hidden');
    dlgArrow.classList.add('hidden');
    
    let displayText = rawText;
    let speakerName = opts.name || null;
    let speakerPortrait = opts.portrait || null;
    
    // Automatically detect Speaker tag (e.g. "HICKORY: Welcome to Drapalla!", "YOU: ...", "???: ...")
    const prefixMatch = rawText.match(/^([A-Za-z0-9_'. ?]{2,20}):\s*([\s\S]*)$/);
    if (prefixMatch) {
      const rawSpeaker = prefixMatch[1].trim();
      const normTag = rawSpeaker.toUpperCase().replace(/[^A-Z0-9]+/g, '_').replace(/^_|_$/g, '');
      const playerName = (typeof Game !== 'undefined' && Game.player && Game.player.avatar && Game.player.avatar.name)
        ? String(Game.player.avatar.name).trim()
        : 'YOU';
      const playerTag = playerName.toUpperCase().replace(/[^A-Z0-9]+/g, '_').replace(/^_|_$/g, '');
      if (rawSpeaker === '???') {
        speakerName = speakerName || '???';
        displayText = prefixMatch[2];
      } else if (normTag === 'YOU' || normTag === 'PLAYER' || (playerTag && normTag === playerTag)) {
        speakerName = speakerName || playerName || 'YOU';
        speakerPortrait = speakerPortrait || (typeof GameAssets !== 'undefined' && GameAssets.playerPortraitUrl
          ? GameAssets.playerPortraitUrl()
          : 'assets/portraits/player.png');
        displayText = prefixMatch[2];
      } else {
        const prof = SPEAKER_PROFILES[rawSpeaker.toUpperCase()] || SPEAKER_PROFILES[normTag];
        if (prof) {
          speakerName = speakerName || prof.name;
          speakerPortrait = speakerPortrait || prof.portrait;
          displayText = prefixMatch[2];
        }
      }
    }

    const hasPortrait = !!(speakerPortrait && dlgPortrait && dlgPortraitWrap);
    dlg.classList.toggle('no-portrait', !hasPortrait);
    if (hasPortrait) {
      dlgPortrait.src = speakerPortrait;
      dlgPortraitWrap.classList.remove('hidden');
    } else if (dlgPortraitWrap) {
      dlgPortraitWrap.classList.add('hidden');
    }

    if (speakerName && dlgName) {
      dlgName.textContent = speakerName;
      dlgName.classList.remove('hidden');
    } else if (dlgName) {
      dlgName.classList.add('hidden');
    }

    dlgText.textContent = '';
    let i = 0, skipped = false;
    const unsub = Input.listen(['a', 'b', 'start'], () => { skipped = true; });
    try {
      while (i < displayText.length) {
        if (skipped) { dlgText.textContent = displayText; break; }
        i += 2;
        dlgText.textContent = displayText.slice(0, i);
        if (i % 6 === 0) Sfx.blip();
        await wait(24);
      }
    } finally {
      unsub();
    }
    if (opts.noWait) { if (!opts.keep) hideDialog(); return; }
    dlgArrow.classList.remove('hidden');
    await Input.waitButton('a', 'b', 'start');
    Sfx.select();
    dlgArrow.classList.add('hidden');
    if (!opts.keep) hideDialog();
  }

  async function sayLines(lines, opts = {}) {
    for (let i = 0; i < lines.length; i++) {
      await say(lines[i], { ...opts, keep: opts.keep || i < lines.length - 1 });
    }
  }

  function setPrompt(text) {
    dlg.classList.remove('hidden');
    dlg.classList.add('no-portrait');
    dlgArrow.classList.add('hidden');
    if (dlgPortraitWrap) dlgPortraitWrap.classList.add('hidden');
    if (dlgName) dlgName.classList.add('hidden');
    dlgText.textContent = text;
  }

  function hideDialog() {
    dlg.classList.add('hidden');
    dlg.classList.add('no-portrait');
    dlgText.textContent = '';
    dlgArrow.classList.add('hidden');
    if (dlgPortraitWrap) dlgPortraitWrap.classList.add('hidden');
    if (dlgName) dlgName.classList.add('hidden');
  }

  // ----- generic menu -----
  // options: array of strings (or {label, dim}). opts: {style, cols, canCancel, startIdx}
  async function choose(options, opts = {}) {
    const box = document.createElement('div');
    box.className = 'menu gba-box' + (opts.cols === 2 ? ' grid-menu' : '');
    Object.assign(box.style, opts.style || { right: '14px', bottom: '126px' });
    const items = options.map(o => {
      const d = document.createElement('div');
      d.className = 'mi' + ((o && o.dim) ? ' dim' : '');
      d.textContent = typeof o === 'string' ? o : o.label;
      box.appendChild(d);
      return d;
    });
    menuLayer.appendChild(box);
    let idx = opts.startIdx || 0;
    const cols = opts.cols || 1;
    const paint = () => items.forEach((d, i) => d.classList.toggle('sel', i === idx));
    paint();
    try {
      while (true) {
        const k = await Input.waitButton('up', 'down', 'left', 'right', 'a', 'b', 'start');
        if (k === 'a' || k === 'start') { Sfx.select(); return idx; }
        if (k === 'b') {
          if (opts.canCancel === false) continue;
          Sfx.cancel(); return -1;
        }
        const n = options.length;
        let next = idx;
        if (cols === 1) {
          if (k === 'up') next = (idx - 1 + n) % n;
          if (k === 'down') next = (idx + 1) % n;
        } else {
          if (k === 'left' && idx % cols > 0) next = idx - 1;
          if (k === 'right' && idx % cols < cols - 1 && idx + 1 < n) next = idx + 1;
          if (k === 'up' && idx - cols >= 0) next = idx - cols;
          if (k === 'down' && idx + cols < n) next = idx + cols;
        }
        if (next !== idx) { idx = next; Sfx.cursor(); paint(); }
      }
    } finally {
      box.remove();
    }
  }

  async function yesNo(prompt) {
    if (prompt) await say(prompt, { noWait: true, keep: true });
    const r = await choose(['YES', 'NO'], { style: { right: '14px', bottom: '126px' } });
    hideDialog();
    return r === 0;
  }

  // ----- toast -----
  let toastTimer = null;
  function toast(text) {
    let t = document.getElementById('ui-toast');
    if (!t) {
      t = document.createElement('div');
      t.id = 'ui-toast';
      t.className = 'gba-box';
      Object.assign(t.style, {
        position: 'absolute', left: '12px', top: '12px', padding: '10px 14px',
        fontSize: '11px', zIndex: 95,
      });
      menuLayer.appendChild(t);
    }
    t.textContent = text;
    t.style.display = 'block';
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { t.style.display = 'none'; }, 1200);
  }

  // ----- fades / flashes -----
  function fadeOut(ms = 300) {
    fadeEl.classList.remove('flash');
    fadeEl.style.transition = `opacity ${ms}ms linear`;
    fadeEl.classList.add('on');
    return wait(ms + 30);
  }
  function fadeIn(ms = 300) {
    fadeEl.classList.remove('flash');
    fadeEl.style.transition = `opacity ${ms}ms linear`;
    fadeEl.classList.remove('on');
    return wait(ms + 30);
  }
  async function flashScreen(times = 3) {
    fadeEl.classList.add('flash');
    for (let i = 0; i < times; i++) {
      fadeEl.classList.add('on'); await wait(70);
      fadeEl.classList.remove('on'); await wait(70);
    }
    fadeEl.classList.remove('flash');
  }

  // ----- battle HUD -----
  function hpClass(frac) { return frac > 0.5 ? '' : frac > 0.2 ? 'mid' : 'low'; }

  function boxEls(side) {
    const root = $(side === 'player' ? 'player-box' : 'enemy-box');
    return {
      root,
      name: root.querySelector('.ib-name'),
      shiny: root.querySelector('.ib-shiny'),
      lv: root.querySelector('.ib-lv'),
      st: root.querySelector('.ib-status'),
      fill: root.querySelector('.hp-fill'),
      hpnum: root.querySelector('.ib-hpnum'),
      exp: root.querySelector('.exp-fill'),
    };
  }

  function setBox(side, c, opts = {}) {
    const e = boxEls(side);
    const wasHidden = e.root.classList.contains('hidden');
    e.root.classList.remove('hidden');
    if (opts.slide || wasHidden) {
      e.root.classList.remove('slide-enter');
      void e.root.offsetWidth;
      e.root.classList.add('slide-enter');
    }
    e.name.textContent = creatureName(c);
    if (e.shiny) e.shiny.classList.toggle('hidden', !c.shiny);
    e.lv.textContent = 'Lv' + c.level;
    setStatusChip(side, c.status);
    const frac = Math.max(0, c.hp / c.maxHp);
    e.fill.style.width = (frac * 100) + '%';
    e.fill.className = 'hp-fill ' + hpClass(frac);
    if (e.hpnum) e.hpnum.textContent = `${Math.max(0, c.hp)}/${c.maxHp}`;
    if (e.exp && side === 'player') e.exp.style.width = (expProgress(c) * 100) + '%';
  }

  function setStatusChip(side, status) {
    const e = boxEls(side);
    const rect = (status && GameAssets.STATUS_ICON_RECT && GameAssets.battleFx('type_status_icons'))
      ? GameAssets.STATUS_ICON_RECT[status]
      : null;
    if (rect) {
      e.st.className = `ib-status on px-icon st-${status}`;
      e.st.style.backgroundPosition = `${-rect.x * 2}px ${-rect.y * 2}px`;
      e.st.textContent = status;
    } else {
      e.st.className = 'ib-status' + (status ? ` on st-${status}` : '');
      e.st.style.backgroundPosition = '';
      e.st.textContent = status || '';
    }
  }

  // Trainer battles: show the opponent's team as ball icons, darkening each
  // one as it faints. Pass null (or a wild battle) to hide the row.
  function setEnemyBalls(party) {
    const row = document.querySelector('#enemy-box .ib-balls');
    if (!row) return;
    row.innerHTML = '';
    if (!party) return;
    const url = GameAssets.itemIconUrl('pokeball');
    for (const c of party) {
      const img = document.createElement('img');
      img.src = url;
      img.alt = '';
      if (c.hp <= 0) img.classList.add('down');
      row.appendChild(img);
    }
  }

  function hideBoxes() {
    $('player-box').classList.add('hidden');
    $('enemy-box').classList.add('hidden');
    setBattleAiPill(false);
  }

  function escHtml(str) {
    return String(str == null ? '' : str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  function setBattleAiPill(visible, focusConceptId = null) {
    let pill = document.getElementById('ai-battle-pill');
    if (!visible || typeof AITutor === 'undefined') {
      if (pill) pill.classList.add('hidden');
      return;
    }
    if (!pill) {
      pill = document.createElement('div');
      pill.id = 'ai-battle-pill';
      menuLayer.parentElement.appendChild(pill);
    }
    const st = AITutor.getStatus();
    const cid = (focusConceptId !== null && focusConceptId !== undefined)
      ? focusConceptId
      : (st.frontier_concept_id || 0);
    const cInfo = (st.concepts && st.concepts[cid]) || { short_title: `C${cid}`, mastery: 0.4 };
    const mPct = Math.round((cInfo.mastery || 0) * 100);
    const live = AITutor.isOnline();
    pill.innerHTML = `<span class="ai-dot ${live ? '' : 'offline'}"></span>` +
      `<span>${live ? '3-MODEL AI' : 'LOCAL AI'} &middot; C${cid} ${escHtml(cInfo.short_title || '')} ${mPct}% &middot; &#9733; ${st.badges_earned_count || 0}/5</span>`;
    pill.classList.remove('hidden');
  }

  // Tween HP from -> to over ~600ms.
  function animateHp(side, from, to, max) {
    const e = boxEls(side);
    return new Promise(res => {
      const dur = Math.min(900, 250 + Math.abs(from - to) * 14);
      const t0 = performance.now();
      function step(t) {
        const k = Math.min(1, (t - t0) / dur);
        const hp = Math.round(from + (to - from) * k);
        const frac = Math.max(0, hp / max);
        e.fill.style.width = (frac * 100) + '%';
        e.fill.className = 'hp-fill ' + hpClass(frac);
        if (e.hpnum) e.hpnum.textContent = `${Math.max(0, hp)}/${max}`;
        if (k < 1) requestAnimationFrame(step); else res();
      }
      requestAnimationFrame(step);
    });
  }

  function animateExp(fromFrac, toFrac) {
    const e = boxEls('player');
    return new Promise(res => {
      const dur = 500;
      const t0 = performance.now();
      function step(t) {
        const k = Math.min(1, (t - t0) / dur);
        e.exp.style.width = ((fromFrac + (toFrac - fromFrac) * k) * 100) + '%';
        if (k < 1) requestAnimationFrame(step); else res();
      }
      requestAnimationFrame(step);
    });
  }

  function typeBadgeStyle(typeName) {
    const s = (typeof VOID_TYPE_STYLE !== 'undefined' && VOID_TYPE_STYLE[typeName])
      ? VOID_TYPE_STYLE[typeName]
      : { bg: '#26344c', glow: '#6aa8d8', fg: '#eef6ff' };
    return `background:${s.bg};border-color:${s.glow};color:${s.fg}`;
  }

  // ----- Pokémon Void 2x2 Battle Command Panel (FIGHT / BAG / PARTY / RUN) -----
  function battleActionMenu(activeCreature) {
    return new Promise((resolve) => {
      setPrompt(`What will ${creatureName(activeCreature)} do?`);
      if (dlg) dlg.classList.add('battle-prompt-split');

      const box = document.createElement('div');
      box.className = 'void-battle-cmd';
      const defs = [
        { id: 'fight', label: 'FIGHT', glyph: '&#10022;' },
        { id: 'bag',   label: 'BAG',   icon: 'assets/items/potion.png' },
        { id: 'party', label: 'PARTY', icon: 'assets/items/poke-ball.png' },
        { id: 'run',   label: 'RUN',   glyph: '&#9664;' },
      ];
      let idx = 0;
      let closed = false;
      let unsub = null;

      const btns = defs.map((d, i) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = `vcmd-btn vcmd-${d.id}`;
        const icoHtml = d.icon
          ? `<img class="vcmd-ico" src="${d.icon}" alt="" onerror="this.style.display='none'" />`
          : `<span class="vcmd-glyph">${d.glyph}</span>`;
        b.innerHTML = `<span class="vcmd-arrow">&#9654;</span>${icoHtml}<span class="vcmd-lbl">${d.label}</span>`;
        b.onmouseenter = () => {
          if (closed || idx === i) return;
          idx = i; Sfx.cursor(); paint();
        };
        b.onclick = () => {
          if (closed) return;
          idx = i; Sfx.select(); finish(i);
        };
        box.appendChild(b);
        return b;
      });
      menuLayer.appendChild(box);

      function paint() {
        btns.forEach((b, i) => b.classList.toggle('sel', i === idx));
      }

      function finish(choice) {
        if (closed) return;
        closed = true;
        if (unsub) { unsub(); unsub = null; }
        if (dlg) dlg.classList.remove('battle-prompt-split');
        box.remove();
        resolve(choice);
      }

      function armInput() {
        if (closed) return;
        if (unsub) unsub();
        unsub = Input.listen(['up', 'down', 'left', 'right', 'a', 'start'], (k) => {
          unsub = null;
          if (closed) return;
          if (k === 'a' || k === 'start') { Sfx.select(); finish(idx); return; }
          let next = idx;
          if (k === 'left' && idx % 2 === 1) next = idx - 1;
          else if (k === 'right' && idx % 2 === 0) next = idx + 1;
          else if (k === 'up' && idx >= 2) next = idx - 2;
          else if (k === 'down' && idx < 2) next = idx + 2;
          if (next !== idx) { idx = next; Sfx.cursor(); paint(); }
          armInput();
        });
      }

      paint();
      armInput();
    });
  }

  // ----- Pokémon Void Battle Move Deck -----
  function moveMenu(c) {
    return new Promise((resolve) => {
      if (dlg) dlg.classList.remove('battle-prompt-split');
      hideDialog();

      const box = document.createElement('div');
      box.className = 'void-move-grid';
      const panel = document.createElement('div');
      panel.className = 'void-move-panel';
      panel.id = 'move-panel';
      menuLayer.appendChild(box);
      menuLayer.appendChild(panel);

      let idx = 0;
      let closed = false;
      let unsub = null;
      let noPpLocked = false;

      const items = c.moves.map((m, i) => {
        const mv = MOVES[m.id];
        const ts = (typeof VOID_TYPE_STYLE !== 'undefined' && VOID_TYPE_STYLE[mv.type])
          ? VOID_TYPE_STYLE[mv.type]
          : { bg: '#26344c', glow: '#6aa8d8', fg: '#eef6ff' };
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'vmove-btn' + (m.pp <= 0 ? ' depleted' : '');
        btn.style.setProperty('--mtype-glow', ts.glow);
        btn.style.setProperty('--mtype-bg', ts.bg);
        btn.innerHTML =
          `<span class="vm-top"><span class="vm-arrow">&#9654;</span><span class="vm-name">${escHtml(mv.name)}</span></span>` +
          `<span class="vm-meta"><span class="vm-type-tag" style="${typeBadgeStyle(mv.type)}">${escHtml(mv.type)}</span>` +
          `<span class="vm-pp">PP ${m.pp}/${m.maxPp}</span></span>`;
        btn.onmouseenter = () => {
          if (closed || idx === i) return;
          idx = i; Sfx.cursor(); paint();
        };
        btn.onclick = () => {
          if (closed || noPpLocked) return;
          idx = i;
          tryPick();
        };
        box.appendChild(btn);
        return btn;
      });

      function paint() {
        items.forEach((d, i) => d.classList.toggle('sel', i === idx));
        const m = c.moves[idx];
        const mv = MOVES[m.id];
        const catLbl = mv.cat === 'phys' ? 'PHYS' : mv.cat === 'spec' ? 'SPEC' : 'STAT';
        const pwrLbl = mv.power > 0 ? `PWR ${mv.power}` : 'EFFECT';
        panel.innerHTML =
          `<div class="vmp-head">` +
            `<span class="void-type-pill" style="${typeBadgeStyle(mv.type)}">${escHtml(mv.type)}</span>` +
            `<span class="vmp-cat">${catLbl}</span>` +
          `</div>` +
          `<div class="vmp-stats">` +
            `<span>${pwrLbl}</span>` +
            `<span class="${m.pp <= 2 ? 'vmp-lowpp' : ''}">PP ${m.pp}/${m.maxPp}</span>` +
          `</div>` +
          `<button type="button" id="vmp-back" class="vmp-back-btn">X: BACK</button>`;
        const backBtn = panel.querySelector('#vmp-back');
        if (backBtn) backBtn.onclick = () => { if (!closed) { Sfx.cancel(); finish(-1); } };
      }

      function finish(choice) {
        if (closed) return;
        closed = true;
        if (unsub) { unsub(); unsub = null; }
        box.remove();
        panel.remove();
        resolve(choice);
      }

      function tryPick() {
        if (c.moves[idx].pp <= 0) {
          Sfx.cancel();
          noPpLocked = true;
          panel.querySelector('.vmp-stats').innerHTML = '<span class="vmp-lowpp">No PP left!</span>';
          setTimeout(() => {
            noPpLocked = false;
            if (!closed) { paint(); armInput(); }
          }, 700);
          return;
        }
        Sfx.select();
        finish(idx);
      }

      function armInput() {
        if (closed || noPpLocked) return;
        if (unsub) unsub();
        unsub = Input.listen(['up', 'down', 'left', 'right', 'a', 'b', 'start'], (k) => {
          unsub = null;
          if (closed) return;
          if (k === 'b') { Sfx.cancel(); finish(-1); return; }
          if (k === 'a' || k === 'start') { tryPick(); return; }
          const n = items.length;
          let next = idx;
          if (k === 'left' && idx % 2 === 1) next = idx - 1;
          else if (k === 'right' && idx % 2 === 0 && idx + 1 < n) next = idx + 1;
          else if (k === 'up' && idx >= 2) next = idx - 2;
          else if (k === 'down' && idx + 2 < n) next = idx + 2;
          if (next !== idx) { idx = next; Sfx.cursor(); paint(); }
          armInput();
        });
      }

      paint();
      armInput();
    });
  }

  function partyIconEl(c) {
    const iUrl = GameAssets.iconUrl ? GameAssets.iconUrl(c.species) : null;
    if (iUrl) {
      const icon = document.createElement('div');
      icon.className = 'void-party-icon' + (c.hp <= 0 ? ' fainted' : '');
      icon.style.backgroundImage = `url('${iUrl}')`;
      if (c.shiny) icon.style.filter = 'drop-shadow(0 0 4px #ffd84a)';
      return icon;
    }
    return creatureThumb(c.species, 48, c.shiny);
  }

  // ----- party screen -----
  // mode: 'view' | 'switch' | 'target'  forced: can't cancel
  function partyScreen(opts = {}) {
    return new Promise((resolve) => {
      const party = Game.player.party;
      const scr = document.createElement('div');
      scr.className = 'full-screen void-screen';
      scr.innerHTML = `<div class="fs-title">${opts.title || 'PARTY'}</div>
        <div class="fs-foot"><span>${opts.forced ? 'Z / CLICK: choose' : 'Z / CLICK: choose &nbsp; X: back'}</span>${opts.forced ? '' : '<button type="button" class="fs-back-btn">BACK</button>'}</div>`;
      const list = document.createElement('div');
      scr.appendChild(list);
      menuLayer.appendChild(scr);

      let closed = false;
      let unsub = null;
      let idx = 0;

      function finish(val) {
        if (closed) return;
        closed = true;
        if (unsub) { unsub(); unsub = null; }
        scr.remove();
        resolve(val);
      }

      const backBtnP = scr.querySelector('.fs-back-btn');
      if (backBtnP) backBtnP.onclick = () => { if (!closed) { Sfx.cancel(); finish(-1); } };

      if (!party.length) {
        list.innerHTML = '<div style="font-size:12px;color:#9ab;padding:20px;line-height:1.8">Your party is empty.<br>Visit Prof. HICKORY\'s Solar Lab for your first partner!</div>';
        unsub = Input.listen(['a', 'b', 'start'], () => { Sfx.cancel(); finish(-1); });
        return;
      }

      function render() {
        list.innerHTML = '';
        party.forEach((c, i) => {
          const slot = document.createElement('div');
          slot.className = 'party-slot' + (i === idx ? ' sel' : '') + (c.hp <= 0 ? ' fainted' : '');
          slot.appendChild(partyIconEl(c));
          const frac = Math.max(0, c.hp / c.maxHp);
          const cls = frac > 0.5 ? '' : frac > 0.2 ? 'mid' : 'low';
          const stTag = c.hp <= 0 ? 'FNT' : c.status;
          const info = document.createElement('div');
          info.className = 'ps-info';
          info.innerHTML = `<div class="ps-name">${creatureName(c)}${c.shiny ? ' <span style="color:#ffd84a">&#9733;</span>' : ''} <span style="color:#9be4ff">Lv${c.level}</span>
              ${stTag ? `<span class="ps-st st-${stTag}">${stTag}</span>` : ''}</div>
            <div class="ps-hpline"><div class="ps-hptrack"><div class="ps-hpfill ${cls}" style="width:${frac * 100}%"></div></div>
            <span>${Math.max(0, c.hp)}/${c.maxHp}</span></div>`;
          slot.appendChild(info);
          slot.onmouseenter = () => { if (!closed && idx !== i) { idx = i; Sfx.cursor(); render(); } };
          slot.onclick = () => { if (!closed) { idx = i; Sfx.select(); finish(i); } };
          list.appendChild(slot);
        });
      }

      function armInput() {
        if (closed) return;
        if (unsub) unsub();
        unsub = Input.listen(['up', 'down', 'a', 'b', 'start'], (k) => {
          unsub = null;
          if (closed) return;
          if (k === 'up') { idx = (idx - 1 + party.length) % party.length; Sfx.cursor(); render(); armInput(); }
          else if (k === 'down') { idx = (idx + 1) % party.length; Sfx.cursor(); render(); armInput(); }
          else if (k === 'b') {
            if (opts.forced) { Sfx.cancel(); armInput(); return; }
            Sfx.cancel(); finish(-1);
          } else if (k === 'a' || k === 'start') {
            Sfx.select(); finish(idx);
          }
        });
      }

      render();
      armInput();
    });
  }

  // ----- bag screen -----
  // Returns itemId or null. opts: {inBattle}
  function bagScreen(opts = {}) {
    return new Promise((resolve) => {
      const entries = Object.entries(Game.player.bag).filter(([, n]) => n > 0);
      const scr = document.createElement('div');
      scr.className = 'full-screen void-screen';
      scr.innerHTML = `<div class="fs-title">BAG</div>
        <div class="fs-foot"><span>Z / CLICK: use &nbsp; X: back</span><button type="button" class="fs-back-btn">BACK</button></div>`;
      const list = document.createElement('div');
      const desc = document.createElement('div');
      desc.className = 'bag-desc';
      scr.appendChild(list); scr.appendChild(desc);
      menuLayer.appendChild(scr);

      let closed = false;
      let unsub = null;
      let idx = 0;

      function finish(val) {
        if (closed) return;
        closed = true;
        if (unsub) { unsub(); unsub = null; }
        scr.remove();
        resolve(val);
      }

      const backBtnB = scr.querySelector('.fs-back-btn');
      if (backBtnB) backBtnB.onclick = () => { if (!closed) { Sfx.cancel(); finish(null); } };

      if (!entries.length) {
        list.innerHTML = '<div style="font-size:12px;color:#9ab;padding:20px">The bag is empty.</div>';
        unsub = Input.listen(['a', 'b', 'start'], () => { Sfx.cancel(); finish(null); });
        return;
      }

      function render() {
        list.innerHTML = '';
        entries.forEach(([id, n], i) => {
          const row = document.createElement('div');
          row.className = 'bag-row' + (i === idx ? ' sel' : '');
          row.innerHTML = `<span>${itemIconHtml(id)}${ITEMS[id].name}</span><span>x${String(n).padStart(2, ' ')}</span>`;
          row.onmouseenter = () => { if (!closed && idx !== i) { idx = i; Sfx.cursor(); render(); } };
          row.onclick = () => { if (!closed) { idx = i; Sfx.select(); finish(entries[i][0]); } };
          list.appendChild(row);
        });
        desc.textContent = ITEMS[entries[idx][0]].desc;
      }

      function armInput() {
        if (closed) return;
        if (unsub) unsub();
        unsub = Input.listen(['up', 'down', 'a', 'b', 'start'], (k) => {
          unsub = null;
          if (closed) return;
          if (k === 'up') { idx = (idx - 1 + entries.length) % entries.length; Sfx.cursor(); render(); armInput(); }
          else if (k === 'down') { idx = (idx + 1) % entries.length; Sfx.cursor(); render(); armInput(); }
          else if (k === 'b') { Sfx.cancel(); finish(null); }
          else if (k === 'a' || k === 'start') { Sfx.select(); finish(entries[idx][0]); }
        });
      }

      render();
      armInput();
    });
  }

  // ----- shop -----
  async function shopScreen() {
    const scr = document.createElement('div');
    scr.className = 'full-screen void-screen';
    scr.innerHTML = `<div class="fs-title">POKE MART</div>
      <div class="money-chip gba-box">$<span id="shop-money"></span></div>
      <div class="fs-foot">Z: buy &nbsp; LEFT/RIGHT: qty &nbsp; X: leave</div>`;
    const list = document.createElement('div');
    const desc = document.createElement('div');
    desc.className = 'bag-desc';
    scr.appendChild(list); scr.appendChild(desc);
    menuLayer.appendChild(scr);

    let idx = 0, qty = 1;
    const render = () => {
      document.getElementById('shop-money').textContent = Game.player.money;
      list.innerHTML = '';
      SHOP_STOCK.forEach((id, i) => {
        const row = document.createElement('div');
        row.className = 'bag-row' + (i === idx ? ' sel' : '');
        const q = i === idx ? ` x${qty} = $${ITEMS[id].price * qty}` : '';
        row.innerHTML = `<span>${itemIconHtml(id)}${ITEMS[id].name}</span><span>$${ITEMS[id].price}${q}</span>`;
        list.appendChild(row);
      });
      desc.textContent = ITEMS[SHOP_STOCK[idx]].desc;
    };
    render();
    try {
      while (true) {
        const k = await Input.waitButton('up', 'down', 'left', 'right', 'a', 'b', 'start');
        if (k === 'up') { idx = (idx - 1 + SHOP_STOCK.length) % SHOP_STOCK.length; qty = 1; Sfx.cursor(); render(); }
        else if (k === 'down') { idx = (idx + 1) % SHOP_STOCK.length; qty = 1; Sfx.cursor(); render(); }
        else if (k === 'left') { qty = Math.max(1, qty - 1); Sfx.cursor(); render(); }
        else if (k === 'right') { qty = Math.min(99, qty + 1); Sfx.cursor(); render(); }
        else if (k === 'b') { Sfx.cancel(); return; }
        else if (k === 'a' || k === 'start') {
          const id = SHOP_STOCK[idx];
          const cost = ITEMS[id].price * qty;
          if (Game.player.money < cost) { Sfx.cancel(); toast('Not enough money!'); continue; }
          Game.player.money -= cost;
          Game.player.bag[id] = (Game.player.bag[id] || 0) + qty;
          Sfx.buy(); toast(`Bought ${qty} ${ITEMS[id].name}!`);
          qty = 1; render();
        }
      }
    } finally {
      scr.remove();
    }
  }

  // ----- starter choice (Prof. Void sprite + Void starter cards) -----
  function starterChoice() {
    return new Promise((resolve) => {
      const ids = ['bulbasaur', 'charmander', 'squirtle'];
      const scr = document.createElement('div');
      scr.className = 'full-screen void-screen';
      scr.innerHTML =
        `<div class="starter-prof-hdr">` +
          `<img class="starter-prof-img" src="assets/trainers/professor.png" alt="Professor" onerror="this.style.display='none'" />` +
          `<div class="starter-prof-txt">` +
            `<div class="fs-title" style="margin:0 0 6px">CHOOSE YOUR PARTNER!</div>` +
            `<div class="starter-prof-sub">Prof. HICKORY: Pick your Void research partner to begin your journey!</div>` +
          `</div>` +
        `</div>` +
        `<div id="starter-row"></div>` +
        `<div class="fs-foot">LEFT/RIGHT / CLICK: browse &nbsp; Z: choose &nbsp; X/ESC: back</div>`;
      menuLayer.appendChild(scr);

      const row = scr.querySelector('#starter-row');
      let idx = 1;
      let closed = false;
      let unsub = null;

      function finish(val) {
        if (closed) return;
        closed = true;
        if (unsub) { unsub(); unsub = null; }
        scr.remove();
        resolve(val);
      }

      const cards = ids.map((id, i) => {
        const sp = SPECIES[id];
        const card = document.createElement('div');
        card.className = 'starter-card';
        card.appendChild(creatureThumb(id, 96));
        const t = sp.types[0];
        card.insertAdjacentHTML('beforeend',
          `<div class="sc-name">${sp.name}</div>
           <div class="sc-type void-type-pill" style="${typeBadgeStyle(t)}">${t}</div>
           <div class="sc-blurb">${sp.blurb}</div>`);
        card.onmouseenter = () => { if (!closed && idx !== i) { idx = i; Sfx.cursor(); paint(); } };
        card.onclick = () => { if (!closed) { idx = i; Sfx.select(); finish(id); } };
        row.appendChild(card);
        return card;
      });

      function paint() { cards.forEach((c, i) => c.classList.toggle('sel', i === idx)); }

      function armInput() {
        if (closed) return;
        if (unsub) unsub();
        unsub = Input.listen(['left', 'right', 'a', 'b', 'start'], (k) => {
          unsub = null;
          if (closed) return;
          if (k === 'left') { idx = (idx + 2) % 3; Sfx.cursor(); paint(); armInput(); }
          else if (k === 'right') { idx = (idx + 1) % 3; Sfx.cursor(); paint(); armInput(); }
          else if (k === 'b') { Sfx.cancel(); finish(null); }
          else { Sfx.select(); finish(ids[idx]); }
        });
      }

      paint();
      armInput();
    });
  }

  // ----- save / import modals -----
  function saveModal(code) {
    return new Promise((resolve) => {
      const scr = document.createElement('div');
      scr.className = 'full-screen save-modal';
      scr.innerHTML = `
        <div class="ts-card save-void-card">
          <div class="ts-card-top">
            <div class="ts-tab ts-tab-ready">
              <img class="ts-badge-icon" src="assets/ui/quest/checked_icon.png" alt="" onerror="this.style.display='none'" />
              <span>SAVE CODE</span>
            </div>
            <div class="ts-model-pill">LOCAL + EXPORT</div>
          </div>
          <div class="save-void-desc">
            Copy this code somewhere safe. Use IMPORT CODE on the title screen to restore. (Also saved to this browser.)
          </div>
          <textarea class="save-void-textarea" readonly></textarea>
          <div class="save-void-foot">
            <span class="save-void-hint">ESC / X : CLOSE</span>
            <div class="save-void-actions">
              <button type="button" id="sm-copy" class="ts-btn ts-btn-primary save-void-btn">COPY CODE</button>
              <button type="button" id="sm-close" class="ts-btn save-void-btn">CLOSE</button>
            </div>
          </div>
        </div>
      `;
      const ta = scr.querySelector('textarea');
      ta.value = code;
      menuLayer.appendChild(scr);
      ta.focus(); ta.select();
      const unsub = Input.listen(['b'], () => done());
      function done() {
        unsub();
        Sfx.cancel();
        scr.remove();
        resolve();
      }
      scr.querySelector('#sm-copy').onclick = () => {
        ta.focus(); ta.select();
        let ok = false;
        try { ok = document.execCommand('copy'); } catch (e) { /* fall through */ }
        if (!ok && navigator.clipboard) navigator.clipboard.writeText(code).then(() => {}, () => {});
        Sfx.select();
        toast('Copied to clipboard!');
      };
      scr.querySelector('#sm-close').onclick = done;
    });
  }

  function importModal() {
    return new Promise((resolve) => {
      const scr = document.createElement('div');
      scr.className = 'full-screen save-modal';
      scr.innerHTML = `
        <div class="ts-card save-void-card">
          <div class="ts-card-top">
            <div class="ts-tab">
              <img class="ts-badge-icon" src="assets/ui/quest/ongoing_icon.png" alt="" onerror="this.style.display='none'" />
              <span>IMPORT SAVE CODE</span>
            </div>
            <div class="ts-model-pill">POKÉLEARN SAVE</div>
          </div>
          <div class="save-void-desc">
            Paste your save code below, then press LOAD to resume your adventure.
          </div>
          <textarea class="save-void-textarea" placeholder="Paste your save code here..."></textarea>
          <div class="save-void-foot">
            <span class="save-void-hint">ESC : CANCEL</span>
            <div class="save-void-actions">
              <button type="button" id="im-load" class="ts-btn ts-btn-primary save-void-btn">&#9654; LOAD</button>
              <button type="button" id="im-cancel" class="ts-btn save-void-btn">CANCEL</button>
            </div>
          </div>
        </div>
      `;
      const ta = scr.querySelector('textarea');
      menuLayer.appendChild(scr);
      ta.focus();
      const done = (val) => {
        unsub();
        scr.remove();
        resolve(val);
      };
      const unsub = Input.listen(['b'], () => { Sfx.cancel(); done(null); });
      scr.querySelector('#im-load').onclick = () => {
        const code = ta.value.trim();
        if (!code) { Sfx.cancel(); toast('Paste a save code first!'); ta.focus(); return; }
        Sfx.select();
        done(code);
      };
      scr.querySelector('#im-cancel').onclick = () => { Sfx.cancel(); done(null); };
    });
  }

  function _voidCharDir(body) {
    return body === 'ronan' ? 'Ronan' : (body === 'seren' ? 'Seren' : 'Nya');
  }

  function _paletteHex(entry) {
    const mid = entry && entry[1] ? entry[1][2] : 0x7a88b8;
    return '#' + (mid >>> 0).toString(16).padStart(6, '0');
  }

  function customizeModal() {
    return new Promise((resolve) => {
      const base = (typeof PlayerAvatar !== 'undefined')
        ? PlayerAvatar.get()
        : { body: 'nya', skin: 1, hair: 1, pose: 1, main: 0, secondary: 0, twoTone: false, name: 'TRAINER' };
      const bodies = (typeof PlayerAvatar !== 'undefined')
        ? PlayerAvatar.BODIES
        : [{ id: 'nya', label: 'NYA' }, { id: 'ronan', label: 'RONAN' }, { id: 'seren', label: 'SEREN' }];
      const voidData = (typeof VOID_PLAYER_ASSETS !== 'undefined') ? VOID_PLAYER_ASSETS : null;
      const palette = (voidData && Array.isArray(voidData.PALETTE)) ? voidData.PALETTE : [];
      const poses = (voidData && Array.isArray(voidData.POSES) && voidData.POSES.length)
        ? voidData.POSES
        : [{ id: 1, name: 'Normal' }, { id: 2, name: 'Clumsy' }, { id: 3, name: 'Sporadic' }];

      const DIRS = ['down', 'left', 'up', 'right'];
      const DIR_LABELS = { down: 'FRONT', left: 'LEFT', up: 'BACK', right: 'RIGHT' };
      const ANIM_MODES = [
        { view: 'overworld', label: 'WALK', speed: 190 },
        { view: 'run', label: 'RUN', speed: 120 },
        { view: 'fishing', label: 'FISH', speed: 240 },
      ];

      const draft = { ...base };
      let colorTarget = 'main'; // 'main' | 'secondary'
      let dirIdx = 0;
      let animIdx = 0;
      let walkFrame = 0;
      let lastWalk = -1;
      let rafId = null;
      let closed = false;

      const scr = document.createElement('div');
      scr.className = 'full-screen cust-modal';
      scr.innerHTML = `
        <div class="ts-card cust-void-card">
          <div class="ts-card-top">
            <div class="ts-tab">
              <img class="ts-badge-icon" src="assets/ui/quest/ongoing_icon.png" alt="" onerror="this.style.display='none'" />
              <span>CHARACTER STUDIO</span>
            </div>
            <div class="ts-model-pill">POKÉMON VOID · ${palette.length || 42} HAIR SHADES</div>
          </div>

          <div class="cust-grid">
            <div class="cust-preview-panel">
              <div class="cust-portrait-badge" title="Dialog Portrait (UI)">
                <canvas id="cm-portrait" class="cust-portrait-canvas" width="90" height="90"></canvas>
              </div>
              <div class="cust-plate-badge" title="Trainer Plate">
                <canvas id="cm-plate" class="cust-portrait-canvas" width="128" height="128"></canvas>
              </div>
              <canvas id="cm-front" class="cust-front-canvas" width="160" height="160"></canvas>
              <div class="cust-walk-strip">
                <canvas id="cm-walk" class="cust-walk-canvas" width="64" height="64"></canvas>
                <div class="cust-strip-btns">
                  <button type="button" id="cm-mode" class="cust-turn-btn">&#9654; <span id="cm-mode-lbl">WALK</span></button>
                  <button type="button" id="cm-turn" class="cust-turn-btn">&#8635; <span id="cm-dir-lbl">FRONT</span></button>
                </div>
              </div>
            </div>

            <div class="cust-controls">
              <div class="cust-two-col">
                <div class="cust-section">
                  <label class="cust-label" for="cm-name">TRAINER NAME</label>
                  <input type="text" id="cm-name" class="ts-title-input cust-name-input" maxlength="12" value="${escHtml(draft.name)}" placeholder="TRAINER" />
                </div>
                <div class="cust-section">
                  <div class="cust-label">CHARACTER</div>
                  <div id="cm-bodies" class="cust-body-row"></div>
                </div>
              </div>

              <div class="cust-two-col">
                <div class="cust-section">
                  <div class="cust-label">SKIN TONE</div>
                  <div id="cm-skins" class="cust-swatch-row"></div>
                </div>
                <div class="cust-section">
                  <div class="cust-label">HAIR STYLE</div>
                  <div id="cm-hairs" class="cust-swatch-row"></div>
                </div>
              </div>

              <div class="cust-section">
                <div class="cust-label">BATTLE POSE</div>
                <div id="cm-poses" class="cust-pose-row"></div>
              </div>

              <div class="cust-section cust-color-sec">
                <div class="cust-color-bar">
                  <span class="cust-label">HAIR COLOR</span>
                  <div class="cust-color-tabs">
                    <button type="button" id="cm-tab-main" class="cust-mini-tab active">MAIN</button>
                    <button type="button" id="cm-tab-sec" class="cust-mini-tab">ACCENT</button>
                    <label class="cust-2tone-chk"><input type="checkbox" id="cm-twotone" /> 2-TONE</label>
                  </div>
                  <span id="cm-color-name" class="cust-color-name">Original</span>
                </div>
                <div id="cm-palette" class="cust-palette-grid"></div>
              </div>
            </div>
          </div>

          <div class="cust-foot">
            <button type="button" id="cm-rand" class="ts-btn cust-btn">&#127922; RANDOM</button>
            <div class="cust-foot-right">
              <button type="button" id="cm-save" class="ts-btn ts-btn-primary cust-btn">&#10004; SAVE</button>
              <button type="button" id="cm-cancel" class="ts-btn cust-btn">CANCEL</button>
            </div>
          </div>
        </div>
      `;
      menuLayer.appendChild(scr);

      const frontCv = scr.querySelector('#cm-front');
      const portCv = scr.querySelector('#cm-portrait');
      const plateCv = scr.querySelector('#cm-plate');
      const walkCv = scr.querySelector('#cm-walk');
      const fCtx = frontCv.getContext('2d');
      const pCtx = portCv.getContext('2d');
      const plCtx = plateCv.getContext('2d');
      const wCtx = walkCv.getContext('2d');
      const nameEl = scr.querySelector('#cm-name');
      const dirLbl = scr.querySelector('#cm-dir-lbl');
      const modeLbl = scr.querySelector('#cm-mode-lbl');
      const bodiesEl = scr.querySelector('#cm-bodies');
      const skinsEl = scr.querySelector('#cm-skins');
      const hairsEl = scr.querySelector('#cm-hairs');
      const posesEl = scr.querySelector('#cm-poses');
      const paletteEl = scr.querySelector('#cm-palette');
      const colorNameEl = scr.querySelector('#cm-color-name');
      const tabMainBtn = scr.querySelector('#cm-tab-main');
      const tabSecBtn = scr.querySelector('#cm-tab-sec');
      const twoToneChk = scr.querySelector('#cm-twotone');

      function drawWalk() {
        if (closed) return;
        const dir = DIRS[dirIdx];
        const mode = ANIM_MODES[animIdx];
        const row = (typeof CHAR_ROW !== 'undefined' && CHAR_ROW[dir] !== undefined) ? CHAR_ROW[dir] : 0;
        const sheet = (typeof GameAssets !== 'undefined' && GameAssets.customComposite)
          ? GameAssets.customComposite(mode.view, draft, drawPreviews)
          : null;
        wCtx.imageSmoothingEnabled = false;
        wCtx.clearRect(0, 0, 64, 64);
        if (sheet) {
          const fw = sheet.width / 4;
          const fh = sheet.height / 4;
          const scale = Math.min(64 / fw, 64 / fh);
          const dw = Math.round(fw * scale);
          const dh = Math.round(fh * scale);
          wCtx.drawImage(sheet, walkFrame * fw, row * fh, fw, fh, (64 - dw) / 2, (64 - dh) / 2, dw, dh);
        } else if (typeof Sprites !== 'undefined') {
          wCtx.drawImage(Sprites.human('player', dir), 16, 12, 32, 40);
        }
      }

      function drawPreviews() {
        if (closed) return;
        const front = (typeof GameAssets !== 'undefined' && GameAssets.customComposite)
          ? GameAssets.customComposite('front', draft, drawPreviews)
          : null;
        fCtx.imageSmoothingEnabled = false;
        fCtx.clearRect(0, 0, 160, 160);
        if (front) {
          fCtx.drawImage(front, 0, 0, 160, 160);
        } else if (typeof Sprites !== 'undefined') {
          fCtx.drawImage(Sprites.human('player', 'down'), 32, 16, 96, 128);
        }

        const port = (typeof GameAssets !== 'undefined' && GameAssets.customComposite)
          ? GameAssets.customComposite('portrait', draft, drawPreviews)
          : null;
        pCtx.imageSmoothingEnabled = false;
        pCtx.clearRect(0, 0, 90, 90);
        if (port) pCtx.drawImage(port, 0, 0, 90, 90);

        const plate = (typeof GameAssets !== 'undefined' && GameAssets.customComposite)
          ? GameAssets.customComposite('plate', draft, drawPreviews)
          : null;
        plCtx.imageSmoothingEnabled = false;
        plCtx.clearRect(0, 0, 128, 128);
        if (plate) plCtx.drawImage(plate, 0, 0, 128, 128);

        drawWalk();
      }

      function refreshControls() {
        const cDir = _voidCharDir(draft.body);
        bodiesEl.innerHTML = bodies.map(b =>
          `<button type="button" data-body="${b.id}" class="ts-btn ts-btn-sm ${draft.body === b.id ? 'ts-btn-primary' : ''}">${b.label}</button>`
        ).join('');
        bodiesEl.querySelectorAll('button').forEach(btn => {
          btn.onclick = () => {
            if (draft.body === btn.dataset.body) return;
            draft.body = btn.dataset.body;
            Sfx.cursor();
            refreshControls();
            drawPreviews();
          };
        });

        skinsEl.innerHTML = [1, 2, 3, 4].map(n =>
          `<button type="button" data-skin="${n}" class="cust-swatch ${draft.skin === n ? 'active' : ''}" title="Skin ${n}">` +
            `<img src="assets/player-assets/${cDir}/skin_ui/${n}.png" alt="${n}" onerror="this.onerror=null;this.src='assets/custom/${draft.body}/skin_ui/${n}.png'" />` +
          `</button>`
        ).join('');
        skinsEl.querySelectorAll('button').forEach(btn => {
          btn.onclick = () => {
            draft.skin = Number(btn.dataset.skin);
            Sfx.cursor();
            refreshControls();
            drawPreviews();
          };
        });

        hairsEl.innerHTML = [1, 2, 3, 4].map(n =>
          `<button type="button" data-hair="${n}" class="cust-swatch ${draft.hair === n ? 'active' : ''}" title="Hair ${n}">` +
            `<img src="assets/player-assets/${cDir}/hair_ui/${n}.png" alt="${n}" onerror="this.onerror=null;this.src='assets/custom/${draft.body}/hair_ui/${n}.png'" />` +
          `</button>`
        ).join('');
        hairsEl.querySelectorAll('button').forEach(btn => {
          btn.onclick = () => {
            draft.hair = Number(btn.dataset.hair);
            Sfx.cursor();
            refreshControls();
            drawPreviews();
          };
        });

        posesEl.innerHTML = poses.map(p =>
          `<button type="button" data-pose="${p.id}" class="ts-btn ts-btn-sm cust-pose-btn ${draft.pose === p.id ? 'ts-btn-primary' : ''}">${escHtml(p.name.toUpperCase())}</button>`
        ).join('');
        posesEl.querySelectorAll('button').forEach(btn => {
          btn.onclick = () => {
            draft.pose = Number(btn.dataset.pose);
            Sfx.cursor();
            refreshControls();
            drawPreviews();
          };
        });

        twoToneChk.checked = !!draft.twoTone;
        tabMainBtn.classList.toggle('active', colorTarget === 'main');
        tabSecBtn.classList.toggle('active', colorTarget === 'secondary');
        tabSecBtn.classList.toggle('dim', !draft.twoTone);
        const curIdx = colorTarget === 'secondary' ? draft.secondary : draft.main;
        colorNameEl.textContent = curIdx > 0 && palette[curIdx - 1] ? palette[curIdx - 1][0] : 'Original';

        let chips = `<button type="button" data-cidx="0" class="cust-color-chip cust-color-orig ${curIdx === 0 ? 'active' : ''}" title="Original Hair Color">ORIG</button>`;
        for (let i = 0; i < palette.length; i++) {
          const idx = i + 1;
          const entry = palette[i];
          const hex = _paletteHex(entry);
          chips += `<button type="button" data-cidx="${idx}" class="cust-color-chip ${curIdx === idx ? 'active' : ''}" style="background:${hex}" title="${escHtml(entry[0])}"></button>`;
        }
        paletteEl.innerHTML = chips;
        paletteEl.querySelectorAll('button').forEach(btn => {
          btn.onclick = () => {
            const val = Number(btn.dataset.cidx);
            if (colorTarget === 'secondary') {
              draft.secondary = val;
              if (val > 0) draft.twoTone = true;
            } else {
              draft.main = val;
            }
            Sfx.cursor();
            refreshControls();
            drawPreviews();
          };
        });
      }

      tabMainBtn.onclick = () => {
        colorTarget = 'main';
        Sfx.cursor();
        refreshControls();
      };
      tabSecBtn.onclick = () => {
        colorTarget = 'secondary';
        draft.twoTone = true;
        if (!draft.secondary) draft.secondary = draft.main || 18;
        Sfx.cursor();
        refreshControls();
        drawPreviews();
      };
      twoToneChk.onchange = () => {
        draft.twoTone = !!twoToneChk.checked;
        if (!draft.twoTone && colorTarget === 'secondary') colorTarget = 'main';
        if (draft.twoTone && !draft.secondary) draft.secondary = draft.main ? ((draft.main % Math.max(1, palette.length)) + 1) : 18;
        Sfx.cursor();
        refreshControls();
        drawPreviews();
      };

      function done(result) {
        if (closed) return;
        closed = true;
        if (rafId !== null) cancelAnimationFrame(rafId);
        unsub();
        scr.remove();
        Input.clearPressed();
        resolve(result);
      }

      const unsub = Input.listen(['b'], () => { Sfx.cancel(); done(null); });

      scr.querySelector('#cm-mode').onclick = () => {
        animIdx = (animIdx + 1) % ANIM_MODES.length;
        if (modeLbl) modeLbl.textContent = ANIM_MODES[animIdx].label;
        Sfx.cursor();
        drawWalk();
      };

      scr.querySelector('#cm-turn').onclick = () => {
        dirIdx = (dirIdx + 1) % DIRS.length;
        if (dirLbl) dirLbl.textContent = DIR_LABELS[DIRS[dirIdx]];
        Sfx.cursor();
        drawWalk();
      };

      scr.querySelector('#cm-rand').onclick = () => {
        draft.body = bodies[randInt(0, bodies.length - 1)].id;
        draft.skin = randInt(1, 4);
        draft.hair = randInt(1, 4);
        draft.pose = randInt(1, poses.length);
        draft.main = palette.length ? randInt(0, palette.length) : 0;
        draft.twoTone = palette.length > 0 && Math.random() < 0.35;
        draft.secondary = draft.twoTone ? randInt(1, palette.length) : 0;
        Sfx.cursor();
        refreshControls();
        drawPreviews();
      };

      scr.querySelector('#cm-save').onclick = () => {
        draft.name = nameEl.value;
        const saved = (typeof PlayerAvatar !== 'undefined') ? PlayerAvatar.set(draft) : { ...draft };
        if (typeof GameAssets !== 'undefined' && GameAssets.customComposite) {
          for (const v of ['front', 'overworld', 'run', 'back', 'portrait', 'plate', 'portrait2']) {
            GameAssets.customComposite(v, saved);
          }
        }
        Sfx.statUp();
        toast(`Saved ${saved.name} (${saved.body.toUpperCase()})!`);
        done(saved);
      };

      scr.querySelector('#cm-cancel').onclick = () => { Sfx.cancel(); done(null); };

      refreshControls();
      drawPreviews();

      function tick(ts) {
        if (closed) return;
        const f = Math.floor(ts / ANIM_MODES[animIdx].speed) % 4;
        if (f !== lastWalk) {
          lastWalk = f;
          walkFrame = f;
          drawWalk();
        }
        rafId = requestAnimationFrame(tick);
      }
      rafId = requestAnimationFrame(tick);
    });
  }

  // Verified fast-travel spawn spots for playable Void hubs.
  const REGION_TRAVEL_DEST = {
    hometown:    { map: 'hometown',    x: 34, y: 37, facing: 'up' },
    lab_grounds: { map: 'lab_grounds', x: 23, y: 17, facing: 'up' },
    route1:      { map: 'route1',      x: 18, y: 26, facing: 'right' },
    stonegate:   { map: 'stonegate',   x: 38, y: 22, facing: 'up' },
  };
  const MAP_TO_REGION_SLUG = {
    hometown: 'saudade-town', bedroom: 'saudade-town', house: 'saudade-town',
    rexhouse: 'saudade-town', seren_house: 'saudade-town', radio_studio: 'saudade-town',
    saudade_h1: 'saudade-town', saudade_h2: 'saudade-town', saudade_h3: 'saudade-town',
    old_gym: 'saudade-town',
    lab_grounds: 'eventide-forest', lab: 'eventide-forest',
    route1: 'route-1',
    stonegate: 'limerico-town', healstone: 'limerico-town', shop1: 'limerico-town',
    study_library: 'limerico-town', gym: 'limerico-town',
    limerico_barn: 'limerico-town', limerico_h1: 'limerico-town', limerico_h2: 'limerico-town',
    limerico_h3: 'limerico-town', limerico_h4: 'limerico-town',
  };

  function regionMapScreen(opts = {}) {
    return new Promise((resolve) => {
      const regions = (typeof VOID_REGION !== 'undefined' && Array.isArray(VOID_REGION)) ? VOID_REGION : [];
      const catalog = (typeof VOID_MAP_CATALOG !== 'undefined' && Array.isArray(VOID_MAP_CATALOG)) ? VOID_MAP_CATALOG : [];
      const curMap = opts.current || ((typeof Game !== 'undefined' && Game.player) ? Game.player.map : 'hometown');
      const curRegionSlug = MAP_TO_REGION_SLUG[curMap] || 'saudade-town';

      let viewMode = 'region'; // 'region' | 'area'
      let selectedSlug = (catalog.find(c => c.overworldMapId === curMap) || catalog[0] || {}).slug || 'saudade-town';
      let selectedRegionSlug = curRegionSlug;
      let zoom = 1;
      const zoomRef = { current: 1 };
      const dragRef = { current: null };
      const suppressClick = { current: false };
      let closed = false;

      const scr = document.createElement('div');
      scr.className = 'full-screen region-modal';
      scr.innerHTML = `
        <div class="ts-card region-void-card">
          <div class="ts-card-top region-topbar">
            <div class="ts-tab">
              <img class="ts-badge-icon" src="assets/ui/quest/ongoing_icon.png" alt="" onerror="this.style.display='none'" />
              <span>DRAPALLA REGION ATLAS</span>
            </div>
            <div class="region-top-controls">
              <button type="button" id="rm-mode-region" class="ts-btn ts-btn-sm region-mode-btn ts-btn-primary">OVERVIEW</button>
              <button type="button" id="rm-mode-area" class="ts-btn ts-btn-sm region-mode-btn">AREA MAP</button>
              <button type="button" id="rm-zoom-out" class="cust-turn-btn" title="Zoom Out">-</button>
              <span id="rm-zoom-lbl" class="region-zoom-lbl">100%</span>
              <button type="button" id="rm-zoom-in" class="cust-turn-btn" title="Zoom In">+</button>
              <button type="button" id="rm-zoom-reset" class="cust-turn-btn" title="Reset Zoom">1:1</button>
              <button type="button" id="rm-close" class="cust-turn-btn region-close-btn">CLOSE</button>
            </div>
          </div>

          <div class="region-layout">
            <div id="rm-viewport" class="region-viewport">
              <div id="rm-stage" class="region-stage">
                <img id="rm-img" class="region-img" alt="Drapalla Region" />
                <svg id="rm-svg" class="region-svg" viewBox="0 0 480 320" preserveAspectRatio="none"></svg>
                <div id="rm-pin" class="region-pin" title="You are here">HERE</div>
              </div>
            </div>

            <div class="region-sidebar">
              <div id="rm-detail" class="region-detail">
                <div class="region-detail-head">
                  <div id="rm-d-title" class="region-d-title">SAUDADE TOWN</div>
                  <span id="rm-d-concept" class="region-d-concept"></span>
                </div>
                <div id="rm-d-desc" class="region-d-desc"></div>
                <div class="region-d-actions">
                  <button type="button" id="rm-inspect" class="ts-btn ts-btn-sm">INSPECT AREA</button>
                  <button type="button" id="rm-travel" class="ts-btn ts-btn-sm ts-btn-primary hidden">TRAVEL HERE</button>
                </div>
              </div>
              <div id="rm-list" class="region-list"></div>
            </div>
          </div>
        </div>
      `;
      menuLayer.appendChild(scr);

      const viewport = scr.querySelector('#rm-viewport');
      const stage = scr.querySelector('#rm-stage');
      const imgEl = scr.querySelector('#rm-img');
      const svgEl = scr.querySelector('#rm-svg');
      const pinEl = scr.querySelector('#rm-pin');
      const zoomLbl = scr.querySelector('#rm-zoom-lbl');
      const modeRegionBtn = scr.querySelector('#rm-mode-region');
      const modeAreaBtn = scr.querySelector('#rm-mode-area');
      const dTitle = scr.querySelector('#rm-d-title');
      const dConcept = scr.querySelector('#rm-d-concept');
      const dDesc = scr.querySelector('#rm-d-desc');
      const inspectBtn = scr.querySelector('#rm-inspect');
      const travelBtn = scr.querySelector('#rm-travel');
      const listEl = scr.querySelector('#rm-list');

      // Base fit dimensions inside the ~428x382 viewport
      let baseW = 420;
      let baseH = 280;

      function updateStageSize() {
        const w = Math.round(baseW * zoom);
        const h = Math.round(baseH * zoom);
        stage.style.width = w + 'px';
        stage.style.height = h + 'px';
        zoomLbl.textContent = Math.round(zoom * 100) + '%';
      }

      function zoomAt(nextZoom, clientX, clientY) {
        const prev = zoom;
        const clamped = Math.max(0.8, Math.min(4, nextZoom));
        if (Math.abs(clamped - prev) < 0.005) return;
        const rect = viewport.getBoundingClientRect();
        const ox = clientX !== undefined ? (clientX - rect.left) : rect.width / 2;
        const oy = clientY !== undefined ? (clientY - rect.top) : rect.height / 2;
        const relX = (viewport.scrollLeft + ox) / (baseW * prev);
        const relY = (viewport.scrollTop + oy) / (baseH * prev);
        zoom = clamped;
        zoomRef.current = clamped;
        updateStageSize();
        viewport.scrollLeft = Math.max(0, relX * baseW * zoom - ox);
        viewport.scrollTop = Math.max(0, relY * baseH * zoom - oy);
      }

      // Wire VoidMapGestures for pointer drag + multi-touch pinch
      const gestures = (typeof VoidMapGestures === 'function')
        ? VoidMapGestures({
            dragRef,
            suppressClick,
            zoomRef,
            zoomAt,
            setDragging: (on) => viewport.classList.toggle('dragging', !!on),
          })
        : null;

      if (gestures) {
        viewport.addEventListener('pointerdown', gestures.startDrag);
        viewport.addEventListener('pointermove', gestures.moveDrag);
        viewport.addEventListener('pointerup', gestures.endDrag);
        viewport.addEventListener('pointercancel', gestures.endDrag);
      }

      function onWheel(e) {
        e.preventDefault();
        const factor = e.deltaY < 0 ? 1.18 : 1 / 1.18;
        zoomAt(zoom * factor, e.clientX, e.clientY);
      }
      viewport.addEventListener('wheel', onWheel, { passive: false });

      function selectedEntry() {
        return catalog.find(c => c.slug === selectedSlug)
          || catalog.find(c => c.regionSlug === selectedRegionSlug)
          || null;
      }

      function placeCurrentPin() {
        if (viewMode !== 'region') { pinEl.classList.add('hidden'); return; }
        const pathEl = svgEl.querySelector(`path[data-rslug="${curRegionSlug}"]`);
        if (pathEl && typeof pathEl.getBBox === 'function') {
          try {
            const b = pathEl.getBBox();
            if (b.width > 0 || b.height > 0) {
              pinEl.style.left = (((b.x + b.width / 2) / 480) * 100) + '%';
              pinEl.style.top = (((b.y + b.height / 2) / 320) * 100) + '%';
              pinEl.classList.remove('hidden');
              return;
            }
          } catch (e) { /* fallback */ }
        }
        pinEl.classList.add('hidden');
      }

      function buildRegionSvg() {
        svgEl.innerHTML = regions.map(r => {
          const cls = ['region-poly'];
          if (r.slug === selectedRegionSlug) cls.push('active');
          if (r.slug === curRegionSlug) cls.push('current');
          return `<path data-rslug="${escHtml(r.slug)}" d="${escHtml(r.path)}" class="${cls.join(' ')}"><title>${escHtml(r.name)}</title></path>`;
        }).join('');
        svgEl.querySelectorAll('path').forEach(p => {
          p.addEventListener('click', () => {
            if (suppressClick.current) { suppressClick.current = false; return; }
            const rslug = p.dataset.rslug;
            selectedRegionSlug = rslug;
            const match = catalog.find(c => c.regionSlug === rslug && c.overworldMapId)
              || catalog.find(c => c.regionSlug === rslug);
            if (match) selectedSlug = match.slug;
            else selectedSlug = '__region__' + rslug;
            Sfx.cursor();
            renderState();
          });
        });
      }

      function renderDetailAndList() {
        const entry = selectedEntry();
        const regNode = regions.find(r => r.slug === selectedRegionSlug);
        dTitle.textContent = entry ? entry.name : (regNode ? regNode.name.toUpperCase() : 'DRAPALLA');
        dConcept.textContent = entry ? entry.concept : 'Void Region Landmark';
        dDesc.textContent = entry
          ? entry.summary
          : `${regNode ? regNode.name : 'This landmark'} appears across the Drapalla Region overview. Select any starred HUB to travel there!`;

        inspectBtn.textContent = viewMode === 'area' ? 'REGION OVERVIEW' : 'VIEW AREA ART';
        inspectBtn.disabled = !entry;
        inspectBtn.classList.toggle('dim', !entry);

        const destId = entry && entry.overworldMapId;
        if (destId && REGION_TRAVEL_DEST[destId]) {
          travelBtn.classList.remove('hidden');
          travelBtn.textContent = destId === curMap ? 'ALREADY HERE' : 'TRAVEL HERE';
          travelBtn.disabled = (destId === curMap);
        } else {
          travelBtn.classList.add('hidden');
        }

        listEl.innerHTML = catalog.map(c => {
          const isHub = !!c.overworldMapId;
          const isCur = c.overworldMapId && c.overworldMapId === curMap;
          const isSel = c.slug === selectedSlug;
          return `<button type="button" data-slug="${escHtml(c.slug)}" class="region-item ${isSel ? 'active' : ''} ${isHub ? 'hub' : ''}">` +
            `<span class="region-item-name">${escHtml(c.name)}</span>` +
            (isCur ? `<span class="region-pill cur">HERE</span>` : (isHub ? `<span class="region-pill hub">&#9733; HUB</span>` : `<span class="region-pill">ART</span>`)) +
          `</button>`;
        }).join('');
        listEl.querySelectorAll('button').forEach(btn => {
          btn.onclick = () => {
            const c = catalog.find(x => x.slug === btn.dataset.slug);
            if (!c) return;
            selectedSlug = c.slug;
            selectedRegionSlug = c.regionSlug || 'drapalla-region';
            Sfx.cursor();
            if (viewMode === 'area') loadMapImage();
            renderDetailAndList();
            highlightSvg();
          };
        });
      }

      function highlightSvg() {
        svgEl.querySelectorAll('path').forEach(p => {
          p.classList.toggle('active', p.dataset.rslug === selectedRegionSlug);
          p.classList.toggle('current', p.dataset.rslug === curRegionSlug);
        });
      }

      function loadMapImage() {
        const entry = selectedEntry();
        const url = (viewMode === 'area' && entry)
          ? `assets/maps/void/${entry.file}`
          : 'assets/maps/void/drapalla-region.png';
        svgEl.classList.toggle('hidden', viewMode !== 'region');
        if (viewMode === 'region') {
          baseW = 420; baseH = 280;
          updateStageSize();
        }
        imgEl.onload = () => {
          if (viewMode === 'area' && imgEl.naturalWidth && imgEl.naturalHeight) {
            const fit = Math.min(420 / imgEl.naturalWidth, 350 / imgEl.naturalHeight);
            baseW = Math.max(240, Math.round(imgEl.naturalWidth * fit));
            baseH = Math.max(160, Math.round(imgEl.naturalHeight * fit));
          } else {
            baseW = 420; baseH = 280;
          }
          updateStageSize();
          placeCurrentPin();
        };
        imgEl.src = url;
      }

      function renderState() {
        modeRegionBtn.classList.toggle('ts-btn-primary', viewMode === 'region');
        modeAreaBtn.classList.toggle('ts-btn-primary', viewMode === 'area');
        loadMapImage();
        highlightSvg();
        renderDetailAndList();
        placeCurrentPin();
      }

      function done(dest) {
        if (closed) return;
        closed = true;
        viewport.removeEventListener('wheel', onWheel);
        unsub();
        scr.remove();
        Input.clearPressed();
        resolve(dest || null);
      }

      const unsub = Input.listen(['b'], () => { Sfx.cancel(); done(null); });
      scr.querySelector('#rm-close').onclick = () => { Sfx.cancel(); done(null); };
      scr.querySelector('#rm-zoom-in').onclick = () => { Sfx.cursor(); zoomAt(zoom * 1.3); };
      scr.querySelector('#rm-zoom-out').onclick = () => { Sfx.cursor(); zoomAt(zoom / 1.3); };
      scr.querySelector('#rm-zoom-reset').onclick = () => {
        Sfx.cursor();
        zoom = 1; zoomRef.current = 1;
        updateStageSize();
        viewport.scrollLeft = 0; viewport.scrollTop = 0;
      };
      modeRegionBtn.onclick = () => {
        if (viewMode === 'region') return;
        viewMode = 'region';
        zoom = 1; zoomRef.current = 1;
        Sfx.cursor();
        renderState();
      };
      modeAreaBtn.onclick = () => {
        if (viewMode === 'area') return;
        if (!selectedEntry() && catalog.length) selectedSlug = catalog[0].slug;
        viewMode = 'area';
        zoom = 1; zoomRef.current = 1;
        Sfx.cursor();
        renderState();
      };
      inspectBtn.onclick = () => {
        viewMode = viewMode === 'area' ? 'region' : 'area';
        zoom = 1; zoomRef.current = 1;
        Sfx.select();
        renderState();
      };
      travelBtn.onclick = () => {
        const entry = selectedEntry();
        const dest = entry && REGION_TRAVEL_DEST[entry.overworldMapId];
        if (!dest || dest.map === curMap) return;
        Sfx.select();
        done(dest);
      };

      buildRegionSvg();
      renderState();
    });
  }

  function trainerCardScreen() {
    return new Promise((resolve) => {
      const scr = document.createElement('div');
      scr.className = 'full-screen trainer-card-modal';
      menuLayer.appendChild(scr);
      let closed = false;

      function renderCard() {
        if (closed) return;
        const p = (typeof Game !== 'undefined' && Game.player) ? Game.player : {};
        const av = (typeof PlayerAvatar !== 'undefined')
          ? PlayerAvatar.get()
          : { body: 'nya', skin: 1, hair: 1, pose: 1, main: 0, secondary: 0, twoTone: false, name: 'TRAINER' };
        const voidData = (typeof VOID_PLAYER_ASSETS !== 'undefined') ? VOID_PLAYER_ASSETS : null;
        const poses = (voidData && voidData.POSES) || [];
        const palette = (voidData && voidData.PALETTE) || [];
        const poseName = (poses[(av.pose || 1) - 1] && poses[(av.pose || 1) - 1].name) || 'Normal';
        const colorName = (av.main > 0 && palette[av.main - 1]) ? palette[av.main - 1][0] : 'Original';
        const locName = (typeof MAPS !== 'undefined' && p.map && MAPS[p.map]) ? MAPS[p.map].name : 'SAUDADE TOWN';
        const flags = p.flags || {};
        const badges = Array.isArray(p.badges) ? p.badges : [];
        const party = Array.isArray(p.party) ? p.party : [];

        const rivals = [
          { name: 'RONAN', done: !!flags.tr_rex, img: 'assets/portraits/rival.png', note: 'Lab Trial' },
          { name: 'NYA',   done: !!flags.tr_nya, img: 'assets/portraits/nia.png',   note: 'Route 1' },
          { name: 'SEREN', done: !!flags.tr_seren, img: 'assets/portraits/seren.png', note: 'Limerico Town' },
        ];
        const allRivals = rivals.every(r => r.done);
        const growthEarned = badges.length >= 1 || !!flags.tr_mason;
        const culinaryEarned = badges.length >= 2 || allRivals;

        scr.innerHTML = `
          <div class="ts-card tcard-void-card">
            <div class="ts-card-top">
              <div class="ts-tab">
                <img class="ts-badge-icon" src="assets/ui/quest/ongoing_icon.png" alt="" onerror="this.style.display='none'" />
                <span>TRAINER CARD</span>
              </div>
              <div class="tcard-top-right">
                <div class="ts-model-pill">${escHtml(av.name)} · ${escHtml(poseName.toUpperCase())}</div>
                <button type="button" id="tc-close" class="cust-turn-btn">CLOSE</button>
              </div>
            </div>

            <div class="tcard-grid">
              <div class="tcard-hero">
                <div class="tcard-minis">
                  <canvas id="tc-plate" class="tcard-mini-cv" width="128" height="128" title="Player Plate"></canvas>
                  <canvas id="tc-ui2" class="tcard-mini-cv" width="90" height="90" title="Trainer Card UI2"></canvas>
                </div>
                <canvas id="tc-front" class="tcard-front-cv" width="160" height="160"></canvas>
                <div class="tcard-sub">${escHtml(av.body.toUpperCase())} · ${escHtml(colorName)}${av.twoTone ? ' (2T)' : ''}</div>
                <button type="button" id="tc-edit" class="ts-btn ts-btn-sm ts-btn-primary">CUSTOMIZE LOOK</button>
              </div>

              <div class="tcard-info">
                <div class="tcard-stats">
                  <div class="tcard-stat"><span>LOCATION</span><strong>${escHtml(locName)}</strong></div>
                  <div class="tcard-stat"><span>CREDITS</span><strong>$${Number(p.money || 0)}</strong></div>
                  <div class="tcard-stat"><span>BADGES</span><strong>${badges.length} EARNED</strong></div>
                  <div class="tcard-stat"><span>STARTER</span><strong>${flags.starter_id && SPECIES[flags.starter_id] ? escHtml(SPECIES[flags.starter_id].name) : 'NONE'}</strong></div>
                </div>

                <div class="tcard-block">
                  <div class="cust-label">ACTIVE PARTY (${party.length}/6)</div>
                  <div id="tc-party" class="tcard-party"></div>
                </div>

                <div class="tcard-block">
                  <div class="cust-label">THREE RIVALS CHALLENGE</div>
                  <div class="tcard-rivals">
                    ${rivals.map(r => `
                      <div class="tcard-rival ${r.done ? 'done' : ''}">
                        <img src="${r.img}" alt="${r.name}" onerror="this.style.display='none'" />
                        <div class="tcard-rival-meta">
                          <strong>${r.name}</strong>
                          <span>${r.done ? 'CLEARED' : r.note}</span>
                        </div>
                      </div>
                    `).join('')}
                  </div>
                </div>

                <div class="tcard-block">
                  <div class="cust-label">VOID BADGE CASE</div>
                  <div class="tcard-badges">
                    <div class="tcard-badge ${growthEarned ? 'earned' : 'locked'}">
                      <img src="assets/player-assets/badges/GROWTH_BADGE.png" alt="Growth Badge" onerror="this.style.display='none'" />
                      <span>GROWTH BADGE · ${growthEarned ? 'EARNED' : 'LIMERICO GYM'}</span>
                    </div>
                    <div class="tcard-badge ${culinaryEarned ? 'earned' : 'locked'}">
                      <img src="assets/player-assets/badges/CULINARY_BADGE.png" alt="Culinary Badge" onerror="this.style.display='none'" />
                      <span>HARMONY BADGE · ${culinaryEarned ? 'EARNED' : 'BEAT 3 RIVALS'}</span>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </div>
        `;

        const partyEl = scr.querySelector('#tc-party');
        if (party.length) {
          party.forEach(mon => {
            const slot = document.createElement('div');
            slot.className = 'tcard-mon';
            slot.appendChild(creatureThumb(mon.species, 28, mon.shiny));
            const lv = document.createElement('span');
            lv.textContent = 'Lv' + mon.lv;
            slot.appendChild(lv);
            partyEl.appendChild(slot);
          });
        } else {
          partyEl.innerHTML = '<span class="tcard-empty">Visit Prof. HICKORY\'s lab to meet your first partner!</span>';
        }

        function drawSprites() {
          if (closed) return;
          const front = GameAssets.customComposite('front', av, drawSprites);
          const plate = GameAssets.customComposite('plate', av, drawSprites);
          const ui2 = GameAssets.customComposite('portrait2', av, drawSprites)
            || GameAssets.customComposite('portrait', av, drawSprites);
          const paint = (sel, img, w, h, fb) => {
            const cv = scr.querySelector(sel);
            if (!cv) return;
            const cx = cv.getContext('2d');
            cx.imageSmoothingEnabled = false;
            cx.clearRect(0, 0, w, h);
            if (img) cx.drawImage(img, 0, 0, w, h);
            else if (fb) fb(cx);
          };
          paint('#tc-front', front, 160, 160, (cx) => {
            if (typeof Sprites !== 'undefined') cx.drawImage(Sprites.human('player', 'down'), 32, 16, 96, 128);
          });
          paint('#tc-plate', plate, 128, 128);
          paint('#tc-ui2', ui2, 90, 90);
        }
        drawSprites();

        scr.querySelector('#tc-close').onclick = () => { Sfx.cancel(); done(); };
        scr.querySelector('#tc-edit').onclick = async () => {
          Sfx.select();
          const res = await customizeModal();
          if (res) renderCard();
        };
      }

      function done() {
        if (closed) return;
        closed = true;
        unsub();
        scr.remove();
        Input.clearPressed();
        resolve();
      }

      const unsub = Input.listen(['b'], () => { Sfx.cancel(); done(); });
      renderCard();
    });
  }

  // ----- AI Encounter Modal (Double-DQN + DeBERTa-v3-Small + Final-DKT-GRU) -----
  function askEncounterModal(enc) {
    return new Promise((resolve) => {
      const hasChoices = Array.isArray(enc.choices) && enc.choices.length > 0;
      let openTextMode = !hasChoices;
      let selIdx = 0;
      let retries = 1;
      let hintRevealed = !!enc.podcast_hint;
      let phase = 'question'; // 'question' | 'grading' | 'feedback'
      let turnResult = null;
      let unsub = null;
      const tStart = performance.now();

      const backdrop = document.createElement('div');
      backdrop.className = 'ai-modal-backdrop';
      const card = document.createElement('div');
      card.className = 'ai-modal-card';
      backdrop.appendChild(card);
      menuLayer.appendChild(backdrop);

      function armInput() {
        if (unsub) unsub();
        unsub = Input.listen(null, (k) => {
          unsub = null;
          onGameKey(k);
        });
      }

      function cleanup() {
        if (unsub) { unsub(); unsub = null; }
        window.removeEventListener('keydown', onRawKey, true);
        if (typeof AITutor !== 'undefined') AITutor.stopPodcast();
        backdrop.remove();
        Input.clearPressed();
      }

      function finish() {
        const out = { encounter: enc, result: turnResult };
        cleanup();
        resolve(out);
      }

      async function submitAnswer(rawAns) {
        if (phase !== 'question') return;
        const cleaned = String(rawAns || '').trim();
        if (openTextMode && cleaned.length < 2) {
          retries++;
          Sfx.cancel();
          toast('Type a short explanation first!');
          const ta = card.querySelector('.ai-open-textarea');
          if (ta) ta.focus();
          armInput();
          return;
        }
        phase = 'grading';
        if (typeof AITutor !== 'undefined') AITutor.stopPodcast();
        const elapsedSec = Math.max(0.4, (performance.now() - tStart) / 1000);
        render();
        Sfx.select();
        turnResult = await AITutor.submitEncounter(enc, cleaned, elapsedSec, retries, hintRevealed);
        if (turnResult.badge_just_earned) Sfx.badge();
        else if (turnResult.grader.verdict === 'correct') Sfx.statUp();
        else if (turnResult.grader.verdict === 'partial') Sfx.select();
        else Sfx.statDown();
        phase = 'feedback';
        render();
        armInput();
      }

      function triggerPodcastPlay() {
        hintRevealed = true;
        const txt = enc.podcast_hint || enc.available_podcast_hint;
        const aud = enc.podcast_audio || enc.available_podcast_audio;
        Sfx.select();
        render();
        if (typeof AITutor !== 'undefined') {
          AITutor.playPodcast(aud, txt);
        }
      }

      function onGameKey(k) {
        if (phase === 'grading') { armInput(); return; }
        if (phase === 'feedback') {
          if (k === 'a' || k === 'b' || k === 'start') {
            Sfx.select();
            finish();
            return;
          }
          armInput();
          return;
        }
        // Question phase
        if (openTextMode) {
          if (k === 'b' && hasChoices) {
            Sfx.cancel();
            openTextMode = false;
            render();
          }
          armInput();
          return;
        }
        if (k === 'up') {
          selIdx = (selIdx - 1 + enc.choices.length) % enc.choices.length;
          Sfx.cursor();
          render();
          armInput();
        } else if (k === 'down') {
          selIdx = (selIdx + 1) % enc.choices.length;
          Sfx.cursor();
          render();
          armInput();
        } else if (k === 'a' || k === 'start') {
          submitAnswer(String(selIdx + 1));
        } else {
          armInput();
        }
      }

      function onRawKey(e) {
        if (phase === 'feedback') {
          if (e.key === 'Enter') {
            e.preventDefault();
            e.stopPropagation();
            Sfx.select();
            finish();
          }
          return;
        }
        if (phase !== 'question') return;
        const inTa = e.target && e.target.tagName === 'TEXTAREA';
        if (inTa) {
          if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) {
            e.preventDefault();
            e.stopPropagation();
            submitAnswer(e.target.value);
          }
          return;
        }
        if (!openTextMode && hasChoices && ['1', '2', '3', '4'].includes(e.key)) {
          const idx = parseInt(e.key, 10) - 1;
          if (idx < enc.choices.length) {
            e.preventDefault();
            e.stopPropagation();
            selIdx = idx;
            submitAnswer(String(idx + 1));
          }
        } else if (!openTextMode && (e.key === 't' || e.key === 'T')) {
          e.preventDefault();
          e.stopPropagation();
          openTextMode = true;
          Sfx.select();
          render();
        } else if ((e.key === 'h' || e.key === 'H') && (enc.podcast_hint || enc.available_podcast_hint)) {
          e.preventDefault();
          e.stopPropagation();
          triggerPodcastPlay();
        }
      }

      function render() {
        const st = typeof AITutor !== 'undefined' ? AITutor.getStatus() : { affect: {} };
        const live = typeof AITutor !== 'undefined' && AITutor.isOnline();
        const isBoss = enc.rl_action === 4 || openTextMode;
        const mPct = Math.round((enc.target_mastery !== undefined ? enc.target_mastery : 0.4) * 100);
        const topHtml = `
          <div class="ai-top-bar">
            <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
              <span class="ai-dot ${live ? '' : 'offline'}"></span>
              <span class="ai-badge-rl ${isBoss ? 'boss' : ''}">RL [${enc.rl_action}] ${escHtml(enc.rl_action_name)}</span>
            </div>
            <div class="ai-badge-concept">C${enc.target_concept_id}: ${escHtml(enc.target_concept_short || enc.target_concept_title)} &middot; ${mPct}%</div>
          </div>
        `;

        if (phase === 'grading') {
          card.innerHTML = `${topHtml}
            <div class="ai-body-area" style="align-items:center;justify-content:center;text-align:center">
              <div style="font-size:11px;color:#88ccff;margin-bottom:10px">NEURAL EVALUATION IN PROGRESS...</div>
              <div style="font-family:var(--dialog-font);font-size:19px;color:#d0e2f5">Running DeBERTa-v3 Cross-Encoder + Final-DKT-GRU Telemetry...</div>
            </div>`;
          return;
        }

        if (phase === 'feedback' && turnResult) {
          const v = turnResult.grader.verdict;
          const semPct = Math.round((turnResult.grader.semantic_score || 0) * 100);
          const cid = turnResult.target_concept_id;
          const mBefore = Math.round((turnResult.mastery_before[cid] || 0) * 1000) / 10;
          const mAfter = Math.round((turnResult.mastery_after[cid] || 0) * 1000) / 10;
          const aff = turnResult.affect || { concentrating: 0.7, frustrated: 0.25, bored: 0.15 };
          const lat = turnResult.latencies_ms || { total_ai_turn_ms: 0 };

          let vTitle = '';
          if (v === 'correct') {
            vTitle = turnResult.used_neural_grader
              ? `&#10003; CORRECT (${semPct}% Semantic Match) &mdash; NEURAL CRITICAL STRIKE (1.35x DMG)!`
              : `&#10003; CORRECT &mdash; FOCUSED STRIKE (1.15x DMG)!`;
          } else if (v === 'partial') {
            vTitle = `&#9680; PARTIAL UNDERSTANDING (${semPct}% Semantic Match) &mdash; GLANCING HIT!`;
          } else {
            const rightOpt = (hasChoices && enc.correct_idx != null)
              ? ` (Correct Move: [${enc.correct_idx + 1}])`
              : '';
            vTitle = `&#10007; INCORRECT${rightOpt} &mdash; ATTACK FIZZLED!`;
          }

          const badgeBanner = turnResult.badge_just_earned
            ? `<div class="ai-badge-unlock">&#9733; CONCEPT SYNTHESIS BADGE UNLOCKED: C${cid} ${escHtml(turnResult.target_concept_title)}! (+Bonus EXP)</div>`
            : '';
          const reactLine = turnResult.persona_reaction
            || (enc.persona_banter ? (v === 'correct' ? enc.persona_banter.on_correct : (v === 'partial' ? enc.persona_banter.on_partial : enc.persona_banter.on_incorrect)) : '');
          const reactHtml = reactLine
            ? `<div class="ai-persona-react">${escHtml(reactLine)}</div>`
            : '';

          card.innerHTML = `${topHtml}
            <div class="ai-body-area ai-scroll">
              <div>
                <div class="ai-verdict-banner ${v}">${vTitle}</div>
                ${badgeBanner}
                ${reactHtml}
                <div class="ai-ref-box"><strong>Prof. Hickory's Insight:</strong> ${escHtml(turnResult.reference_answer)}</div>
                <div class="ai-telem-grid">
                  <div>GRADER: ${escHtml(turnResult.grader.graded_by)}</div>
                  <div>DKT MASTERY C${cid}: ${mBefore}% &rarr; <strong>${mAfter}%</strong></div>
                  <div>AFFECT: Focus ${Math.round(aff.concentrating * 100)}% &middot; Frust ${Math.round(aff.frustrated * 100)}% &middot; Bored ${Math.round(aff.bored * 100)}%</div>
                  <div>LATENCY: ${lat.total_ai_turn_ms} ms (Resp: ${turnResult.response_sec}s)</div>
                </div>
              </div>
              <div class="ai-footer-bar">
                <div class="ai-foot-hint">Press Z / SPACE / ENTER or click CONTINUE</div>
                <button class="ai-btn-primary" id="ai-cont-btn">EXECUTE MOVE &rarr;</button>
              </div>
            </div>`;
          const contBtn = card.querySelector('#ai-cont-btn');
          if (contBtn) contBtn.onclick = () => { Sfx.select(); finish(); };
          return;
        }

        // Question Phase
        const banter = enc.persona_banter || null;
        const lm = enc.llm_meta || null;
        const llmTag = (lm && (lm.reasoner_source === 'live_llm' || lm.stylizer_source === 'live_llm' || lm.stylizer_source === 'live_qlora'))
          ? `<span class="ai-llm-chip">${escHtml(lm.reasoner_model || 'DeepSeek-R1')} + ${escHtml(lm.stylizer_model || 'Llama-3.1')}${lm.cache_hit ? ' &middot; INSTANT' : ''}</span>`
          : '';
        const personaHtml = (banter && banter.intro_taunt)
          ? `<div class="ai-persona-bar">
               <div class="ai-persona-text">${escHtml(banter.intro_taunt)}</div>
               ${llmTag}
             </div>`
          : '';
        const hintStr = enc.podcast_hint || (hintRevealed ? enc.available_podcast_hint : null);
        const hintIntroStr = (hintStr && banter && banter.hint_intro) ? `${banter.hint_intro} ` : '';
        const podcastHtml = hintStr
          ? `<div class="ai-podcast-bar">
               <div class="ai-podcast-text">&#127911; ${escHtml(hintIntroStr + hintStr)}</div>
               <button class="ai-btn-mini" id="ai-play-pod">&#9654; AUDIO</button>
             </div>`
          : '';

        let responseHtml = '';
        if (!openTextMode && hasChoices) {
          const btns = enc.choices.map((ch, i) => `
            <button type="button" class="ai-choice-btn ${i === selIdx ? 'sel' : ''}" data-cidx="${i}">
              <span class="ai-ckey">${i + 1}</span>
              <span>${escHtml(ch)}</span>
            </button>
          `).join('');
          responseHtml = `<div class="ai-choices-list">${btns}</div>`;
        } else {
          responseHtml = `
            <div class="ai-open-wrap">
              <div class="ai-open-label">&#9876; DEBERTA-V3-SMALL SEMANTIC GRADING &mdash; EXPLAIN IN YOUR OWN WORDS:</div>
              <textarea class="ai-open-textarea" placeholder="Type your explanation here... (Ctrl+Enter or click SUBMIT)"></textarea>
            </div>
          `;
        }

        const hintBtnHtml = (!hintStr && enc.available_podcast_hint)
          ? `<button type="button" class="ai-btn-mini" id="ai-req-hint">&#127911; HINT [H]</button>`
          : '';
        const modeBtnHtml = (!openTextMode && hasChoices)
          ? `<button type="button" class="ai-btn-mini" id="ai-to-open">&#9997; OWN WORDS [T]</button>`
          : (openTextMode && hasChoices
            ? `<button type="button" class="ai-btn-mini" id="ai-to-mc">&larr; 4 CHOICES [ESC]</button>`
            : '');
        const submitBtnHtml = openTextMode
          ? `<button type="button" class="ai-btn-primary" id="ai-sub-open">SUBMIT TO DeBERTa &rarr;</button>`
          : '';

        const footHint = openTextMode
          ? 'Type answer &middot; Ctrl+Enter or click SUBMIT'
          : 'UP/DOWN + Z (or keys 1-4) &middot; [T] Own Words &middot; [H] Podcast';

        card.innerHTML = `${topHtml}
          ${personaHtml}
          ${podcastHtml}
          <div class="ai-question-box">${escHtml(enc.question)}</div>
          <div class="ai-body-area ai-scroll">
            ${responseHtml}
            <div class="ai-footer-bar">
              <div class="ai-foot-hint">${footHint}</div>
              <div class="ai-action-row">
                ${hintBtnHtml}
                ${modeBtnHtml}
                ${submitBtnHtml}
              </div>
            </div>
          </div>`;

        const playBtn = card.querySelector('#ai-play-pod');
        if (playBtn) playBtn.onclick = () => triggerPodcastPlay();
        const reqHintBtn = card.querySelector('#ai-req-hint');
        if (reqHintBtn) reqHintBtn.onclick = () => triggerPodcastPlay();
        const toOpenBtn = card.querySelector('#ai-to-open');
        if (toOpenBtn) {
          toOpenBtn.onclick = () => { openTextMode = true; Sfx.select(); render(); };
        }
        const toMcBtn = card.querySelector('#ai-to-mc');
        if (toMcBtn) {
          toMcBtn.onclick = () => { openTextMode = false; Sfx.cancel(); render(); armInput(); };
        }
        card.querySelectorAll('.ai-choice-btn').forEach(btn => {
          btn.onclick = () => {
            const idx = parseInt(btn.dataset.cidx, 10);
            selIdx = idx;
            submitAnswer(String(idx + 1));
          };
        });
        const ta = card.querySelector('.ai-open-textarea');
        if (ta) {
          setTimeout(() => ta.focus(), 20);
          const subBtn = card.querySelector('#ai-sub-open');
          if (subBtn) subBtn.onclick = () => submitAnswer(ta.value);
        }
      }

      window.addEventListener('keydown', onRawKey, true);
      render();
      armInput();
      // Auto-play spoken 15s podcast clip when Double-DQN selects Action [0]!
      if (enc.rl_action === 0 && (enc.podcast_audio || enc.podcast_hint) && typeof AITutor !== 'undefined') {
        AITutor.playPodcast(enc.podcast_audio, enc.podcast_hint);
      }
    });
  }

  // ----- KnowledgeQuest 3-Tab AI Field Journal & Study Hub -----
  async function questScreen(initialTab = 0) {
    if (typeof AITutor !== 'undefined') await AITutor.refreshStatus();
    return new Promise((resolve) => {
      let tab = Number(initialTab) || 0; // 0: Mastery & Affect, 1: Study Notes, 2: AI Lab & New Course
      let selConcept = 0;
      let unsub = null;

      const scr = document.createElement('div');
      scr.className = 'full-screen quest-modal';
      menuLayer.appendChild(scr);
      Sfx.select();

      function armInput() {
        if (unsub) unsub();
        unsub = Input.listen(['up', 'down', 'left', 'right', 'a', 'b', 'start'], (k) => {
          unsub = null;
          onKey(k);
        });
      }

      function closeJournal() {
        if (unsub) { unsub(); unsub = null; }
        if (typeof AITutor !== 'undefined') AITutor.stopPodcast();
        Sfx.cancel();
        scr.remove();
        Input.clearPressed();
        resolve();
      }

      function onKey(k) {
        if (k === 'b' || k === 'start') {
          closeJournal();
          return;
        }
        if (k === 'left') {
          tab = (tab + 2) % 3;
          Sfx.cursor();
          render();
        } else if (k === 'right') {
          tab = (tab + 1) % 3;
          Sfx.cursor();
          render();
        } else if (k === 'up') {
          selConcept = (selConcept + 4) % 5;
          Sfx.cursor();
          render();
        } else if (k === 'down') {
          selConcept = (selConcept + 1) % 5;
          Sfx.cursor();
          render();
        } else if (k === 'a' && tab === 1) {
          const st = AITutor.getStatus();
          const c = st.concepts[selConcept];
          if (c) {
            Sfx.select();
            AITutor.playPodcast(c.podcast_audio, c.podcast_hint);
            toast(`Playing C${selConcept} Podcast Clip...`);
          }
        }
        armInput();
      }

      function render() {
        const st = typeof AITutor !== 'undefined' ? AITutor.getStatus() : { concepts: [], affect: {} };
        const live = typeof AITutor !== 'undefined' && AITutor.isOnline();
        const aff = st.affect || { concentrating: 0.68, frustrated: 0.30, bored: 0.18 };

        let bodyHtml = '';
        if (tab === 0) {
          const rows = (st.concepts || []).map((c, idx) => {
            const pct = Math.round((c.mastery || 0) * 100);
            const preTxt = c.prereqs && c.prereqs.length ? `Prereq: C${c.prereqs.join(', C')}` : 'Foundation';
            const badgeHtml = c.badge
              ? '<span style="color:#ffd848">&#9733; BADGE EARNED</span>'
              : `<span style="color:#8aa2bc">${preTxt}</span>`;
            return `
              <div class="kq-concept-row ${idx === selConcept ? 'sel' : ''}" data-cidx="${idx}">
                <div class="kq-crow-top">
                  <span>C${c.concept_id}: ${escHtml(c.title)}</span>
                  <span>${badgeHtml} &nbsp; <strong>${pct}%</strong></span>
                </div>
                <div class="kq-bar-track"><div class="kq-bar-fill" style="width:${pct}%"></div></div>
              </div>
            `;
          }).join('');

          const lt = st.last_turn && st.last_turn.latencies_ms
            ? `Last AI Turn: RL ${st.last_turn.latencies_ms.rl_gamemaster_ms}ms | DeBERTa ${st.last_turn.latencies_ms.deberta_grader_ms}ms | DKT ${st.last_turn.latencies_ms.final_dkt_gru_ms}ms`
            : 'Fight wild creatures or trainers to record live 3-model telemetry!';

          bodyHtml = `
            <div class="kq-scroll ai-scroll">
              ${rows}
              <div class="kq-affect-strip">
                <div class="kq-affect-card">FOCUS: <strong style="color:#68e090">${Math.round(aff.concentrating * 100)}%</strong><br><span style="color:#7890a8">Behavioral Only</span></div>
                <div class="kq-affect-card">FRUSTRATED: <strong style="color:#ff9488">${Math.round(aff.frustrated * 100)}%</strong><br><span style="color:#7890a8">Zero Webcam</span></div>
                <div class="kq-affect-card">BORED: <strong style="color:#f8d058">${Math.round(aff.bored * 100)}%</strong><br><span style="color:#7890a8">Badges: ${st.badges_earned_count || 0}/5</span></div>
              </div>
              <div style="margin-top:7px;font-size:7.5px;color:#8aa4c0">${escHtml(lt)}</div>
            </div>
          `;
        } else if (tab === 1) {
          const c = (st.concepts && st.concepts[selConcept]) || { concept_id: 0, title: '', summary_bullets: [], podcast_hint: '' };
          const pills = (st.concepts || []).map((ci, i) => `
            <button type="button" class="ai-btn-mini" data-pickc="${i}" style="${i === selConcept ? 'border-color:#f8d048;color:#f8d048' : ''}">C${i}: ${escHtml(ci.short_title || ('C' + i))}</button>
          `).join('');
          const bullets = (c.summary_bullets || []).map(b => `<div class="kq-note-bullet">&bull; ${escHtml(b)}</div>`).join('');
          bodyHtml = `
            <div style="display:flex;gap:5px;flex-wrap:wrap;margin-bottom:8px">${pills}</div>
            <div class="kq-scroll ai-scroll" style="background:#101722;border:1px solid #2e4058;border-radius:6px;padding:10px">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;gap:8px">
                <div style="font-size:9px;color:#f8d048">C${c.concept_id}: ${escHtml(c.title)}</div>
                <button type="button" class="ai-btn-mini" id="kq-play-note-pod">&#9654; PLAY 15s PODCAST [Z]</button>
              </div>
              ${bullets}
              <div class="ai-podcast-bar" style="margin-top:8px">
                <div class="ai-podcast-text">&#127911; ${escHtml(c.podcast_hint || '')}</div>
              </div>
            </div>
          `;
        } else {
          const m = st.models || { dkt: {}, rl: {}, grader: {}, dino: {}, vlm: {} };
          const availCourses = (st.available_courses || []).map(ac => `
            <button type="button" class="ai-btn-mini" data-course="${escHtml(ac.course_id)}" data-prof="average" style="${st.course_id === ac.course_id ? 'border-color:#58f898;color:#58f898' : ''}">${escHtml(ac.title.slice(0, 28))}</button>
          `).join('');
          bodyHtml = `
            <div class="kq-scroll ai-scroll" style="background:#101722;border:1px solid #2e4058;border-radius:6px;padding:10px">
              <div style="font-size:8.5px;color:#68c0f8;margin-bottom:6px">LOADED PYTORCH &amp; KAGGLE PIPELINE (5-MODEL MULTIMODAL ENGINE)</div>
              <div style="font-family:var(--dialog-font);font-size:15.5px;line-height:1.28;color:#dce8f6;margin-bottom:8px">
                &bull; <strong>Model #1 (DKT):</strong> ${escHtml((m.dkt && m.dkt.name) || 'Final-DKT-GRU')} (AUC: 0.7996) &nbsp;
                &bull; <strong>Model #2 (RL GM):</strong> ${escHtml((m.rl && m.rl.name) || 'Double-DQN')}<br>
                &bull; <strong>Model #3 (Grader):</strong> ${escHtml((m.grader && m.grader.name) || 'DeBERTa-v3-Small')} &nbsp;
                &bull; <strong>Model #4 (Spatial):</strong> ${escHtml((m.dino && m.dino.name) || 'LLMDet-Large / Grounding-DINO')}<br>
                &bull; <strong>Model #5 (VLM):</strong> ${escHtml((m.vlm && m.vlm.name) || 'Qwen/Qwen3-VL-8B-Instruct')} (Dual-Vision Fused IoU: 0.993)
              </div>
              <div style="margin-bottom:8px">
                <button type="button" class="ai-btn-primary" id="kq-open-dino-btn">&#128269; LAUNCH VLM + GROUNDING DINO LAB MONITOR (10 PUZZLES + VQA)</button>
              </div>
              <div style="font-size:8.5px;color:#f8d048;margin-bottom:5px">ACTIVE COURSES (CLICK TO SWITCH)</div>
              <div style="display:flex;gap:5px;flex-wrap:wrap;margin-bottom:9px">
                ${availCourses || '<button type="button" class="ai-btn-mini" data-course="vision_yolo_ocr" data-prof="average">YOLO &amp; OCR</button>'}
              </div>
              <div style="background:#142236;border:1px solid #4888c8;border-radius:6px;padding:8px">
                <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:4px;margin-bottom:5px">
                  <span style="font-size:8.5px;color:#58f898">+ UPLOAD PDF / PPTX / WORD (.DOCX) &mdash; VLM AUTO-EXTRACTS PHOTOS &amp; CONCEPTS</span>
                  <div style="display:flex;gap:4px">
                    <button type="button" class="ai-btn-mini" id="kq-preset-os">Preset: OS &amp; Memory</button>
                    <button type="button" class="ai-btn-mini" id="kq-preset-net">Preset: Networks &amp; TCP</button>
                  </div>
                </div>
                <div style="background:#0b1320;border:1px dashed #4c88c8;border-radius:5px;padding:6px 8px;margin-bottom:5px;display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:6px">
                  <label style="font-family:var(--dialog-font);font-size:15.5px;color:#78f0a8;cursor:pointer">
                    &#128196; <strong>1. Select PDF, PPTX, Word (.docx), or Image:</strong>
                    <input type="file" id="kq-new-img" accept=".pdf,.pptx,.ppt,.docx,.doc,image/*" style="font-size:11.5px;color:#dce8f6;margin-left:6px" />
                  </label>
                </div>
                <input type="text" id="kq-new-title" placeholder="2. Optional Course Title (auto-filled from PDF/PPTX/DOCX filename if left empty)" style="width:100%;box-sizing:border-box;background:#0b1320;color:#fff;border:1px solid #385880;border-radius:4px;padding:5px 8px;font-family:var(--dialog-font);font-size:15px;margin-bottom:5px" />
                <textarea id="kq-new-notes" rows="2" placeholder="3. Optional Notes (Leave empty when uploading PDF/PPTX/Word — Qwen3-VL-8B will inspect the document & extract photos/concepts automatically!)" style="width:100%;box-sizing:border-box;background:#0b1320;color:#dce8f6;border:1px solid #385880;border-radius:4px;padding:5px 8px;font-family:var(--dialog-font);font-size:14.5px;margin-bottom:5px"></textarea>
                <div style="display:flex;align-items:center;justify-content:flex-end;gap:6px">
                  <button type="button" class="ai-btn-primary" id="kq-ingest-btn" style="width:100%;padding:7px 12px">&#9889; INGEST DOCUMENT WITH ${escHtml(((m.vlm && m.vlm.short_name) || 'QWEN3-VL-8B').toUpperCase())} + ${escHtml(((m.dino && m.dino.name) || 'LLMDET-LARGE').toUpperCase())} &amp; LAUNCH LAB</button>
                </div>
              </div>
            </div>
          `;
        }

        scr.innerHTML = `
          <div class="kq-journal-win">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
              <div>
                <div class="quest-title-badge">ADAPTIVE E-LEARNING AI FIELD JOURNAL</div>
                <div class="quest-subtitle">${escHtml(st.course_title || 'Deep Learning Vision: CNNs, YOLO & OCR')}</div>
              </div>
              <div style="display:flex;align-items:center;gap:8px">
                <span class="ai-dot ${live ? '' : 'offline'}"></span>
                <span style="font-size:8px;color:${live ? '#78f098' : '#f8b848'}">${live ? '5-MODEL SERVER ONLINE' : 'OFFLINE FALLBACK'}</span>
                <button type="button" class="ai-btn-mini" id="kq-close-btn">&#10005; CLOSE</button>
              </div>
            </div>
            <div class="kq-tabs">
              <button type="button" class="kq-tab ${tab === 0 ? 'active' : ''}" data-tab="0">[1] AI MASTERY &amp; AFFECT</button>
              <button type="button" class="kq-tab ${tab === 1 ? 'active' : ''}" data-tab="1">[2] STUDY NOTES &amp; AUDIO</button>
              <button type="button" class="kq-tab ${tab === 2 ? 'active' : ''}" data-tab="2">[3] VLM, DINO LAB &amp; NEW COURSE</button>
            </div>
            ${bodyHtml}
            <div style="margin-top:7px;font-size:7.5px;color:#8aa0be;text-align:right">
              LEFT/RIGHT: Switch Tab &middot; UP/DOWN: Select Concept &middot; X / ESC: Close
            </div>
          </div>
        `;

        const closeBtn = scr.querySelector('#kq-close-btn');
        if (closeBtn) closeBtn.onclick = closeJournal;
        const dinoBtn = scr.querySelector('#kq-open-dino-btn');
        if (dinoBtn) {
          dinoBtn.onclick = async () => {
            if (unsub) { unsub(); unsub = null; }
            scr.remove();
            await dinoDiagramScreen(selConcept);
            resolve();
          };
        }
        const presetOsBtn = scr.querySelector('#kq-preset-os');
        if (presetOsBtn) {
          presetOsBtn.onclick = () => {
            const tEl = scr.querySelector('#kq-new-title');
            const nEl = scr.querySelector('#kq-new-notes');
            if (tEl) tEl.value = 'Operating Systems: Virtual Memory & Paging';
            if (nEl) nEl.value = [
              '1. Virtual Address Spaces & Page Tables: Translating virtual page numbers (VPN) to physical frame numbers (PFN)',
              '2. Translation Lookaside Buffer (TLB): Hardware associative cache accelerating address translation in 1 cycle',
              '3. Page Faults & Demand Paging: OS trap handler loading missing pages from NVMe swap into RAM frames',
              '4. Page Replacement Algorithms (LRU & Clock): Evicting least recently used frames to prevent thrashing',
              '5. End-to-End MMU + TLB + OS Virtual Memory Pipeline: Full hardware-software address translation synthesis',
            ].join('\n');
            Sfx.cursor();
          };
        }
        const presetNetBtn = scr.querySelector('#kq-preset-net');
        if (presetNetBtn) {
          presetNetBtn.onclick = () => {
            const tEl = scr.querySelector('#kq-new-title');
            const nEl = scr.querySelector('#kq-new-notes');
            if (tEl) tEl.value = 'Computer Networks: TCP/IP, Routing & Congestion';
            if (nEl) nEl.value = [
              '1. OSI & TCP/IP Encapsulation: Wrapping application payloads into transport segments, IP packets, and link frames',
              '2. TCP 3-Way Handshake & Reliable Sliding Window: SYN, SYN-ACK, ACK sequencing and cumulative acknowledgments',
              '3. IPv4 Subnetting & Longest Prefix Match Routing: Forwarding packets across router forwarding tables',
              '4. TCP Congestion Control (AIMD & Fast Recovery): Additive increase, multiplicative decrease and congestion window sizing',
              '5. End-to-End Full-Stack Network Packet Journey: DNS resolution, TLS handshake, TCP transport, and BGP/OSPF routing',
            ].join('\n');
            Sfx.cursor();
          };
        }
        const fileInputEl = scr.querySelector('#kq-new-img');
        if (fileInputEl) {
          fileInputEl.onchange = () => {
            const tEl = scr.querySelector('#kq-new-title');
            if (fileInputEl.files && fileInputEl.files[0] && tEl && !tEl.value.trim()) {
              const rawName = fileInputEl.files[0].name.replace(/\.[^.]+$/, '');
              tEl.value = rawName.replace(/[_-]+/g, ' ').trim();
            }
          };
        }
        const ingestBtn = scr.querySelector('#kq-ingest-btn');
        if (ingestBtn) {
          ingestBtn.onclick = async () => {
            const tEl = scr.querySelector('#kq-new-title');
            const nEl = scr.querySelector('#kq-new-notes');
            const fEl = scr.querySelector('#kq-new-img');
            const hasFile = !!(fEl && fEl.files && fEl.files[0]);
            const fileName = hasFile ? fEl.files[0].name : null;
            const titleVal = (tEl && tEl.value.trim()) || (hasFile ? fileName.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ') : 'Operating Systems: Virtual Memory & Paging');
            const notesVal = (nEl && nEl.value.trim()) || (hasFile ? '' : [
              '1. Virtual Address Spaces & Page Tables: Translating virtual page numbers to physical frames',
              '2. Translation Lookaside Buffer (TLB): Hardware cache accelerating address lookup',
              '3. Page Faults & Demand Paging: OS trap handler loading pages from disk swap',
              '4. Page Replacement (LRU & Clock): Evicting optimal frames to stop thrashing',
              '5. End-to-End MMU + TLB + OS Pipeline: Hardware-software virtual memory synthesis',
            ].join('\n'));
            ingestBtn.disabled = true;
            ingestBtn.textContent = hasFile
              ? `VLM INSPECTING '${fileName.slice(0, 26)}' & EXTRACTING PHOTOS...`
              : 'INGESTING WITH QWEN3-VL-8B + GROUNDING DINO...';
            Sfx.select();

            let fileB64 = null;
            if (hasFile) {
              fileB64 = await new Promise((resB64) => {
                const reader = new FileReader();
                reader.onload = () => resB64(reader.result);
                reader.onerror = () => resB64(null);
                reader.readAsDataURL(fEl.files[0]);
              });
            }
            try {
              const res = await AITutor.ingestCustomCourse(
                {
                  courseTitle: titleVal,
                  rawNotes: notesVal,
                  fileName,
                  fileBase64: fileB64,
                  imageBase64: fileB64,
                  profile: 'average',
                },
                (pct, stepMsg) => {
                  ingestBtn.textContent = `${pct}% — ${stepMsg}`;
                }
              );
              const nPhotos = (res && res.num_photos_extracted) || 0;
              toast(nPhotos > 0
                ? `VLM extracted ${nPhotos} photos & 5 concepts from "${fileName}"!`
                : `Ingested "${titleVal}"! Launching Lab Monitor...`);
              if (unsub) { unsub(); unsub = null; }
              scr.remove();
              const newStory = (typeof AITutor !== 'undefined' && AITutor.getCourseStory) ? AITutor.getCourseStory() : null;
              if (newStory && Array.isArray(newStory.story_intro) && newStory.story_intro.length) {
                await sayLines(newStory.story_intro);
              }
              await dinoDiagramScreen(0);
              resolve();
            } catch (err) {
              ingestBtn.disabled = false;
              ingestBtn.textContent = 'RETRY INGEST DOCUMENT';
              toast('Error: Ensure the game server is running!');
            }
          };
        }
        scr.querySelectorAll('.kq-tab').forEach(b => {
          b.onclick = () => { tab = parseInt(b.dataset.tab, 10); Sfx.cursor(); render(); };
        });
        scr.querySelectorAll('[data-cidx]').forEach(r => {
          r.onclick = () => { selConcept = parseInt(r.dataset.cidx, 10); tab = 1; Sfx.select(); render(); };
        });
        scr.querySelectorAll('[data-pickc]').forEach(b => {
          b.onclick = () => { selConcept = parseInt(b.dataset.pickc, 10); Sfx.cursor(); render(); };
        });
        const playNoteBtn = scr.querySelector('#kq-play-note-pod');
        if (playNoteBtn) {
          playNoteBtn.onclick = () => {
            const c = st.concepts[selConcept];
            if (c) {
              Sfx.select();
              AITutor.playPodcast(c.podcast_audio, c.podcast_hint);
            }
          };
        }
        scr.querySelectorAll('[data-course]').forEach(b => {
          b.onclick = async () => {
            Sfx.select();
            await AITutor.resetSession(b.dataset.course, b.dataset.prof);
            toast(`Switched to ${b.dataset.course} (${b.dataset.prof})!`);
            tab = 0;
            render();
          };
        });
      }

      render();
      armInput();
    });
  }

  // ----- Model #4: Grounding DINO Interactive Lab Diagram Calibration Terminal -----
  async function dinoDiagramScreen(initialConceptId = null) {
    const puzzles = (typeof AITutor !== 'undefined' && AITutor.getVisionPuzzles)
      ? await AITutor.getVisionPuzzles()
      : [];
    if (!puzzles.length) return;

    return new Promise((resolve) => {
      let pIdx = 0;
      if (initialConceptId !== null && initialConceptId !== undefined) {
        const found = puzzles.findIndex(p => Number(p.concept_id) === Number(initialConceptId));
        if (found >= 0) pIdx = found;
      }

      let evalResult = null;
      let busy = false;
      let dragStart = null;
      let dragCurr = null;
      let tStart = performance.now();
      let unsub = null;
      const imgCache = {};

      const scr = document.createElement('div');
      scr.className = 'full-screen quest-modal';
      menuLayer.appendChild(scr);
      Sfx.select();

      function armInput() {
        if (unsub) unsub();
        unsub = Input.listen(['left', 'right', 'a', 'b', 'start'], (k) => {
          unsub = null;
          if (k === 'b' || k === 'start') {
            closeScreen();
            return;
          }
          if (k === 'left') {
            pIdx = (pIdx - 1 + puzzles.length) % puzzles.length;
            evalResult = null;
            tStart = performance.now();
            Sfx.cursor();
            render();
          } else if (k === 'right' || (k === 'a' && evalResult)) {
            pIdx = (pIdx + 1) % puzzles.length;
            evalResult = null;
            tStart = performance.now();
            Sfx.cursor();
            render();
          }
          armInput();
        });
      }

      function closeScreen() {
        if (unsub) { unsub(); unsub = null; }
        Sfx.cancel();
        scr.remove();
        Input.clearPressed();
        resolve();
      }

      function drawDiagramCanvas(cvs, p) {
        if (!cvs) return;
        const ctx = cvs.getContext('2d');
        const W = 720, H = 420;
        ctx.fillStyle = '#141c2c';
        ctx.fillRect(0, 0, W, H);

        const src = p.diagram_file;
        let im = imgCache[src];
        if (!im) {
          im = new Image();
          imgCache[src] = im;
          im.onload = () => drawDiagramCanvas(cvs, p);
          im.src = src;
        }
        if (im && im.complete && im.naturalWidth > 0) {
          ctx.drawImage(im, 0, 0, W, H);
        } else {
          // Instant fallback schematic while PNG loads
          ctx.fillStyle = '#1c2a42';
          ctx.fillRect(20, 60, W - 40, H - 80);
          ctx.strokeStyle = '#4890d8';
          ctx.lineWidth = 2;
          ctx.strokeRect(20, 60, W - 40, H - 80);
          const tb = p.target_box || [100, 100, 300, 300];
          ctx.fillStyle = '#284868';
          ctx.fillRect(tb[0], tb[1], tb[2] - tb[0], tb[3] - tb[1]);
          ctx.strokeStyle = '#f8c848';
          ctx.strokeRect(tb[0], tb[1], tb[2] - tb[0], tb[3] - tb[1]);
        }

        // Draw live drag selection box
        if (dragStart && dragCurr) {
          const x1 = Math.min(dragStart.x, dragCurr.x);
          const y1 = Math.min(dragStart.y, dragCurr.y);
          const w = Math.abs(dragCurr.x - dragStart.x);
          const h = Math.abs(dragCurr.y - dragStart.y);
          ctx.save();
          ctx.fillStyle = 'rgba(255, 216, 72, 0.22)';
          ctx.fillRect(x1, y1, w, h);
          ctx.strokeStyle = '#ffd848';
          ctx.lineWidth = 3;
          ctx.setLineDash([6, 4]);
          ctx.strokeRect(x1, y1, w, h);
          ctx.restore();
        }

        // Draw Grounding DINO / VLM evaluation result overlay
        if (evalResult) {
          const gb = evalResult.grounded_box || p.target_box;
          if (gb && gb.length === 4) {
            ctx.save();
            ctx.fillStyle = 'rgba(56, 248, 144, 0.20)';
            ctx.fillRect(gb[0], gb[1], gb[2] - gb[0], gb[3] - gb[1]);
            ctx.strokeStyle = '#38f890';
            ctx.lineWidth = 4;
            ctx.strokeRect(gb[0], gb[1], gb[2] - gb[0], gb[3] - gb[1]);
            const tagText = `VLM+DINO: ${(evalResult.target_label || '').slice(0, 24)} (${Math.round((evalResult.dino_confidence || 0.48) * 100)}%)`;
            ctx.font = 'bold 12px monospace';
            const tagW = Math.min(W - 8, Math.max(180, ctx.measureText(tagText).width + 14));
            const tagX = Math.max(2, Math.min(W - tagW - 2, gb[0]));
            const tagY = gb[1] >= 26 ? gb[1] - 24 : Math.min(H - 24, gb[3] + 4);
            ctx.fillStyle = 'rgba(14, 30, 24, 0.92)';
            ctx.fillRect(tagX, tagY, tagW, 20);
            ctx.fillStyle = '#58ffaa';
            ctx.fillText(tagText, tagX + 6, tagY + 14);
            ctx.restore();
          }

          if (evalResult.user_box && evalResult.user_box.length === 4) {
            const ub = evalResult.user_box;
            ctx.save();
            ctx.strokeStyle = '#ffd848';
            ctx.lineWidth = 3;
            ctx.setLineDash([5, 4]);
            ctx.strokeRect(ub[0], ub[1], ub[2] - ub[0], ub[3] - ub[1]);
            ctx.restore();
          } else if (evalResult.click_point && evalResult.click_point.length === 2) {
            const [cx, cy] = evalResult.click_point;
            ctx.save();
            ctx.strokeStyle = evalResult.verdict === 'correct' ? '#ffd848' : '#ff6868';
            ctx.lineWidth = 3;
            ctx.beginPath();
            ctx.arc(cx, cy, 12, 0, Math.PI * 2);
            ctx.stroke();
            ctx.beginPath();
            ctx.moveTo(cx - 18, cy); ctx.lineTo(cx + 18, cy);
            ctx.moveTo(cx, cy - 18); ctx.lineTo(cx, cy + 18);
            ctx.stroke();
            ctx.restore();
          }
        }
      }

      function toCanvasCoords(cvs, clientX, clientY) {
        const rect = cvs.getBoundingClientRect();
        const scaleX = 720 / Math.max(1, rect.width);
        const scaleY = 420 / Math.max(1, rect.height);
        return {
          x: Math.max(0, Math.min(720, (clientX - rect.left) * scaleX)),
          y: Math.max(0, Math.min(420, (clientY - rect.top) * scaleY)),
        };
      }

      async function handleSubmission(clickPt, boxArr) {
        if (busy) return;
        busy = true;
        const p = puzzles[pIdx];
        const elapsed = Math.max(0.5, (performance.now() - tStart) / 1000);
        Sfx.select();
        evalResult = await AITutor.submitVisionPuzzle(
          p.puzzle_id,
          clickPt ? clickPt.x : null,
          clickPt ? clickPt.y : null,
          boxArr,
          elapsed
        );
        busy = false;
        if (evalResult.verdict === 'correct') {
          Sfx.statUp();
          if (typeof Game !== 'undefined' && Game.player && Game.player.party && Game.player.party[0]) {
            Game.player.party[0].exp = (Game.player.party[0].exp || 0) + (evalResult.xp_gained || 45);
          }
        } else if (evalResult.verdict === 'partial') {
          Sfx.select();
        } else {
          Sfx.statDown();
        }
        render();
      }

      function render() {
        const p = puzzles[pIdx];
        const live = typeof AITutor !== 'undefined' && AITutor.isOnline();
        const pills = puzzles.map((item, idx) => {
          const tag = `C${item.concept_id}-${idx % 2 === 0 ? 'A' : 'B'}`;
          return `<button type="button" class="ai-btn-mini" data-pidx="${idx}" style="padding:3px 7px;${idx === pIdx ? 'border-color:#58f898;color:#58f898' : ''}">${tag}</button>`;
        }).join('');

        let statusFooter = '';
        if (evalResult) {
          const cid = evalResult.concept_id;
          const mBefore = Math.round(((evalResult.mastery_before && evalResult.mastery_before[cid]) || 0.4) * 1000) / 10;
          const mAfter = Math.round(((evalResult.mastery_after && evalResult.mastery_after[cid]) || 0.5) * 1000) / 10;
          const vCol = evalResult.verdict === 'correct' ? '#58f898' : (evalResult.verdict === 'partial' ? '#f8d048' : '#ff8080');
          statusFooter = `
            <div style="flex-shrink:0;max-height:64px;overflow-y:auto;background:#0d1624;border:1px solid ${vCol};border-radius:5px;padding:4px 8px;margin-top:4px">
              <div style="font-size:7.5px;color:${vCol};margin-bottom:2px">
                ${escHtml(evalResult.graded_by)} &middot; IoU: ${evalResult.iou} &middot; DKT C${cid}: ${mBefore}% &rarr; <strong>${mAfter}%</strong> (+${evalResult.xp_gained || 0} EXP)
              </div>
              <div style="font-family:var(--dialog-font);font-size:14px;color:#dce8f6;line-height:1.18">
                ${escHtml(evalResult.feedback)}
              </div>
            </div>
          `;
        } else {
          statusFooter = `
            <div style="flex-shrink:0;font-family:var(--dialog-font);font-size:14.5px;color:#9cc4e8;margin-top:4px;line-height:1.15">
              &#128070; <strong>Click</strong> OR <strong>click-and-drag a box</strong> around the target component on the figure above! (100% Privacy-First Vision AI)
            </div>
          `;
        }

        const vqaQ = p.vlm_vqa_question || `Explain how [${p.target_label}] functions inside ${p.concept_title}.`;
        const vqaRef = p.vlm_vqa_reference || p.explanation || '';
        const stInfo = (typeof AITutor !== 'undefined' && AITutor.getStatus) ? AITutor.getStatus() : {};
        const modInfo = stInfo.models || {};
        const vlmShort = (modInfo.vlm && modInfo.vlm.short_name) || 'Qwen3-VL-8B';
        const dinoShort = ((modInfo.dino && modInfo.dino.name) || 'LLMDet-Large').replace(/\s*\(Offline Fallback\)/i, '');

        scr.innerHTML = `
          <div class="kq-journal-win" style="padding:8px 12px;overflow:hidden">
            <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;flex-wrap:nowrap;flex-shrink:0;margin-bottom:4px">
              <div class="quest-title-badge" style="color:#58f898;font-size:9px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis">LAB MONITOR &mdash; ${escHtml(vlmShort)} + ${escHtml(dinoShort.toUpperCase())}</div>
              <div style="display:flex;align-items:center;gap:5px;flex-shrink:0">
                <span class="ai-dot ${live ? '' : 'offline'}"></span>
                <span style="font-size:7px;color:${live ? '#78f098' : '#f8b848'};white-space:nowrap">${live ? 'CUDA LIVE' : 'CACHED'}</span>
                <button type="button" class="ai-btn-mini" id="dino-new-course-btn" style="padding:4px 7px;border-color:#58f898;color:#58f898">+ COURSE</button>
                <button type="button" class="ai-btn-mini" id="dino-next-btn" style="padding:4px 7px">NEXT &rarr;</button>
                <button type="button" class="ai-btn-mini" id="dino-close-btn" style="padding:4px 7px">&#10005;</button>
              </div>
            </div>
            <div style="display:flex;gap:4px;flex-wrap:nowrap;overflow-x:auto;flex-shrink:0;margin-bottom:4px">${pills}</div>
            <div style="flex-shrink:0;background:#142238;border:1px solid #3c6ea8;border-radius:5px;padding:4px 8px;margin-bottom:4px;font-family:var(--dialog-font);font-size:14.5px;line-height:1.18;color:#f8e078">
              ${escHtml(p.prompt)}
            </div>
            <div style="flex:1 1 0;min-height:140px;position:relative;display:flex;align-items:center;justify-content:center;background:#0a101a;border:2px solid #2e4668;border-radius:6px;overflow:hidden;padding:2px">
              <canvas id="dino-diagram-canvas" width="720" height="420" style="height:100%;width:auto;max-width:100%;max-height:100%;aspect-ratio:720/420;display:block;cursor:crosshair;touch-action:none"></canvas>
            </div>
            ${statusFooter}
            <div style="flex-shrink:0;background:#101b2c;border:1px solid #3a5c88;border-radius:5px;padding:5px 8px;margin-top:4px">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:3px">
                <span style="font-size:7.5px;color:#68c8ff">VLM VISUAL QUESTION (${escHtml(vlmShort)} &rarr; DeBERTa-v3 Grader):</span>
                <button type="button" class="ai-btn-mini" id="dino-vqa-fill" style="padding:3px 7px">Auto-Fill</button>
              </div>
              <div style="font-family:var(--dialog-font);font-size:14px;line-height:1.15;color:#e4eef8;margin-bottom:3px">${escHtml(vqaQ)}</div>
              <div style="display:flex;gap:6px">
                <input type="text" id="dino-vqa-input" placeholder="Type 1-sentence answer about this diagram..." style="flex:1;background:#09111c;color:#fff;border:1px solid #35567e;border-radius:4px;padding:3px 7px;font-family:var(--dialog-font);font-size:14px" />
                <button type="button" class="ai-btn-primary" id="dino-vqa-submit" style="width:auto;padding:3px 9px;font-size:8px">GRADE VQA</button>
              </div>
              <div id="dino-vqa-out" style="font-family:var(--dialog-font);font-size:13.5px;color:#88e8a8;margin-top:2px"></div>
            </div>
          </div>
        `;

        const closeBtn = scr.querySelector('#dino-close-btn');
        if (closeBtn) closeBtn.onclick = closeScreen;
        const newCourseBtn = scr.querySelector('#dino-new-course-btn');
        if (newCourseBtn) {
          newCourseBtn.onclick = async () => {
            if (unsub) { unsub(); unsub = null; }
            scr.remove();
            await questScreen(2);
            resolve();
          };
        }
        const vqaFillBtn = scr.querySelector('#dino-vqa-fill');
        if (vqaFillBtn) {
          vqaFillBtn.onclick = () => {
            const inp = scr.querySelector('#dino-vqa-input');
            if (inp) inp.value = vqaRef;
            Sfx.cursor();
          };
        }
        const vqaSubBtn = scr.querySelector('#dino-vqa-submit');
        if (vqaSubBtn) {
          vqaSubBtn.onclick = async () => {
            const inp = scr.querySelector('#dino-vqa-input');
            const outEl = scr.querySelector('#dino-vqa-out');
            const ans = (inp && inp.value.trim()) || vqaRef;
            if (!ans) return;
            vqaSubBtn.disabled = true;
            vqaSubBtn.textContent = 'GRADING...';
            Sfx.select();
            try {
              const res = await AITutor.submitVisionVQA(p.concept_id, ans, 9.5);
              const pct = Math.round((res.score || 0) * 100);
              const col = res.verdict === 'correct' ? '#58f898' : (res.verdict === 'partial' ? '#f8d048' : '#ff8080');
              if (outEl) {
                outEl.style.color = col;
                outEl.innerHTML = `<strong>DeBERTa-v3 Verdict: ${escHtml((res.verdict || '').toUpperCase())} (${pct}%)</strong> in ${res.grader_latency_ms || 12}ms &mdash; DKT C${p.concept_id} Mastery Updated!`;
              }
              if (res.verdict === 'correct') Sfx.statUp();
            } catch (e) {
              if (outEl) outEl.textContent = 'Start server.py to grade live with DeBERTa-v3!';
            }
            vqaSubBtn.disabled = false;
            vqaSubBtn.textContent = 'GRADE VQA';
          };
        }
        const nextBtn = scr.querySelector('#dino-next-btn');
        if (nextBtn) {
          nextBtn.onclick = () => {
            pIdx = (pIdx + 1) % puzzles.length;
            evalResult = null;
            tStart = performance.now();
            Sfx.cursor();
            render();
          };
        }
        scr.querySelectorAll('[data-pidx]').forEach(b => {
          b.onclick = () => {
            pIdx = parseInt(b.dataset.pidx, 10);
            evalResult = null;
            tStart = performance.now();
            Sfx.cursor();
            render();
          };
        });

        const cvs = scr.querySelector('#dino-diagram-canvas');
        drawDiagramCanvas(cvs, p);

        if (cvs) {
          cvs.onpointerdown = (e) => {
            if (busy) return;
            cvs.setPointerCapture(e.pointerId);
            dragStart = toCanvasCoords(cvs, e.clientX, e.clientY);
            dragCurr = { ...dragStart };
            drawDiagramCanvas(cvs, p);
          };
          cvs.onpointermove = (e) => {
            if (!dragStart) return;
            dragCurr = toCanvasCoords(cvs, e.clientX, e.clientY);
            drawDiagramCanvas(cvs, p);
          };
          cvs.onpointerup = async (e) => {
            if (!dragStart) return;
            const endPt = toCanvasCoords(cvs, e.clientX, e.clientY);
            const dx = Math.abs(endPt.x - dragStart.x);
            const dy = Math.abs(endPt.y - dragStart.y);
            const startCopy = { ...dragStart };
            dragStart = null;
            dragCurr = null;
            if (dx >= 14 && dy >= 14) {
              await handleSubmission(null, [startCopy.x, startCopy.y, endPt.x, endPt.y]);
            } else {
              await handleSubmission(endPt, null);
            }
          };
        }
      }

      render();
      armInput();
    });
  }

  // ----- Title Screen Course Upload Gate (NEW GAME unlocks only after course upload completes) -----
  function titleCourseMenu({ hasSave = false } = {}) {
    return new Promise((resolve) => {
      let uploadedCourse = (typeof AITutor !== 'undefined' && AITutor.getUploadedCourse)
        ? AITutor.getUploadedCourse()
        : null;
      let uploading = false;
      let progressPct = uploadedCourse ? 100 : 0;
      let progressStep = uploadedCourse
        ? `Ready! "${uploadedCourse.course_title}" (${uploadedCourse.num_photos_extracted || 0} photos extracted)`
        : 'Insert a PDF, PPTX, Word (.docx), or slide image to unlock NEW GAME.';
      let errorMsg = '';

      const wrap = document.createElement('div');
      wrap.className = 'ts-overlay';
      menuLayer.appendChild(wrap);

      function done(result) {
        wrap.remove();
        Input.clearPressed();
        resolve(result);
      }

      function render() {
        const unlocked = Boolean(uploadedCourse && !uploading);
        const stMeta = (typeof AITutor !== 'undefined' && AITutor.getStatus) ? AITutor.getStatus() : {};
        const vlmTag = ((stMeta.models && stMeta.models.vlm && stMeta.models.vlm.short_name) || 'QWEN3-VL-8B').toUpperCase();
        const dinoTag = ((stMeta.models && stMeta.models.dino && stMeta.models.dino.name) || 'LLMDET-LARGE')
          .toUpperCase()
          .replace(/\s*\(OFFLINE FALLBACK\)/i, ' · OFFLINE');
        const statusIcon = unlocked ? 'checked_icon.png' : 'ongoing_icon.png';
        wrap.innerHTML = `
          <div class="ts-card ts-menu-card">
            <div class="ts-tab">MAIN MENU</div>
            <div class="ts-menu-stack">
              ${hasSave ? '<button type="button" id="ts-continue" class="ts-btn">CONTINUE</button>' : ''}
              <button type="button" id="ts-newgame" class="ts-btn ${unlocked ? 'ts-btn-primary' : 'ts-btn-locked'}" ${unlocked ? '' : 'disabled'}>
                ${unlocked ? '&#9654; NEW GAME' : '&#128274; NEW GAME'}
              </button>
              <button type="button" id="ts-import" class="ts-btn ts-btn-sm">IMPORT CODE</button>
              <button type="button" id="ts-customize" class="ts-btn ts-btn-sm">CUSTOMIZE</button>
              <div class="ts-demo-row">
                <button type="button" id="ts-demo" class="ts-btn ts-btn-sm ts-btn-demo">&#9658; BATTLE</button>
                <button type="button" id="ts-demo-ow" class="ts-btn ts-btn-sm ts-btn-ow">&#9733; WORLD</button>
              </div>
            </div>
            <div class="ts-menu-hint ${unlocked ? 'ready' : ''}">
              ${unlocked ? 'Course verified! Click NEW GAME to begin.' : 'Upload a course on the right to unlock NEW GAME.'}
            </div>
          </div>

          <div class="ts-card ts-course-card ${unlocked ? 'ts-card-ready' : ''}">
            <div class="ts-card-top">
              <div class="ts-tab ${unlocked ? 'ts-tab-ready' : ''}">
                <img class="ts-badge-icon" src="assets/ui/quest/${statusIcon}" alt="" onerror="this.style.display='none'" />
                <span>INSERT COURSE</span>
              </div>
              <div class="ts-model-pill">${escHtml(vlmTag)} + ${escHtml(dinoTag)}</div>
            </div>
            <div class="ts-file-slot">
              <input type="file" id="ts-course-file" class="ts-file-input" accept=".pdf,.pptx,.ppt,.docx,.doc,image/*" ${uploading ? 'disabled' : ''} />
            </div>
            <div class="ts-course-row">
              <input type="text" id="ts-course-title" class="ts-title-input" ${uploading ? 'disabled' : ''} value="${escHtml((uploadedCourse && uploadedCourse.course_title) || '')}" placeholder="Course Title (auto-filled from file name)" />
              <button type="button" id="ts-upload-btn" class="ts-btn ts-btn-upload" ${uploading ? 'disabled' : ''}>
                ${uploading ? 'ANALYZING...' : (unlocked ? 'RE-UPLOAD' : '&#9889; UPLOAD')}
              </button>
            </div>
            <div class="ts-prog-track">
              <div id="ts-prog-bar" class="ts-prog-fill ${unlocked ? 'ready' : ''}" style="width:${progressPct}%"></div>
            </div>
            <div class="ts-status-row ${errorMsg ? 'err' : (unlocked ? 'ready' : '')}">
              <img class="ts-badge-icon" src="assets/ui/quest/${statusIcon}" alt="" onerror="this.style.display='none'" />
              <span id="ts-prog-text">${escHtml(errorMsg || progressStep)}</span>
            </div>
          </div>
        `;

        const contBtn = wrap.querySelector('#ts-continue');
        if (contBtn) {
          contBtn.onclick = () => { Sfx.select(); done({ action: 'CONTINUE' }); };
        }
        const impBtn = wrap.querySelector('#ts-import');
        if (impBtn) {
          impBtn.onclick = () => { Sfx.select(); done({ action: 'IMPORT CODE' }); };
        }
        const custBtn = wrap.querySelector('#ts-customize');
        if (custBtn) {
          custBtn.onclick = async () => {
            Sfx.select();
            custBtn.disabled = true;
            try { await customizeModal(); } finally {
              custBtn.disabled = false;
            }
          };
        }
        const demoBtn = wrap.querySelector('#ts-demo');
        if (demoBtn) {
          demoBtn.onclick = () => { Sfx.select(); done({ action: 'DEMO BATTLE' }); };
        }
        const demoOwBtn = wrap.querySelector('#ts-demo-ow');
        if (demoOwBtn) {
          demoOwBtn.onclick = () => { Sfx.select(); done({ action: 'DEMO OVERWORLD' }); };
        }
        const newBtn = wrap.querySelector('#ts-newgame');
        if (newBtn) {
          newBtn.onclick = () => {
            if (!unlocked) {
              Sfx.statDown();
              toast('Insert a course and wait for upload to complete first!');
              return;
            }
            Sfx.select();
            done({ action: 'NEW GAME', course: uploadedCourse });
          };
        }

        const fileEl = wrap.querySelector('#ts-course-file');
        const titleEl = wrap.querySelector('#ts-course-title');
        if (fileEl) {
          fileEl.onchange = () => {
            if (fileEl.files && fileEl.files[0] && titleEl && !titleEl.value.trim()) {
              titleEl.value = fileEl.files[0].name.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim();
            }
          };
        }

        const upBtn = wrap.querySelector('#ts-upload-btn');
        if (upBtn) {
          upBtn.onclick = async () => {
            if (uploading) return;
            const hasFile = Boolean(fileEl && fileEl.files && fileEl.files[0]);
            if (!hasFile) {
              errorMsg = 'Please select a .pdf, .pptx, .docx, or image file first!';
              Sfx.statDown();
              render();
              return;
            }
            const fileObj = fileEl.files[0];
            const fileName = fileObj.name;
            const titleVal = (titleEl && titleEl.value.trim()) || fileName.replace(/\.[^.]+$/, '').replace(/[_-]+/g, ' ').trim();

            uploading = true;
            uploadedCourse = null;
            errorMsg = '';
            progressPct = 4;
            progressStep = `Reading '${fileName}' and uploading to Kaggle GPU server...`;
            Sfx.select();
            render();

            const fileB64 = await new Promise((resB64) => {
              const reader = new FileReader();
              reader.onload = () => resB64(reader.result);
              reader.onerror = () => resB64(null);
              reader.readAsDataURL(fileObj);
            });

            if (!fileB64) {
              uploading = false;
              errorMsg = 'Failed to read selected file.';
              progressPct = 0;
              render();
              return;
            }

            try {
              const res = await AITutor.ingestCustomCourse(
                {
                  courseTitle: titleVal,
                  rawNotes: '',
                  fileName,
                  fileBase64: fileB64,
                  profile: 'average',
                },
                (pct, stepMsg) => {
                  progressPct = Math.max(progressPct, Number(pct) || 10);
                  progressStep = stepMsg || 'Analyzing with Qwen3-VL-8B + LLMDet-Large...';
                  const bar = wrap.querySelector('#ts-prog-bar');
                  const txt = wrap.querySelector('#ts-prog-text');
                  if (bar) bar.style.width = `${progressPct}%`;
                  if (txt) txt.textContent = `${progressPct}% — ${progressStep}`;
                }
              );
              uploading = false;
              progressPct = 100;
              uploadedCourse = {
                course_id: res.course_id,
                course_title: res.course_title || titleVal,
                num_photos_extracted: res.num_photos_extracted || 0,
                source_file: res.source_file || fileName,
              };
              progressStep = `Course ready! "${uploadedCourse.course_title}" (${uploadedCourse.num_photos_extracted} extracted photos & 10 VLM/DINO puzzles).`;
              Sfx.statUp();
              render();
            } catch (err) {
              uploading = false;
              progressPct = 0;
              errorMsg = `Upload error: ${err && err.message ? err.message : 'Check server connection.'}`;
              Sfx.statDown();
              render();
            }
          };
        }
      }

      render();
    });
  }

  // ----- Interactive Stage 4 LLM Overworld NPC Q&A Chat Modal -----
  function npcChatModal(opts = {}) {
    return new Promise((resolve) => {
      const npcKey = opts.npcKey || 'prof_ada';
      const speaker = opts.speaker || String(npcKey).replace(/^tr_/, '').toUpperCase();
      const st = (typeof AITutor !== 'undefined' && AITutor.getStatus) ? AITutor.getStatus() : {};
      const story = (typeof AITutor !== 'undefined' && AITutor.getCourseStory) ? AITutor.getCourseStory() : null;
      const courseTitle = st.course_title || 'KnowledgeQuest';
      const concepts = Array.isArray(st.concepts) ? st.concepts : [];
      const isFr = (story && story.language === 'French')
        || /[éèêëàâçùûîïôœ]/i.test(courseTitle + ' ' + ((concepts[0] && concepts[0].title) || ''));
      const greeting = opts.greeting
        || (story && story.npc_greetings && story.npc_greetings[npcKey])
        || (isFr
          ? `${speaker} : Pose-moi n'importe quelle question sur "${courseTitle}" !`
          : `${speaker}: Ask me anything about "${courseTitle}" — I'll keep it sharp and funny!`);

      const c0 = (concepts[0] && (concepts[0].short_title || concepts[0].title)) || courseTitle;
      const cWeak = concepts.length
        ? concepts.reduce((a, b) => ((a.mastery || 0) <= (b.mastery || 0) ? a : b))
        : null;
      const weakName = (cWeak && (cWeak.short_title || cWeak.title)) || c0;
      const quickPrompts = isFr
        ? [
            `Explique-moi simplement : ${c0.slice(0, 26)}`,
            `Quel est mon point faible et un indice sur ${weakName.slice(0, 22)} ?`,
            `Donne-moi une astuce piège pour battre les dresseurs !`,
          ]
        : [
            `Explain ${c0.slice(0, 28)} simply!`,
            `What is my weakest topic (${weakName.slice(0, 22)}) and a key clue?`,
            `Give me a sneaky tip to beat the upcoming trainers!`,
          ];

      const messages = [{ role: 'npc', text: greeting, meta: story && story.model_name ? story.model_name : 'Stage 4 LLM' }];
      let busy = false;

      const backdrop = document.createElement('div');
      backdrop.className = 'ai-modal-backdrop';
      const card = document.createElement('div');
      card.className = 'ai-modal-card npc-chat-card';
      backdrop.appendChild(card);
      menuLayer.appendChild(backdrop);

      function closeModal() {
        window.removeEventListener('keydown', onKey, true);
        backdrop.remove();
        Input.clearPressed();
        resolve();
      }

      function onKey(e) {
        if (e.key === 'Escape') {
          e.preventDefault();
          e.stopPropagation();
          Sfx.cancel();
          closeModal();
        }
      }

      async function sendQuestion(rawQ) {
        const q = String(rawQ || '').trim();
        if (!q || busy) return;
        busy = true;
        messages.push({ role: 'user', text: q });
        messages.push({ role: 'thinking', text: isFr ? `${speaker} réfléchit à une réponse futée...` : `${speaker} is cooking up a witty answer...` });
        Sfx.select();
        render();

        let res = null;
        if (typeof AITutor !== 'undefined' && AITutor.chatWithNpc) {
          res = await AITutor.chatWithNpc(npcKey, q);
        }
        messages.pop(); // remove thinking placeholder
        if (res && res.reply) {
          const metaTag = res.model_name
            ? `${res.model_name}${res.matched_concept ? ' · ' + res.matched_concept.slice(0, 24) : ''}`
            : 'Stage 4 LLM';
          messages.push({ role: 'npc', text: res.reply, meta: metaTag });
          Sfx.statUp();
        } else {
          messages.push({
            role: 'npc',
            text: isFr ? `${speaker} : Mon signal labo grésille ! Réessaie dans une seconde.` : `${speaker}: My lab radio glitched! Ask me again in a second.`,
            meta: 'Fallback',
          });
        }
        busy = false;
        render();
      }

      function render() {
        const llmModels = st.models && st.models.llm ? st.models.llm : null;
        const badgeTxt = (llmModels && llmModels.mode === 'live')
          ? `${llmModels.reasoner.name} + ${llmModels.stylizer.name}`
          : 'Stage 4 LLM NPC Tutor';

        const logHtml = messages.map(m => {
          if (m.role === 'user') {
            return `<div class="npc-msg user"><span class="npc-msg-who">YOU</span><div>${escHtml(m.text)}</div></div>`;
          }
          if (m.role === 'thinking') {
            return `<div class="npc-msg thinking">${escHtml(m.text)}</div>`;
          }
          return `<div class="npc-msg npc">
            <div class="npc-msg-head"><span>${escHtml(speaker)}</span><span class="npc-msg-meta">${escHtml(m.meta || '')}</span></div>
            <div>${escHtml(m.text)}</div>
          </div>`;
        }).join('');

        const chipsHtml = quickPrompts.map((qp, idx) =>
          `<button type="button" class="npc-chip-btn" data-qidx="${idx}" ${busy ? 'disabled' : ''}>${escHtml(qp)}</button>`
        ).join('');

        card.innerHTML = `
          <div class="ai-top-bar">
            <div style="display:flex;align-items:center;gap:6px">
              <span class="ai-dot ${(typeof AITutor !== 'undefined' && AITutor.isOnline()) ? '' : 'offline'}"></span>
              <span class="ai-badge-rl">${escHtml(speaker)} &mdash; COURSE INTEL CHAT</span>
            </div>
            <div style="display:flex;align-items:center;gap:6px">
              <span class="ai-llm-chip">${escHtml(badgeTxt)}</span>
              <button type="button" class="ai-btn-mini" id="npc-chat-close">CLOSE [ESC]</button>
            </div>
          </div>
          <div class="npc-chat-log" id="npc-chat-log">${logHtml}</div>
          <div class="npc-chips-row">${chipsHtml}</div>
          <div class="npc-input-row">
            <input type="text" id="npc-chat-input" class="npc-chat-input" placeholder="${isFr ? 'Pose ta question sur le cours / PDF...' : 'Ask anything about this course / PDF...'}" ${busy ? 'disabled' : ''} />
            <button type="button" class="ai-btn-primary" id="npc-chat-send" ${busy ? 'disabled' : ''}>${isFr ? 'ENVOYER' : 'ASK'} &rarr;</button>
          </div>
        `;

        const logEl = card.querySelector('#npc-chat-log');
        if (logEl) logEl.scrollTop = logEl.scrollHeight;

        const closeBtn = card.querySelector('#npc-chat-close');
        if (closeBtn) closeBtn.onclick = () => { Sfx.cancel(); closeModal(); };

        const inp = card.querySelector('#npc-chat-input');
        const sendBtn = card.querySelector('#npc-chat-send');
        if (sendBtn && inp) {
          sendBtn.onclick = () => sendQuestion(inp.value);
          inp.onkeydown = (e) => {
            if (e.key === 'Enter') {
              e.preventDefault();
              e.stopPropagation();
              sendQuestion(inp.value);
            }
          };
          if (!busy) setTimeout(() => inp.focus(), 20);
        }

        card.querySelectorAll('.npc-chip-btn').forEach(btn => {
          btn.onclick = () => {
            const idx = parseInt(btn.dataset.qidx, 10);
            sendQuestion(quickPrompts[idx]);
          };
        });
      }

      window.addEventListener('keydown', onKey, true);
      render();
    });
  }

  // ----- Oral Presentation Coach & Gemma 4 Oral Verifier Modal (`Models/OralCoach` + `Models/OralVerifier`) -----
  function oralCoachScreen(initialMode = 'coach') {
    return new Promise((resolve) => {
      const st = (typeof AITutor !== 'undefined' && AITutor.getStatus) ? AITutor.getStatus() : {};
      const courseTitle = st.course_title || 'General Presentation';
      const concepts = Array.isArray(st.concepts) ? st.concepts : [];
      const weakConcept = concepts.length
        ? concepts.reduce((a, b) => ((a.mastery || 0) <= (b.mastery || 0) ? a : b))
        : null;
      const practiceTopic = (weakConcept && (weakConcept.short_title || weakConcept.title)) || courseTitle;
      const isFr = /[éèêëàâçùûîïôœ]/i.test(courseTitle) || (st.course_story && st.course_story.language === 'French');

      const backdrop = document.createElement('div');
      backdrop.className = 'ai-modal-backdrop';
      const card = document.createElement('div');
      card.className = 'ai-modal-card oral-coach-card';
      backdrop.appendChild(card);
      menuLayer.appendChild(backdrop);

      const BAR_SPEC = [
        { key: 'stress', label: 'STRESS', highBad: true },
        { key: 'confidence', label: 'CONFIDENCE', highBad: false },
        { key: 'energy', label: 'ENERGY', highBad: false },
        { key: 'positivity', label: 'POSITIVITY', highBad: false },
        { key: 'eye_contact', label: 'EYE CONTACT', highBad: false, pct: true },
        { key: 'expressiveness', label: 'EXPRESS.', highBad: false },
        { key: 'pace', label: 'PACE', highBad: null },
      ];

      function zoneFor(v, highBad) {
        if (v === null || v === undefined) return 'good';
        if (highBad === null) {
          const d = Math.abs(v - 0.5);
          return d > 0.3 ? 'bad' : (d > 0.2 ? 'warn' : 'good');
        }
        if (highBad) return v > 0.7 ? 'bad' : (v > 0.5 ? 'warn' : 'good');
        return v < 0.2 ? 'bad' : (v < 0.35 ? 'warn' : 'good');
      }

      card.innerHTML = `
        <div class="oral-top-bar">
          <div style="display:flex;align-items:center;gap:6px">
            <span class="ai-dot" id="oc-net-dot"></span>
            <span class="ai-badge-rl">ORAL STUDIO PC</span>
            <span class="oral-lv-badge" id="oc-lv-badge">LV 1</span>
            <div class="oral-xp-track"><div class="oral-xp-fill" id="oc-xp-fill" style="width:0%"></div></div>
            <span style="font-family:var(--px-font);font-size:7px;color:#b8d0e8" id="oc-xp-txt">0 XP</span>
          </div>
          <div style="display:flex;align-items:center;gap:5px">
            <button type="button" class="ai-btn-mini oral-btn-toggle" id="oc-sound-btn">[S] SOUND ON</button>
            <button type="button" class="ai-btn-mini oral-btn-toggle off" id="oc-voice-btn">[V] VOICE OFF</button>
            <button type="button" class="ai-btn-mini" id="oc-desktop-btn" style="display:none">DESKTOP</button>
            <button type="button" class="ai-btn-mini" id="oc-close-btn">CLOSE [ESC]</button>
          </div>
        </div>
        <div class="oral-mode-tabs">
          <button type="button" class="oral-mode-btn ${initialMode === 'verify' ? '' : 'active'}" id="oc-tab-coach">[1] PRESENTATION TRAINING</button>
          <button type="button" class="oral-mode-btn verify ${initialMode === 'verify' ? 'active' : ''}" id="oc-tab-verify">[2] ORAL VERIFIER (GEMMA 4)</button>
        </div>
        <div class="oral-topic-strip">
          <span><b>COURSE:</b> ${escHtml(courseTitle.slice(0, 30))} &mdash; <b>TOPIC:</b> ${escHtml(practiceTopic.slice(0, 32))}</span>
          <span style="font-family:var(--px-font);font-size:7px;color:#8cc8f8" id="oc-backend-txt">checking...</span>
        </div>

        <!-- MODE 1: Unified Presentation Training ([A] Live Delivery + [B] Prepared Script & Speech Report) -->
        <div class="oral-coach-shell" id="oc-coach-pane" style="${initialMode === 'verify' ? 'display:none' : ''}">
          <div class="psa-sub-bar">
            <div style="display:flex;gap:5px;flex-wrap:wrap">
              <button type="button" class="psa-sub-btn active" id="oc-sub-live">[A] LIVE DELIVERY (CAM + MIC)</button>
              <button type="button" class="psa-sub-btn" id="oc-sub-report">[B] SCRIPT &amp; SPEECH REPORT</button>
            </div>
            <span class="psa-status-txt" id="oc-sub-hint">Record live delivery, then finish &amp; compare with your prepared script!</span>
          </div>

          <div class="oral-layout" id="oc-live-subpane" style="margin-top:0;flex:1;min-height:0">
            <div class="oral-left">
              <div class="oral-cam-wrap">
                <canvas class="oral-cam-canvas" id="oc-cam-canvas" width="320" height="196"></canvas>
              </div>
              <div class="oral-subtitles" id="oc-subtitles">Waiting for speech... talk normally for 30s to calibrate.</div>
              <div class="oral-tip-box" id="oc-tip-box">
                <div class="oral-tip-head">
                  <span id="oc-tip-lvl">COACH READY</span>
                  <span id="oc-tip-strat">CALIBRATE 30S</span>
                </div>
                <div class="oral-tip-text" id="oc-tip-text">Speak naturally about ${escHtml(practiceTopic)} &mdash; the coach builds your voice &amp; gaze baseline first.</div>
                <div class="oral-tip-why" id="oc-tip-why">Tips appear automatically with citations when stress spikes, pace rushes, or eye contact drops.</div>
                <div class="oral-tip-cite" id="oc-tip-cite"></div>
              </div>
            </div>
            <div class="oral-right">
              <div class="oral-ctrl-strip">
                <span><b id="oc-timer">00:00</b> &bull; <span id="oc-calib-txt">CAL 0%</span></span>
                <span>MIC <span id="oc-mic-txt">--</span></span>
                <button type="button" class="ai-btn-primary" style="padding:4px 9px;font-size:7.5px" id="oc-toggle-btn">RETRY CAM/MIC</button>
              </div>
              <div class="oral-bars-card" id="oc-bars-card">
                ${BAR_SPEC.map(b => `
                  <div class="oral-bar-row" id="oc-row-${b.key}">
                    <span>${b.label}</span>
                    <div class="oral-bar-track"><div class="oral-bar-fill good" id="oc-fill-${b.key}" style="width:0%"></div></div>
                    <span style="text-align:right" id="oc-val-${b.key}">--</span>
                  </div>
                `).join('')}
              </div>
              <div class="oral-metrics-row">
                <span id="oc-fillers-txt">FILLERS: --</span>
                <span id="oc-feeling-txt">FEELING: --</span>
                <span id="oc-popups-txt" style="color:#78f098"></span>
              </div>
              <div class="psa-live-take-bar">
                <span id="oc-take-dur">TAKE 00:00</span>
                <div style="display:flex;gap:4px">
                  <button type="button" class="ai-btn-mini" id="oc-take-arm-btn" title="Load course outline as prepared script">ARM SCRIPT</button>
                  <button type="button" class="ai-btn-mini off" id="oc-take-reset-btn">NEW TAKE</button>
                  <button type="button" class="ai-btn-primary" style="padding:3px 7px;font-size:6.5px" id="oc-take-finish-btn">FINISH &amp; ANALYZE &#9654;</button>
                </div>
              </div>
              <div class="oral-warn-box" id="oc-warn-box" style="display:none"></div>
            </div>
          </div>

          <div id="oc-psa-subpane" style="display:none;flex:1;min-height:0;flex-direction:column"></div>
        </div>

        <!-- MODE 2: Oral Explanation Verifier (Eya — Gemma 4 E4B) -->
        <div class="ov-panel" id="ov-verify-pane" style="${initialMode === 'verify' ? '' : 'display:none'}">
          <div class="ov-worker-row">
            <span style="font-family:var(--px-font);font-size:6.5px;color:#c8b0ff;white-space:nowrap">GEMMA 4 WORKER (NB2):</span>
            <input type="text" id="ov-worker-inp" class="ov-input" style="flex:1;min-width:140px" placeholder="Optional Notebook 2 URL (https://....trycloudflare.com)">
            <button type="button" id="ov-worker-btn" class="ov-file-label">CONNECT</button>
          </div>
          <div class="ov-controls-grid">
            <div class="ov-box">
              <div class="ov-box-title">
                <span>COURSE SLIDES (PDF)</span>
                <label class="ov-file-label">UPLOAD PDF<input type="file" id="ov-pdf-file" accept=".pdf" style="display:none"></label>
              </div>
              <div class="ov-status-line" id="ov-pdf-status">Checking active course PDF...</div>
              <div class="ov-row-inline">
                <span style="font-family:var(--px-font);font-size:6.5px;color:#78f098">SCOPE: FULL COURSE (AUTO)</span>
                <span style="font-family:var(--px-font);font-size:6.5px;color:#9ab6d8">LANG:</span>
                <select id="ov-lang-sel" class="ov-input">
                  <option value="fr" ${isFr ? 'selected' : ''}>FR</option>
                  <option value="en" ${!isFr ? 'selected' : ''}>EN</option>
                </select>
              </div>
            </div>
            <div class="ov-box">
              <div class="ov-box-title">
                <span>SPOKEN EXPLANATION AUDIO</span>
                <label class="ov-file-label">UPLOAD MP3/WAV<input type="file" id="ov-audio-file" accept=".wav,.mp3,.ogg,.m4a,.webm" style="display:none"></label>
              </div>
              <div class="ov-row-inline">
                <button type="button" class="ov-rec-btn" id="ov-rec-btn">RECORD EXPLANATION</button>
                <span class="ov-status-line" id="ov-audio-status">Record mic or upload .mp3/.wav</span>
              </div>
              <audio id="ov-audio-preview" controls style="height:24px;width:100%;display:none"></audio>
            </div>
          </div>
          <div class="ov-run-row">
            <button type="button" class="ai-btn-primary" style="padding:5px 10px;font-size:7.5px" id="ov-run-btn" disabled>VERIFY WITH GEMMA 4</button>
            <div class="ov-prog-track"><div class="ov-prog-fill" id="ov-prog-fill" style="width:0%"></div></div>
            <span class="ov-status-line" style="max-width:290px" id="ov-prog-step">Record or upload audio to verify against your full course PDF.</span>
          </div>
          <div class="ov-results-scroll" id="ov-results-list">
            <div style="font-family:var(--dialog-font);font-size:15px;color:#b8d0e8;line-height:1.3">
              Explain any concept from your PDF slides in your own words. <b>Gemma 4 E4B</b> listens strictly to your audio first, searches all pages of your course PDF automatically, detects errors or flipped claims, and cites the exact page &amp; correction.
            </div>
          </div>
        </div>
      `;

      const tabCoachBtn = card.querySelector('#oc-tab-coach');
      const tabVerifyBtn = card.querySelector('#oc-tab-verify');
      const coachPane = card.querySelector('#oc-coach-pane');
      const verifyPane = card.querySelector('#ov-verify-pane');
      const subLiveBtn = card.querySelector('#oc-sub-live');
      const subReportBtn = card.querySelector('#oc-sub-report');
      const subHintEl = card.querySelector('#oc-sub-hint');
      const liveSubPane = card.querySelector('#oc-live-subpane');
      const psaSubPane = card.querySelector('#oc-psa-subpane');
      const takeDurEl = card.querySelector('#oc-take-dur');
      const takeArmBtn = card.querySelector('#oc-take-arm-btn');
      const takeResetBtn = card.querySelector('#oc-take-reset-btn');
      const takeFinishBtn = card.querySelector('#oc-take-finish-btn');
      const ovWorkerInp = card.querySelector('#ov-worker-inp');
      const ovWorkerBtn = card.querySelector('#ov-worker-btn');
      const ovPdfFile = card.querySelector('#ov-pdf-file');
      const ovPdfStatus = card.querySelector('#ov-pdf-status');
      const ovLangSel = card.querySelector('#ov-lang-sel');
      const ovAudioFile = card.querySelector('#ov-audio-file');
      const ovRecBtn = card.querySelector('#ov-rec-btn');
      const ovAudioStatus = card.querySelector('#ov-audio-status');
      const ovAudioPreview = card.querySelector('#ov-audio-preview');
      const ovRunBtn = card.querySelector('#ov-run-btn');
      const ovProgFill = card.querySelector('#ov-prog-fill');
      const ovProgStep = card.querySelector('#ov-prog-step');
      const ovResultsList = card.querySelector('#ov-results-list');

      const camCanvas = card.querySelector('#oc-cam-canvas');
      const camCtx = camCanvas.getContext('2d');
      const netDot = card.querySelector('#oc-net-dot');
      const lvBadge = card.querySelector('#oc-lv-badge');
      const xpFill = card.querySelector('#oc-xp-fill');
      const xpTxt = card.querySelector('#oc-xp-txt');
      const soundBtn = card.querySelector('#oc-sound-btn');
      const voiceBtn = card.querySelector('#oc-voice-btn');
      const desktopBtn = card.querySelector('#oc-desktop-btn');
      const closeBtn = card.querySelector('#oc-close-btn');
      const backendTxt = card.querySelector('#oc-backend-txt');
      const subEl = card.querySelector('#oc-subtitles');
      const tipBox = card.querySelector('#oc-tip-box');
      const tipLvl = card.querySelector('#oc-tip-lvl');
      const tipStrat = card.querySelector('#oc-tip-strat');
      const tipText = card.querySelector('#oc-tip-text');
      const tipWhy = card.querySelector('#oc-tip-why');
      const tipCite = card.querySelector('#oc-tip-cite');
      const timerEl = card.querySelector('#oc-timer');
      const calibEl = card.querySelector('#oc-calib-txt');
      const micEl = card.querySelector('#oc-mic-txt');
      const toggleBtn = card.querySelector('#oc-toggle-btn');
      const fillersEl = card.querySelector('#oc-fillers-txt');
      const feelingEl = card.querySelector('#oc-feeling-txt');
      const popupsEl = card.querySelector('#oc-popups-txt');
      const warnBox = card.querySelector('#oc-warn-box');

      const video = document.createElement('video');
      video.muted = true;
      video.playsInline = true;
      video.autoplay = true;
      const capCanvas = document.createElement('canvas');
      capCanvas.width = 320;
      capCanvas.height = 240;
      const capCtx = capCanvas.getContext('2d');

      let closed = false;
      let activeMode = (initialMode === 'verify') ? 'verify' : 'coach';
      let activeSubMode = 'live'; // 'live' | 'report'
      let coachActive = false;
      let lastCoachSummary = null;
      let psaPanel = null;
      const liveRecChunks = [];
      let liveRecLen = 0;
      let liveTakeDirty = false;
      const liveTranscriptParts = [];
      let lastLiveSnapTranscript = '';
      const verifyStats = { runs: 0, claims: 0, correct: 0, incorrect: 0, xp: 0 };
      let ovPdfB64 = null;
      let ovPdfName = '';
      let ovAudioB64 = null;
      let ovAudioName = 'recording.wav';
      let ovAudioObjUrl = null;
      let ovRecActive = false;
      let ovRecStream = null;
      let ovRecCtx = null;
      let ovRecNode = null;
      let ovRecGain = null;
      let ovRecChunks = [];
      let ovRecLen = 0;
      let ovRecTimer = null;
      let ovRecStartT = 0;
      let ovRecRms = 0;
      let ovRecPeak = 0;
      let ovTranscriptHint = '';
      let ovBusy = false;

      let stream = null;
      let audioCtx = null;
      let scriptNode = null;
      let muteGain = null;
      let speechRec = null;
      let rafId = 0;
      let ingestTimer = null;
      let ingestInFlight = false;
      let voiceOn = false;
      let lastSeq = 0;
      let lastLevel = 1;
      let wasCalibrated = false;
      let lastTipId = null;
      let tipFullText = '';
      let tipStartT = 0;
      let tipBlipped = 0;
      let latestState = null;
      let pendingTranscript = '';
      let camError = '';
      let clientRms = 0;
      let localFlashUntil = 0;
      let localFlashColor = '#58e880';
      let localBanner = null;
      let installHelp = '';

      const pcmQueue = [];
      let pcmLen = 0;

      function updateSoundVoiceBtns() {
        const sOn = Sfx.isOn();
        soundBtn.textContent = `[S] SOUND ${sOn ? 'ON' : 'OFF'}`;
        soundBtn.classList.toggle('off', !sOn);
        voiceBtn.textContent = `[V] VOICE ${voiceOn ? 'ON' : 'OFF'}`;
        voiceBtn.classList.toggle('off', !voiceOn);
      }

      function downsampleToInt16(floatArr, inSr, outSr = 16000) {
        if (!floatArr || !floatArr.length) return new Int16Array(0);
        if (inSr === outSr) {
          const out = new Int16Array(floatArr.length);
          for (let i = 0; i < floatArr.length; i++) {
            const s = Math.max(-1, Math.min(1, floatArr[i]));
            out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
          }
          return out;
        }
        const ratio = inSr / outSr;
        const outLen = Math.max(1, Math.floor(floatArr.length / ratio));
        const out = new Int16Array(outLen);
        let offBuf = 0;
        for (let i = 0; i < outLen; i++) {
          const nextOff = Math.min(floatArr.length, Math.round((i + 1) * ratio));
          let sum = 0;
          let count = 0;
          for (let j = offBuf; j < nextOff; j++) {
            sum += floatArr[j];
            count++;
          }
          offBuf = nextOff;
          const v = Math.max(-1, Math.min(1, count ? sum / count : 0));
          out[i] = v < 0 ? v * 0x8000 : v * 0x7fff;
        }
        return out;
      }

      function int16ToBase64(chunks, totalSamples) {
        const bytes = new Uint8Array(totalSamples * 2);
        let byteOffset = 0;
        for (const chunk of chunks) {
          bytes.set(new Uint8Array(chunk.buffer, chunk.byteOffset, chunk.byteLength), byteOffset);
          byteOffset += chunk.byteLength;
        }
        let bin = '';
        for (let i = 0; i < bytes.length; i += 0x4000) {
          bin += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x4000));
        }
        return btoa(bin);
      }

      function speakTip(text) {
        if (!voiceOn || !text || typeof window === 'undefined' || !window.speechSynthesis) return;
        try {
          window.speechSynthesis.cancel();
          const u = new SpeechSynthesisUtterance(text);
          u.lang = isFr ? 'fr-FR' : 'en-US';
          u.rate = 1.05;
          const estSec = Math.max(2.0, Math.min(8.0, text.split(/\s+/).length * 0.45 + 0.8));
          AITutor.oralCoachMute(estSec);
          window.speechSynthesis.speak(u);
        } catch (e) { /* ignore */ }
      }

      function handleEvents(state) {
        const events = Array.isArray(state.events) ? state.events : [];
        for (const ev of events) {
          if (ev.seq && ev.seq <= lastSeq) continue;
          if (ev.seq) lastSeq = ev.seq;
          if (ev.type === 'tip') {
            if (ev.urgent) Sfx.statDown();
            else Sfx.select();
            if (voiceOn) speakTip(ev.say || ev.text);
          } else if (ev.type === 'tip_result') {
            if (ev.worked) {
              Sfx.heal();
              localFlashColor = '#68f888';
              localFlashUntil = performance.now() + 400;
              localBanner = { text: ev.message || 'IT WORKED!', good: true, until: performance.now() + 3000 };
            } else {
              Sfx.statDown();
              localBanner = { text: ev.message || 'TRY NEXT STEP', good: false, until: performance.now() + 2600 };
            }
          } else if (ev.type === 'praise') {
            Sfx.statUp();
            localFlashColor = '#ffd858';
            localFlashUntil = performance.now() + 400;
          }
        }
        const snap = state.snap;
        if (snap && snap.calibrated && !wasCalibrated) {
          wasCalibrated = true;
          Sfx.heal();
          localBanner = { text: 'CALIBRATED!', good: true, until: performance.now() + 2400 };
        }
        const feel = state.feel;
        if (feel && feel.level > lastLevel) {
          lastLevel = feel.level;
          Sfx.levelUp();
          localFlashColor = '#ffffff';
          localFlashUntil = performance.now() + 450;
          localBanner = { text: `COACH LEVEL ${feel.level}!`, good: true, until: performance.now() + 2800 };
        }
      }

      function updateHud(state) {
        if (!state) return;
        latestState = state;
        netDot.classList.toggle('offline', !!state.offline);
        const feel = state.feel || {};
        lvBadge.textContent = `LV ${feel.level || 1}`;
        xpFill.style.width = `${Math.round((feel.xp_frac || 0) * 100)}%`;
        xpTxt.textContent = `${feel.total_xp_earned || 0} XP`;

        const secs = Math.max(0, Math.floor(state.elapsed_s || 0));
        timerEl.textContent = `${String(Math.floor(secs / 60)).padStart(2, '0')}:${String(secs % 60).padStart(2, '0')}`;

        const snap = state.snap || null;
        const calPct = snap ? (snap.calibrated ? 100 : Math.round((snap.calibration_progress || 0) * 100)) : 0;
        calibEl.textContent = snap && snap.calibrated ? 'CALIBRATED' : `CAL ${calPct}%`;
        calibEl.style.color = snap && snap.calibrated ? '#78f088' : '#f8d048';

        const ch = (snap && snap.channels) || {};
        const redSet = new Set((feel && feel.red_rows) || []);
        for (const spec of BAR_SPEC) {
          const row = card.querySelector(`#oc-row-${spec.key}`);
          const fill = card.querySelector(`#oc-fill-${spec.key}`);
          const valEl = card.querySelector(`#oc-val-${spec.key}`);
          const rawV = ch[spec.key];
          row.classList.toggle('red-blink', redSet.has(spec.key));
          if (rawV === null || rawV === undefined) {
            fill.style.width = '0%';
            fill.className = 'oral-bar-fill good';
            valEl.textContent = '--';
          } else {
            const pct = Math.max(0, Math.min(100, Math.round(rawV * 100)));
            fill.style.width = `${pct}%`;
            fill.className = `oral-bar-fill ${zoneFor(rawV, spec.highBad)}`;
            if (spec.key === 'pace' && ch.pace_wpm != null) {
              valEl.textContent = `${Math.round(ch.pace_wpm)}wpm`;
            } else if (spec.pct) {
              valEl.textContent = `${pct}%`;
            } else {
              valEl.textContent = Number(rawV).toFixed(2);
            }
          }
        }

        fillersEl.textContent = ch.fillers_per_min != null
          ? `FILLERS: ${Number(ch.fillers_per_min).toFixed(1)}/m`
          : 'FILLERS: --';
        const emo = snap && snap.face_top_emotion;
        feelingEl.textContent = emo
          ? `FEELING: ${String(emo[0]).toUpperCase()} ${Math.round(emo[1] * 100)}%`
          : 'FEELING: --';

        const pops = Array.isArray(feel.popups) ? feel.popups : [];
        popupsEl.textContent = pops.length ? pops[pops.length - 1].text : '';

        if (snap && snap.transcript) {
          subEl.textContent = `"${snap.transcript}"`;
          if (snap.transcript !== lastLiveSnapTranscript) {
            lastLiveSnapTranscript = snap.transcript;
            liveTranscriptParts.push(snap.transcript);
          }
        } else if (pendingTranscript) {
          subEl.textContent = `"${pendingTranscript}"`;
        }

        const cv = state.coach || {};
        if (cv.backend) backendTxt.textContent = cv.backend;
        if (cv.tip) {
          const t = cv.tip;
          const lvlNames = { 1: 'LEVEL 1 TIP', 2: 'LEVEL 2 TRY THIS NOW', 3: 'LEVEL 3 PAUSE' };
          const tag = t.urgent ? 'URGENT FREEZE' : (lvlNames[t.level] || 'COACH TIP');
          tipBox.className = `oral-tip-box ${t.urgent ? 'freeze' : (t.level === 2 ? 'lv2' : (t.level >= 3 ? 'lv3' : ''))}`;
          tipLvl.textContent = tag;
          tipStrat.textContent = t.strategy ? String(t.strategy).replace(/_/g, ' ').toUpperCase() : '';
          tipWhy.textContent = t.why || '';
          tipCite.textContent = t.source ? `Source: ${t.source}` : '';
          if (t.id !== lastTipId) {
            lastTipId = t.id;
            tipFullText = t.text || '';
            tipStartT = performance.now();
            tipBlipped = 0;
          }
        } else if (cv.toast && cv.toast.text) {
          tipBox.className = 'oral-tip-box';
          tipLvl.textContent = 'COACH PRAISE';
          tipStrat.textContent = 'STEADY';
          tipFullText = '';
          tipText.textContent = cv.toast.text;
          tipWhy.textContent = 'Keep holding this calm pace and eye contact.';
          tipCite.textContent = '';
        }

        const warnList = [];
        if (camError) warnList.push(camError);
        if (state.offline) warnList.push('Server offline: start python server.py for full ML scoring.');
        if (Array.isArray(state.warnings)) {
          for (const w of state.warnings) if (!warnList.includes(w)) warnList.push(w);
        }
        if (warnList.length || installHelp) {
          warnBox.style.display = 'block';
          warnBox.innerHTML = warnList.map(w => `<div>&bull; ${escHtml(w)}</div>`).join('')
            + (installHelp ? `<div style="margin-top:3px;color:#ffd890">Setup: <code>${escHtml(installHelp)}</code></div>` : '');
        } else {
          warnBox.style.display = 'none';
        }
      }

      function renderLoop() {
        if (closed) return;
        const W = camCanvas.width, H = camCanvas.height;
        camCtx.fillStyle = '#0c121c';
        camCtx.fillRect(0, 0, W, H);

        if (stream && video.readyState >= 2) {
          camCtx.save();
          camCtx.translate(W, 0);
          camCtx.scale(-1, 1);
          camCtx.drawImage(video, 0, 0, W, H);
          camCtx.restore();

          const face = latestState && latestState.face;
          if (face && Array.isArray(face.bbox)) {
            const [bx0, by0, bx1, by1] = face.bbox;
            const x0 = Math.round((1 - bx1) * W);
            const x1 = Math.round((1 - bx0) * W);
            const y0 = Math.round(by0 * H);
            const y1 = Math.round(by1 * H);
            const col = face.looking ? '#58e878' : '#f8c838';
            const c = 12;
            camCtx.strokeStyle = col;
            camCtx.lineWidth = 3;
            camCtx.beginPath();
            camCtx.moveTo(x0, y0 + c); camCtx.lineTo(x0, y0); camCtx.lineTo(x0 + c, y0);
            camCtx.moveTo(x1 - c, y0); camCtx.lineTo(x1, y0); camCtx.lineTo(x1, y0 + c);
            camCtx.moveTo(x0, y1 - c); camCtx.lineTo(x0, y1); camCtx.lineTo(x0 + c, y1);
            camCtx.moveTo(x1 - c, y1); camCtx.lineTo(x1, y1); camCtx.lineTo(x1, y1 - c);
            camCtx.stroke();

            camCtx.fillStyle = 'rgba(12,18,28,0.82)';
            camCtx.fillRect(x0, Math.max(4, y0 - 16), 92, 13);
            camCtx.fillStyle = col;
            camCtx.font = '8px "Press Start 2P", monospace';
            camCtx.fillText(face.looking ? 'EYES ON CAM' : 'LOOK BACK', x0 + 4, Math.max(13, y0 - 7));
          } else {
            camCtx.fillStyle = 'rgba(18, 22, 40, 0.84)';
            camCtx.fillRect(8, 8, 128, 20);
            camCtx.strokeStyle = '#f8c838';
            camCtx.lineWidth = 2;
            camCtx.strokeRect(8, 8, 128, 20);
            camCtx.fillStyle = '#f8c838';
            camCtx.font = '8px "Press Start 2P", monospace';
            camCtx.fillText(latestState && latestState.snap ? 'LOOK AT CAMERA' : 'WEBCAM ACTIVE', 14, 21);
          }
        } else {
          camCtx.fillStyle = '#8aa4c4';
          camCtx.font = '9px "Press Start 2P", monospace';
          camCtx.textAlign = 'center';
          camCtx.fillText(camError ? 'CAMERA UNAVAILABLE' : 'STARTING CAMERA...', W / 2, H / 2 - 4);
          camCtx.textAlign = 'left';
        }

        const now = performance.now();
        if (now < localFlashUntil) {
          camCtx.fillStyle = localFlashColor;
          camCtx.globalAlpha = 0.25 * ((localFlashUntil - now) / 450);
          camCtx.fillRect(0, 0, W, H);
          camCtx.globalAlpha = 1;
        }
        if (localBanner && now < localBanner.until) {
          camCtx.fillStyle = localBanner.good ? 'rgba(20, 72, 38, 0.92)' : 'rgba(92, 30, 30, 0.92)';
          camCtx.fillRect(W / 2 - 90, 10, 180, 22);
          camCtx.strokeStyle = localBanner.good ? '#78f088' : '#ff7878';
          camCtx.lineWidth = 2;
          camCtx.strokeRect(W / 2 - 90, 10, 180, 22);
          camCtx.fillStyle = '#fff';
          camCtx.font = '8px "Press Start 2P", monospace';
          camCtx.textAlign = 'center';
          camCtx.fillText(localBanner.text.slice(0, 22), W / 2, 24);
          camCtx.textAlign = 'left';
        }

        // Update live RPG typewriter reveal inside tip box
        if (tipFullText) {
          const chars = Math.min(tipFullText.length, Math.floor(((now - tipStartT) / 1000) * 42) + 1);
          if (chars > tipBlipped) {
            if (chars >= tipBlipped + 2 || chars === tipFullText.length) {
              if (tipFullText[chars - 1] !== ' ') Sfx.blip();
              tipBlipped = chars;
            }
          }
          tipText.textContent = tipFullText.slice(0, chars);
        }

        // Live client mic meter indicator
        const bars = Math.min(5, Math.round(clientRms * 22));
        micEl.textContent = stream ? ('█'.repeat(bars) + '░'.repeat(5 - bars)) : 'OFF';
        micEl.style.color = bars >= 1 ? '#78f088' : '#8aa2bc';
        if (takeDurEl) {
          const ts = Math.floor(liveRecLen / 16000);
          takeDurEl.textContent = `TAKE ${String(Math.floor(ts / 60)).padStart(2, '0')}:${String(ts % 60).padStart(2, '0')}`;
        }

        rafId = requestAnimationFrame(renderLoop);
      }

      async function pumpIngest() {
        if (closed || ingestInFlight) return;
        ingestInFlight = true;
        try {
          let frameB64 = null;
          if (stream && video.readyState >= 2) {
            capCtx.drawImage(video, 0, 0, capCanvas.width, capCanvas.height);
            frameB64 = capCanvas.toDataURL('image/jpeg', 0.65);
          }
          let pcmB64 = null;
          if (pcmLen > 0) {
            const chunks = pcmQueue.splice(0, pcmQueue.length);
            const n = pcmLen;
            pcmLen = 0;
            pcmB64 = int16ToBase64(chunks, n);
          }
          const tx = pendingTranscript;
          pendingTranscript = '';
          const res = await AITutor.oralCoachIngest({
            frame_b64: frameB64,
            pcm16_b64: pcmB64,
            sample_rate: 16000,
            transcript: tx || null,
            since_seq: lastSeq,
          });
          if (!closed && res && !res.offline) {
            handleEvents(res);
            updateHud(res);
          }
        } finally {
          ingestInFlight = false;
        }
      }

      async function initCameraAndMic() {
        camError = '';
        if (stream) {
          stream.getTracks().forEach(t => t.stop());
          stream = null;
        }
        if (audioCtx) {
          try { await audioCtx.close(); } catch (e) { /* ignore */ }
          audioCtx = null;
        }
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          camError = 'Browser camera/mic API requires localhost or HTTPS.';
          return;
        }
        try {
          stream = await navigator.mediaDevices.getUserMedia({
            video: { width: { ideal: 320 }, height: { ideal: 240 }, facingMode: 'user' },
            audio: { echoCancellation: true, noiseSuppression: true },
          });
          video.srcObject = stream;
          await video.play().catch(() => {});

          const AC = window.AudioContext || window.webkitAudioContext;
          if (AC) {
            audioCtx = new AC();
            const srcNode = audioCtx.createMediaStreamSource(stream);
            scriptNode = audioCtx.createScriptProcessor(4096, 1, 1);
            muteGain = audioCtx.createGain();
            muteGain.gain.value = 0;
            scriptNode.onaudioprocess = (ev) => {
              if (closed) return;
              const inp = ev.inputBuffer.getChannelData(0);
              let sq = 0;
              for (let i = 0; i < inp.length; i++) sq += inp[i] * inp[i];
              clientRms = Math.sqrt(sq / inp.length);
              const pcm16 = downsampleToInt16(inp, audioCtx.sampleRate, 16000);
              if (pcmLen < 32000) {
                pcmQueue.push(pcm16);
                pcmLen += pcm16.length;
              }
              if (liveRecLen < 16000 * 600) {
                liveRecChunks.push(pcm16);
                liveRecLen += pcm16.length;
                liveTakeDirty = true;
              }
            };
            srcNode.connect(scriptNode);
            scriptNode.connect(muteGain);
            muteGain.connect(audioCtx.destination);
          }
        } catch (err) {
          camError = `Camera/mic denied or unavailable (${err && err.name ? err.name : 'error'}).`;
        }
      }

      function startBrowserSpeechFallback() {
        const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
        if (!SR || speechRec) return;
        try {
          speechRec = new SR();
          speechRec.continuous = true;
          speechRec.interimResults = true;
          speechRec.lang = isFr ? 'fr-FR' : 'en-US';
          speechRec.onresult = (ev) => {
            if (closed) return;
            for (let i = ev.resultIndex; i < ev.results.length; i++) {
              const txt = String(ev.results[i][0].transcript || '').trim();
              if (txt) {
                subEl.textContent = `"${txt}"`;
                if (ev.results[i].isFinal) {
                  pendingTranscript = txt;
                  if (txt !== lastLiveSnapTranscript) {
                    lastLiveSnapTranscript = txt;
                    liveTranscriptParts.push(txt);
                  }
                }
              }
            }
          };
          speechRec.onerror = () => {};
          speechRec.onend = () => {
            if (!closed && speechRec) {
              try { speechRec.start(); } catch (e) { /* ignore */ }
            }
          };
          speechRec.start();
        } catch (e) {
          speechRec = null;
        }
      }

      function readFileAsDataUrl(file) {
        return new Promise((res) => {
          const r = new FileReader();
          r.onload = () => res(r.result);
          r.onerror = () => res(null);
          r.readAsDataURL(file);
        });
      }

      function encodeWavBlob(chunks, totalSamples, sampleRate = 16000) {
        const buffer = new ArrayBuffer(44 + totalSamples * 2);
        const view = new DataView(buffer);
        const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
        writeStr(0, 'RIFF');
        view.setUint32(4, 36 + totalSamples * 2, true);
        writeStr(8, 'WAVE');
        writeStr(12, 'fmt ');
        view.setUint32(16, 16, true);
        view.setUint16(20, 1, true);
        view.setUint16(22, 1, true);
        view.setUint32(24, sampleRate, true);
        view.setUint32(28, sampleRate * 2, true);
        view.setUint16(32, 2, true);
        view.setUint16(34, 16, true);
        writeStr(36, 'data');
        view.setUint32(40, totalSamples * 2, true);
        const out = new Int16Array(buffer, 44, totalSamples);
        let offset = 0;
        for (const ch of chunks) {
          out.set(ch, offset);
          offset += ch.length;
        }
        return new Blob([buffer], { type: 'audio/wav' });
      }

      async function stopVerifyRecording(cancelOnly = false) {
        if (!ovRecActive && !ovRecStream) return;
        ovRecActive = false;
        ovRecBtn.classList.remove('recording');
        ovRecBtn.textContent = 'RECORD EXPLANATION';
        if (ovRecTimer) { clearInterval(ovRecTimer); ovRecTimer = null; }
        if (ovRecNode) { try { ovRecNode.disconnect(); } catch (e) { /* ignore */ } ovRecNode = null; }
        if (ovRecGain) { try { ovRecGain.disconnect(); } catch (e) { /* ignore */ } ovRecGain = null; }
        if (ovRecCtx) { try { await ovRecCtx.close(); } catch (e) { /* ignore */ } ovRecCtx = null; }
        if (ovRecStream) {
          ovRecStream.getTracks().forEach(t => t.stop());
          ovRecStream = null;
        }
        if (!cancelOnly && ovRecLen > 0) {
          const wavBlob = encodeWavBlob(ovRecChunks, ovRecLen, 16000);
          ovAudioName = 'mic_explanation.wav';
          if (ovAudioObjUrl) { try { URL.revokeObjectURL(ovAudioObjUrl); } catch (e) { /* ignore */ } }
          ovAudioObjUrl = URL.createObjectURL(wavBlob);
          ovAudioPreview.src = ovAudioObjUrl;
          ovAudioPreview.style.display = 'block';
          ovAudioB64 = await readFileAsDataUrl(wavBlob);
          const sec = (ovRecLen / 16000).toFixed(1);
          ovAudioStatus.textContent = (ovRecPeak < 0.008)
            ? `Recorded ${sec}s WAV — VERY QUIET / NO MIC SIGNAL (click \u25b6 to check!)`
            : `Recorded ${sec}s WAV (ready to verify)`;
          ovRunBtn.disabled = false;
        }
        ovRecChunks = [];
        ovRecLen = 0;
        ovRecRms = 0;
      }

      async function startVerifyRecording() {
        if (ovBusy) return;
        await stopCoachCapture();
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
          ovAudioStatus.textContent = 'Mic recording requires localhost or HTTPS.';
          return;
        }
        try {
          ovRecChunks = [];
          ovRecLen = 0;
          ovRecPeak = 0;
          ovRecRms = 0;
          ovTranscriptHint = '';
          ovRecStream = await navigator.mediaDevices.getUserMedia({
            audio: { channelCount: 1, echoCancellation: false, noiseSuppression: true, autoGainControl: true },
          });
          const AC = window.AudioContext || window.webkitAudioContext;
          ovRecCtx = new AC();
          if (ovRecCtx.state === 'suspended') {
            try { await ovRecCtx.resume(); } catch (e) { /* ignore */ }
          }
          const srcNode = ovRecCtx.createMediaStreamSource(ovRecStream);
          ovRecNode = ovRecCtx.createScriptProcessor(4096, 1, 1);
          ovRecGain = ovRecCtx.createGain();
          ovRecGain.gain.value = 0;
          ovRecNode.onaudioprocess = (ev) => {
            if (!ovRecActive || closed) return;
            const inp = ev.inputBuffer.getChannelData(0);
            let sq = 0;
            for (let i = 0; i < inp.length; i++) {
              const v = inp[i];
              const av = v < 0 ? -v : v;
              if (av > ovRecPeak) ovRecPeak = av;
              sq += v * v;
            }
            ovRecRms = Math.sqrt(sq / Math.max(1, inp.length));
            const pcm16 = downsampleToInt16(inp, ovRecCtx.sampleRate, 16000);
            if (ovRecLen < 16000 * 90) {
              ovRecChunks.push(pcm16);
              ovRecLen += pcm16.length;
            }
          };
          srcNode.connect(ovRecNode);
          ovRecNode.connect(ovRecGain);
          ovRecGain.connect(ovRecCtx.destination);
          ovRecActive = true;
          ovRecStartT = performance.now();
          ovRecBtn.classList.add('recording');
          ovRecBtn.textContent = 'STOP RECORDING';
          ovRecTimer = setInterval(() => {
            const s = Math.floor((performance.now() - ovRecStartT) / 1000);
            const bars = Math.min(5, Math.round(ovRecRms * 22));
            const meter = '\u2588'.repeat(bars) + '\u2591'.repeat(5 - bars);
            ovAudioStatus.textContent = `Recording ${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')} [${meter}]`;
          }, 250);
          Sfx.select();
        } catch (err) {
          ovAudioStatus.textContent = `Mic denied (${err && err.name ? err.name : 'error'}).`;
          await stopVerifyRecording(true);
        }
      }

      async function refreshVerifierStatus() {
        const vs = await AITutor.oralVerifierStatus();
        netDot.classList.toggle('offline', !!(vs && vs.offline));
        if (vs && vs.mode_label) backendTxt.textContent = vs.mode_label;
        if (vs && vs.remote_worker_url && document.activeElement !== ovWorkerInp) {
          ovWorkerInp.value = vs.remote_worker_url;
        }
        if (!ovPdfB64) {
          if (vs && vs.active_pdf_path) {
            const nm = vs.active_source_file || vs.active_pdf_path.split('/').pop();
            const pgTxt = vs.active_total_pages ? ` (${vs.active_total_pages} pages)` : '';
            ovPdfStatus.textContent = `Course PDF: ${nm}${pgTxt}`;
          } else {
            ovPdfStatus.textContent = 'No PDF attached — upload .pdf or use course notes';
          }
        }
      }

      function renderVerifierResult(res) {
        if (!res || res.error || res.offline) {
          ovResultsList.innerHTML = `<div class="ov-claim-card incorrect">
            <div class="ov-claim-head"><span>VERIFICATION ERROR</span><span class="ov-badge incorrect">ERROR</span></div>
            <div>${escHtml((res && res.error) || 'Could not reach Oral Verifier backend.')}</div>
          </div>`;
          Sfx.statDown();
          return;
        }
        const cnt = res.counts || { total: 0, correct: 0, incorrect: 0, unverifiable: 0 };
        const claims = Array.isArray(res.claims) ? res.claims : [];
        const alerts = Array.isArray(res.alerts) ? res.alerts : [];
        const earned = Math.max(5, Number(cnt.correct || 0) * 35 + Number(cnt.total || 0) * 10);
        verifyStats.runs += 1;
        verifyStats.claims += Number(cnt.total || 0);
        verifyStats.correct += Number(cnt.correct || 0);
        verifyStats.incorrect += Number(cnt.incorrect || 0);
        verifyStats.xp += earned;

        if (cnt.incorrect === 0 && cnt.total > 0) Sfx.heal();
        else if (cnt.incorrect > 0) Sfx.statDown();
        else Sfx.select();

        let html = `<div class="ov-summary-strip">
          <span>CLAIMS: <b>${cnt.total}</b> &bull; CORRECT: <b style="color:#78f098">${cnt.correct}</b> &bull; ERRORS: <b style="color:#ff8890">${cnt.incorrect}</b></span>
          <span>${escHtml(res.model_id || '')} (${escHtml(res.precision || '')}) &bull; ${Number(res.latency_s || 0).toFixed(1)}s &bull; +${earned} XP</span>
        </div>`;

        if (res.heard_transcript) {
          const pgInfo = (Array.isArray(res.pages_analyzed) && res.pages_analyzed.length)
            ? `Checked page(s) ${res.pages_analyzed.join(', ')}${res.total_pages ? ' of ' + res.total_pages : ''}`
            : '';
          html += `<div style="background:rgba(16,32,52,0.78);border:1px solid #355880;border-radius:4px;padding:6px 8px;margin-bottom:6px;font-family:var(--dialog-font);font-size:13.5px;color:#dcecff">
            <div style="display:flex;justify-content:space-between;gap:8px;color:#8ad0ff;font-size:12px;margin-bottom:2px">
              <span><b>HEARD (GEMMA 4 AUDIO):</b></span>
              <span>${escHtml(pgInfo)}</span>
            </div>
            <div>&ldquo;${escHtml(res.heard_transcript)}&rdquo;</div>
          </div>`;
        }

        for (const al of alerts) {
          html += `<div style="font-family:var(--dialog-font);font-size:13.5px;color:#ffd080;padding:2px 4px">&bull; ${escHtml(al)}</div>`;
        }
        for (const c of claims) {
          const v = String(c.verdict || '').toUpperCase();
          const cls = v === 'CORRECT' ? 'correct' : (v === 'INCORRECT' ? 'incorrect' : 'warn');
          html += `<div class="ov-claim-card ${cls}">
            <div class="ov-claim-head">
              <span>${escHtml(c.id || 'A?')} ${c.page ? '&mdash; Page ' + escHtml(c.page) : ''}</span>
              <span class="ov-badge ${cls}">${escHtml(v || 'UNKNOWN')}</span>
            </div>
            <div><b>Said:</b> &ldquo;${escHtml(c.affirmation || '?')}&rdquo;</div>
            ${c.pourquoi ? `<div><b>Why:</b> ${escHtml(c.pourquoi)}</div>` : ''}
            ${c.correction ? `<div style="color:#a8ffc0"><b>Correction:</b> ${escHtml(c.correction)}</div>` : ''}
            ${c.cours ? `<div style="color:#a6c2e2;font-size:13px"><b>Course:</b> &ldquo;${escHtml(c.cours)}&rdquo;</div>` : ''}
          </div>`;
        }
        if (claims.length === 0 && res.raw_response) {
          html += `<div class="ov-claim-card warn">
            <div class="ov-claim-head"><span>RAW MODEL OUTPUT (UNPARSED)</span><span class="ov-badge warn">RAW</span></div>
            <div style="white-space:pre-wrap;font-size:13px;color:#d6e4f2">${escHtml(String(res.raw_response).slice(0, 1200))}</div>
          </div>`;
        }
        ovResultsList.innerHTML = html;
      }

      async function stopCoachCapture() {
        if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
        if (ingestTimer) { clearInterval(ingestTimer); ingestTimer = null; }
        if (speechRec) {
          const sr = speechRec;
          speechRec = null;
          try { sr.stop(); } catch (e) { /* ignore */ }
        }
        if (scriptNode) { try { scriptNode.disconnect(); } catch (e) { /* ignore */ } scriptNode = null; }
        if (muteGain) { try { muteGain.disconnect(); } catch (e) { /* ignore */ } muteGain = null; }
        if (audioCtx) { try { await audioCtx.close(); } catch (e) { /* ignore */ } audioCtx = null; }
        if (stream) {
          stream.getTracks().forEach(t => t.stop());
          stream = null;
        }
        if (coachActive) {
          coachActive = false;
          const stopRes = await AITutor.oralCoachStop();
          if (stopRes && stopRes.summary) lastCoachSummary = stopRes.summary;
        }
      }

      async function startCoachMode() {
        if (coachActive || closed) return;
        coachActive = true;
        updateSoundVoiceBtns();
        const capState = await AITutor.oralCoachStatus(0);
        const caps = (capState && capState.capabilities) || {};
        if (caps.desktop_supported && caps.is_local_client) {
          desktopBtn.style.display = 'inline-block';
        }
        if (Array.isArray(caps.missing_packages) && caps.missing_packages.length) {
          installHelp = (!caps.is_local_client && caps.kaggle_install_cmd)
            ? caps.kaggle_install_cmd
            : (caps.install_cmd || 'pip install -r Models/OralCoach/requirements.txt && python Models/OralCoach/setup_models.py');
        }
        await initCameraAndMic();
        if (activeMode !== 'coach' || closed) return;
        const started = await AITutor.oralCoachStart({
          language: isFr ? 'fr' : 'en',
          course_title: `${courseTitle}: ${practiceTopic}`,
        });
        if (!closed && activeMode === 'coach' && started && !started.offline) {
          updateHud(started);
          const sc = started.capabilities || caps;
          if (!sc.available_modules || !sc.available_modules.faster_whisper) {
            startBrowserSpeechFallback();
          }
        } else if (!closed && activeMode === 'coach') {
          startBrowserSpeechFallback();
          updateHud({ offline: true, warnings: ['Server offline — previewing camera/mic locally.'] });
        }
        if (!closed && activeMode === 'coach') {
          ingestTimer = setInterval(pumpIngest, 260);
          rafId = requestAnimationFrame(renderLoop);
        }
      }

      function captureLiveMetrics() {
        const snap = (latestState && latestState.snap) || {};
        const ch = snap.channels || {};
        const feel = (latestState && latestState.feel) || {};
        return {
          duration_s: Number((liveRecLen / 16000).toFixed(1)),
          eye_contact_pct: ch.eye_contact != null ? Math.round(ch.eye_contact * 100) : null,
          pace_wpm: ch.pace_wpm != null ? Math.round(ch.pace_wpm) : null,
          fillers_per_min: ch.fillers_per_min != null ? Number(ch.fillers_per_min) : null,
          level: feel.level || 1,
          xp_earned: feel.total_xp_earned || 0,
        };
      }

      if (typeof PresentationCoachPanel !== 'undefined' && psaSubPane) {
        psaPanel = PresentationCoachPanel.mount(psaSubPane, {
          courseTitle,
          concepts,
          practiceTopic,
          isFr,
          readFileAsDataUrl,
          encodeWavBlob,
          downsampleToInt16,
          onRequireMicPause: async () => { await stopCoachCapture(); },
          onStatusLabel: (txt) => {
            if (activeSubMode === 'report' && txt) backendTxt.textContent = txt;
          },
          onResultStats: () => {
            if (subReportBtn) subReportBtn.textContent = '[B] SCRIPT & SPEECH REPORT \u2713';
          },
        });
      }

      async function switchSubMode(newSub, options = {}) {
        if (closed) return;
        if (newSub === activeSubMode && !options.attachTake) return;
        Sfx.cursor();
        activeSubMode = newSub;
        if (subLiveBtn) subLiveBtn.classList.toggle('active', newSub === 'live');
        if (subReportBtn) subReportBtn.classList.toggle('active', newSub === 'report');
        if (liveSubPane) liveSubPane.style.display = newSub === 'live' ? '' : 'none';
        if (psaSubPane) psaSubPane.style.display = newSub === 'report' ? 'flex' : 'none';

        if (newSub === 'report') {
          let takeWav = null;
          let metrics = null;
          let hintTxt = '';
          if (liveRecLen >= 4000) {
            takeWav = encodeWavBlob(liveRecChunks, liveRecLen, 16000);
            metrics = captureLiveMetrics();
            hintTxt = liveTranscriptParts.join(' ');
          }
          await stopCoachCapture();
          if (psaPanel && takeWav && (options.attachTake || (liveTakeDirty && liveRecLen >= 32000))) {
            liveTakeDirty = false;
            await psaPanel.attachLiveTake(takeWav, metrics.duration_s, metrics, hintTxt, !!options.autoRun);
          }
        } else {
          if (psaPanel) await psaPanel.stopLocalMedia();
          if (activeMode === 'coach') await startCoachMode();
        }
      }

      async function switchMode(newMode) {
        if (newMode === activeMode || closed) return;
        Sfx.cursor();
        if (ovRecActive) await stopVerifyRecording();
        activeMode = newMode;
        tabCoachBtn.classList.toggle('active', newMode === 'coach');
        tabVerifyBtn.classList.toggle('active', newMode === 'verify');
        coachPane.style.display = newMode === 'coach' ? '' : 'none';
        verifyPane.style.display = newMode === 'verify' ? '' : 'none';
        if (newMode === 'verify') {
          await stopCoachCapture();
          if (psaPanel) await psaPanel.stopLocalMedia();
          await refreshVerifierStatus();
        } else {
          if (activeSubMode === 'live') await startCoachMode();
        }
      }

      async function bootSession() {
        updateSoundVoiceBtns();
        if (activeMode === 'verify') {
          await refreshVerifierStatus();
        } else if (activeSubMode === 'live') {
          await startCoachMode();
        }
      }

      let unsubTouch = null;

      async function closeModal() {
        if (closed) return;
        closed = true;
        if (unsubTouch) { unsubTouch(); unsubTouch = null; }
        window.removeEventListener('keydown', onKey, true);
        if (typeof window !== 'undefined' && window.speechSynthesis) {
          try { window.speechSynthesis.cancel(); } catch (e) { /* ignore */ }
        }
        await stopVerifyRecording(true);
        if (ovAudioObjUrl) { try { URL.revokeObjectURL(ovAudioObjUrl); } catch (e) { /* ignore */ } ovAudioObjUrl = null; }
        if (psaPanel) await psaPanel.destroy();
        await stopCoachCapture();
        backdrop.remove();
        Input.clearPressed();
        const baseSum = lastCoachSummary || {};
        const pStats = psaPanel ? psaPanel.getStats() : { runs: 0, xp: 0 };
        resolve({
          ...baseSum,
          mode: activeMode,
          verified_claims: verifyStats.claims,
          correct_claims: verifyStats.correct,
          incorrect_claims: verifyStats.incorrect,
          verify_runs: verifyStats.runs,
          verify_xp: verifyStats.xp,
          psa_runs: pStats.runs,
          psa_xp: pStats.xp,
        });
      }

      function onKey(e) {
        const tag = e.target && e.target.tagName;
        const inInput = (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT');
        if (e.key === 'Escape' || (!inInput && (e.key === 'q' || e.key === 'Q'))) {
          e.preventDefault();
          e.stopPropagation();
          Sfx.cancel();
          closeModal();
          return;
        }
        if (inInput) {
          e.stopPropagation();
          return;
        }
        if (e.key === 's' || e.key === 'S') {
          e.preventDefault();
          e.stopPropagation();
          Sfx.toggle();
          updateSoundVoiceBtns();
          return;
        }
        if (e.key === 'v' || e.key === 'V') {
          e.preventDefault();
          e.stopPropagation();
          voiceOn = !voiceOn;
          if (!voiceOn && window.speechSynthesis) {
            try { window.speechSynthesis.cancel(); } catch (err) { /* ignore */ }
          }
          Sfx.cursor();
          updateSoundVoiceBtns();
          return;
        }
        e.stopPropagation();
      }

      tabCoachBtn.onclick = () => switchMode('coach');
      tabVerifyBtn.onclick = () => switchMode('verify');
      if (subLiveBtn) subLiveBtn.onclick = () => switchSubMode('live');
      if (subReportBtn) subReportBtn.onclick = () => switchSubMode('report');
      if (takeArmBtn) {
        takeArmBtn.onclick = () => {
          if (psaPanel) psaPanel.loadCourseScriptIfEmpty();
          Sfx.select();
          takeArmBtn.textContent = 'SCRIPT ARMED';
          if (subHintEl) subHintEl.textContent = `Course script armed (${psaPanel ? psaPanel.getScriptPreview() : ''})`;
        };
      }
      if (takeResetBtn) {
        takeResetBtn.onclick = () => {
          liveRecChunks.length = 0;
          liveRecLen = 0;
          liveTakeDirty = false;
          liveTranscriptParts.length = 0;
          lastLiveSnapTranscript = '';
          if (takeDurEl) takeDurEl.textContent = 'TAKE 00:00';
          if (subHintEl) subHintEl.textContent = 'New take started — speak into mic cleanly!';
          Sfx.cursor();
        };
      }
      if (takeFinishBtn) {
        takeFinishBtn.onclick = () => {
          if (liveRecLen < 4000) {
            Sfx.cancel();
            if (subHintEl) subHintEl.textContent = 'Speak first to capture audio (or switch to [B] to record/upload).';
            return;
          }
          switchSubMode('report', { attachTake: true, autoRun: !!(psaPanel && psaPanel.hasScript()) });
        };
      }
      ovWorkerBtn.onclick = async () => {
        const urlVal = ovWorkerInp.value.trim();
        ovWorkerBtn.disabled = true;
        ovProgStep.textContent = urlVal ? 'Connecting to NB2 Gemma 4 E4B worker...' : 'Clearing NB2 worker URL...';
        const vs = await AITutor.oralVerifierSetWorker(urlVal);
        ovWorkerBtn.disabled = false;
        netDot.classList.toggle('offline', !!(vs && vs.offline));
        if (vs && vs.mode_label) backendTxt.textContent = vs.mode_label;
        if (vs && vs.remote_worker_url && vs.remote_online) {
          if (document.activeElement !== ovWorkerInp) ovWorkerInp.value = vs.remote_worker_url;
          ovProgStep.textContent = 'Connected to NB2 Gemma 4 E4B worker!';
          Sfx.select();
        } else if (!urlVal && vs && !vs.offline) {
          ovProgStep.textContent = 'Cleared NB2 worker URL — using local verifier.';
          Sfx.cursor();
        } else {
          ovProgStep.textContent = (vs && vs.remote_error)
            ? `NB2 worker unreachable — check URL/tunnel (${vs.remote_error})`
            : 'NB2 worker unreachable — check URL/tunnel';
          Sfx.statDown();
        }
      };
      ovWorkerInp.onkeydown = (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          ovWorkerBtn.click();
        }
      };
      ovPdfFile.onchange = async () => {
        const f = ovPdfFile.files && ovPdfFile.files[0];
        ovPdfFile.value = '';
        if (!f) return;
        ovPdfName = f.name;
        ovPdfB64 = await readFileAsDataUrl(f);
        ovPdfStatus.textContent = `Selected PDF: ${ovPdfName}`;
        Sfx.cursor();
      };
      ovAudioFile.onchange = async () => {
        const f = ovAudioFile.files && ovAudioFile.files[0];
        ovAudioFile.value = '';
        if (!f) return;
        if (ovRecActive) await stopVerifyRecording(true);
        ovAudioName = f.name;
        if (ovAudioObjUrl) { try { URL.revokeObjectURL(ovAudioObjUrl); } catch (e) { /* ignore */ } }
        ovAudioObjUrl = URL.createObjectURL(f);
        ovAudioPreview.src = ovAudioObjUrl;
        ovAudioPreview.style.display = 'block';
        ovAudioB64 = await readFileAsDataUrl(f);
        ovAudioStatus.textContent = `Loaded audio: ${ovAudioName}`;
        ovRunBtn.disabled = !ovAudioB64;
        Sfx.cursor();
      };
      ovRecBtn.onclick = async () => {
        if (ovRecActive) await stopVerifyRecording(false);
        else await startVerifyRecording();
      };
      ovRunBtn.onclick = async () => {
        if (ovBusy || !ovAudioB64) return;
        ovBusy = true;
        ovRunBtn.disabled = true;
        ovProgFill.style.width = '8%';
        ovProgStep.textContent = 'Sending audio to Gemma 4 E4B (full-course auto check)...';
        Sfx.select();
        const res = await AITutor.oralVerifierRun(
          {
            pdf_b64: ovPdfB64 || null,
            pdf_name: ovPdfName || 'course.pdf',
            page_selection: null,
            audio_b64: ovAudioB64,
            audio_filename: ovAudioName || 'recording.wav',
            transcript_hint: ovTranscriptHint,
            language: ovLangSel.value || (isFr ? 'fr' : 'en'),
          },
          (pct, stepMsg) => {
            ovProgFill.style.width = `${Math.max(8, Math.min(100, Number(pct) || 10))}%`;
            ovProgStep.textContent = stepMsg || 'Analyzing...';
          }
        );
        ovBusy = false;
        ovRunBtn.disabled = !ovAudioB64;
        ovProgFill.style.width = (res && !res.error && !res.offline) ? '100%' : '0%';
        if (res && !res.error && !res.offline) ovProgStep.textContent = 'Verification complete!';
        renderVerifierResult(res);
      };

      soundBtn.onclick = () => { Sfx.toggle(); updateSoundVoiceBtns(); };
      voiceBtn.onclick = () => {
        voiceOn = !voiceOn;
        if (!voiceOn && window.speechSynthesis) {
          try { window.speechSynthesis.cancel(); } catch (e) { /* ignore */ }
        }
        Sfx.cursor();
        updateSoundVoiceBtns();
      };
      toggleBtn.onclick = () => { Sfx.select(); initCameraAndMic(); };
      desktopBtn.onclick = async () => {
        Sfx.select();
        const r = await AITutor.oralCoachLaunchDesktop({ speak: voiceOn });
        if (r && r.launched) {
          localBanner = { text: 'DESKTOP WINDOW OPEN', good: true, until: performance.now() + 2600 };
        } else {
          camError = (r && r.error) || 'Could not open desktop Oral Coach window.';
          updateHud(latestState || { offline: !!(r && r.offline) });
        }
      };
      closeBtn.onclick = () => { Sfx.cancel(); closeModal(); };

      window.addEventListener('keydown', onKey, true);
      unsubTouch = Input.listen(['b', 'start'], () => { Sfx.cancel(); closeModal(); });
      bootSession();
    });
  }

  let locBannerTimer = null;
  function showLocationBanner(title) {
    const scr = $('screen');
    if (!scr || !title) return;
    if (locBannerTimer) { clearTimeout(locBannerTimer); locBannerTimer = null; }
    const old = scr.querySelector('.void-loc-banner');
    if (old) old.remove();
    const el = document.createElement('div');
    el.className = 'void-loc-banner';
    el.textContent = String(title).toUpperCase();
    scr.appendChild(el);
    locBannerTimer = setTimeout(() => { el.remove(); locBannerTimer = null; }, 2550);
  }

  let questBannerTimer = null;
  function showQuestBanner(title, subtitle = '', opts = {}) {
    const scr = $('screen');
    if (!scr || !title) return;
    if (questBannerTimer) { clearTimeout(questBannerTimer); questBannerTimer = null; }
    const old = scr.querySelector('.void-quest-banner');
    if (old) old.remove();
    if (opts.completed) Sfx.questComplete();
    else Sfx.questReceived();
    const el = document.createElement('div');
    el.className = 'void-quest-banner';
    const artUrl = opts.completed
      ? 'assets/ui/quest/main_quest_completed.png'
      : 'assets/ui/quest/main_quest_accepted.png';
    el.innerHTML = `
      <img class="void-quest-banner-art" src="${artUrl}" onerror="this.remove()" alt="" />
      <div class="void-quest-tag">&#9733; ${opts.completed ? 'QUEST COMPLETED' : 'QUEST ACCEPTED'}: ${escHtml(title)}</div>
      ${subtitle ? `<div class="void-quest-sub">${escHtml(subtitle)}</div>` : ''}
    `;
    scr.appendChild(el);
    questBannerTimer = setTimeout(() => { el.remove(); questBannerTimer = null; }, 3350);
  }

  async function incomingCallIntro(ctx = {}) {
    const scr = $('screen');
    if (!scr) return;
    const courseTitle = ctx.courseTitle || 'your active course';
    const concepts = Array.isArray(ctx.concepts) ? ctx.concepts : [];
    const topConcepts = concepts.slice(0, 3).map(c => c.title || c.id).filter(Boolean);
    const conceptNote = topConcepts.length
      ? `Right now our lab curriculum highlights ${topConcepts.join(', ')}.`
      : 'Our lab curriculum adapts smoothly to every lecture slide you explore.';

    Sfx.playBgm('intro', { loop: true, vol: 0.42 });

    const callEl = document.createElement('div');
    callEl.className = 'void-call-screen ringing';
    callEl.innerHTML = `
      <div class="void-call-header"><span class="void-call-dot"></span><span class="call-status">INCOMING CALL...</span></div>
      <div class="void-call-stage"></div>
      <button type="button" class="void-call-ring-btn">ANSWER CALL (Z / ENTER)</button>
    `;
    scr.appendChild(callEl);
    await fadeIn(220);

    const statusEl = callEl.querySelector('.call-status');
    const stageEl = callEl.querySelector('.void-call-stage');
    const ringBtn = callEl.querySelector('.void-call-ring-btn');
    let ringTimer = null;

    try {
      ringBtn.onclick = () => Input.press('a');
      ringTimer = setInterval(() => {
        if (callEl.classList.contains('ringing')) Sfx.blip();
      }, 950);
      Sfx.blip();
      await Input.waitButton('a', 'b', 'start');
      Sfx.select();
      if (ringTimer) { clearInterval(ringTimer); ringTimer = null; }
      ringBtn.remove();
      callEl.classList.remove('ringing');
      statusEl.textContent = 'CONNECTED · DRAPALLA COMMS';

      const profCard = document.createElement('div');
      profCard.className = 'void-call-card';
      profCard.innerHTML = `<img src="assets/portraits/prof.png" alt="Professor Hickory" /><div class="void-call-label">PROF. HICKORY</div>`;
      stageEl.appendChild(profCard);

      await say(`HICKORY: Hello there! Sorry for calling so early in the morning — this is Professor HICKORY from the Solar Lab!`);
      await say(`HICKORY: Welcome to Drapalla's adaptive study expedition centered on "${courseTitle}"!`);

      const profImg = profCard.querySelector('img');
      if (profImg) profImg.src = 'assets/portraits/prof_smile.png';

      const tamCard = document.createElement('div');
      tamCard.className = 'void-call-card companion';
      tamCard.appendChild(creatureThumb('bulbasaur', 84, false));
      const tamLbl = document.createElement('div');
      tamLbl.className = 'void-call-label';
      tamLbl.textContent = 'TAMATOO';
      tamCard.appendChild(tamLbl);
      stageEl.appendChild(tamCard);
      Sfx.statUp();

      await say(`HICKORY: My partner TAMATOO and I just finished preparing three starter partners and calibrating your AI study gear. ${conceptNote}`);
      await say(`HICKORY: Before you head down, let's verify your Trainer profile on our comm link — remind me who I'm speaking with!`);

      await customizeModal();
      if (typeof Game !== 'undefined' && Game.player && typeof PlayerAvatar !== 'undefined') {
        Game.player.avatar = PlayerAvatar.get();
      }
      const chosenName = (typeof Game !== 'undefined' && Game.player && Game.player.avatar && Game.player.avatar.name)
        ? Game.player.avatar.name
        : 'TRAINER';

      await say(`HICKORY: Of course — good morning, ${chosenName}! Come by my Solar Lab south of Saudade Town whenever you're ready.`);

      const pecanCard = document.createElement('div');
      pecanCard.className = 'void-call-card companion';
      pecanCard.innerHTML = `<img src="assets/portraits/pecan.png" alt="Assistant Pecan" /><div class="void-call-label">PECAN</div>`;
      stageEl.appendChild(pecanCard);

      await say(`PECAN: Rise and shine, ${chosenName}! Ronan, Nya, Seren and I are waiting outside your front door — hurry downstairs!`);

      statusEl.textContent = 'CALL ENDED';
      callEl.classList.add('ended');
      Sfx.cancel();
      await wait(380);
      await fadeOut(220);
    } finally {
      if (ringTimer) clearInterval(ringTimer);
      callEl.remove();
      hideDialog();
    }
  }

  return {
    init, say, sayLines, setPrompt, hideDialog, choose, yesNo, toast,
    showLocationBanner, showQuestBanner, incomingCallIntro,
    fadeOut, fadeIn, flashScreen,
    setBox, setStatusChip, setEnemyBalls, hideBoxes, setBattleAiPill, animateHp, animateExp,
    battleActionMenu, moveMenu, partyScreen, bagScreen, shopScreen, starterChoice,
    saveModal, importModal, customizeModal, regionMapScreen, trainerCardScreen, askEncounterModal, npcChatModal, oralCoachScreen, questScreen, dinoDiagramScreen, titleCourseMenu,
  };
})();
