// ===== WILDVALE — game state, title screen, main loop =====
const Game = {
  mode: 'boot',   // 'title' | 'overworld' | 'battle'
  busy: false,
  player: null,
  viewW: 240,     // logical viewport width; widens to match the screen aspect
};

function newPlayer() {
  return {
    map: 'bedroom', x: 8, y: 5, facing: 'right',
    avatar: (typeof PlayerAvatar !== 'undefined' ? PlayerAvatar.get() : { body: 'nya', skin: 1, hair: 1, name: 'TRAINER' }),
    party: [],
    vault: [],
    bag: {},
    money: 3000,
    badges: [],
    flags: {},
    respawn: { map: 'house', x: 7, y: 9 },
  };
}

let _ctx = null;
let _last = 0;

function mainLoop(ts) {
  requestAnimationFrame(mainLoop);
  const dt = Math.min(0.05, (ts - _last) / 1000);
  _last = ts;
  // All scenes draw in 240x160 logical space; the canvas is 480x320 so
  // 32px source art lands at native 1:1 device pixels (crisp).
  _ctx.setTransform(2, 0, 0, 2, 0, 0);
  if (Game.mode === 'overworld') {
    Overworld.update(dt);
    Overworld.draw(_ctx);
  } else {
    if (typeof Overworld !== 'undefined' && Overworld.hideHud) Overworld.hideHud();
    if (Game.mode === 'battle' && Battle.active) {
      Battle.active.draw(_ctx);
    } else if (Game.mode === 'title') {
      drawTitle(_ctx, ts);
    }
  }
}

// ---------------- title screen (POKÉLEARN: midnight blue-flame sky + Mega Charizard X) ----------------
function drawTitle(ctx, ts) {
  const t = ts / 1000;
  const W = Game.viewW, CX = W / 2;
  const grad = ctx.createLinearGradient(0, 0, 0, 160);
  grad.addColorStop(0, '#060a16');
  grad.addColorStop(0.50, '#0d2044');
  grad.addColorStop(0.85, '#16528e');
  grad.addColorStop(1, '#247ac0');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, W, 160);

  // adaptive hero anchor: shifts gently into the showcase gap between the two cards
  const shift = Math.max(0, (W - 240) * 0.24);
  const hx = Math.round((CX - 54 - shift) * 2) / 2;
  const bob = Math.sin(t * 1.6) * 2.5;
  const hy = Math.round((40 + bob) * 2) / 2;

  // pulsing blue-flame aura behind Mega Charizard X
  const pulse = 0.34 + Math.sin(t * 2.4) * 0.06;
  const aura = ctx.createRadialGradient(hx + 52, hy + 52, 8, hx + 52, hy + 52, 76);
  aura.addColorStop(0, `rgba(0, 200, 255, ${pulse})`);
  aura.addColorStop(0.5, 'rgba(24, 108, 220, 0.16)');
  aura.addColorStop(1, 'rgba(6, 14, 34, 0)');
  ctx.fillStyle = aura;
  ctx.fillRect(0, 0, W, 160);

  // background blue dragon-fire embers rising skyward
  const emberPalette = ['rgba(120,232,255,.85)', 'rgba(0,178,255,.85)', 'rgba(220,248,255,.85)'];
  for (let i = 0; i < 22; i++) {
    ctx.fillStyle = emberPalette[i % emberPalette.length];
    const ex = (i * 53 + Math.sin(t * 0.7 + i) * 18 + W) % W;
    const ey = 160 - ((t * (14 + i * 3) + i * 37) % 175);
    ctx.fillRect(Math.round(ex), Math.round(ey), i % 3 === 0 ? 2 : 1, i % 3 === 0 ? 2 : 1);
  }

  // two-layer midnight volcanic ridges
  ctx.fillStyle = '#0c1a36';
  ctx.beginPath();
  ctx.ellipse(CX - 90, 188, 130, 50, 0, Math.PI, 0);
  ctx.ellipse(CX + 95, 190, 135, 52, 0, Math.PI, 0);
  ctx.fill();

  ctx.fillStyle = '#060b16';
  ctx.beginPath();
  ctx.ellipse(CX - 70, 185, 120, 46, 0, Math.PI, 0);
  ctx.ellipse(CX + 80, 192, 130, 54, 0, Math.PI, 0);
  ctx.fill();

  // grounding shadow beneath Mega Charizard X
  ctx.fillStyle = 'rgba(2, 6, 14, 0.55)';
  ctx.beginPath();
  ctx.ellipse(hx + 46, 143, 30 - bob * 0.6, 5, 0, 0, Math.PI * 2);
  ctx.fill();

  // Mega Charizard X hero with atmospheric cyan backlight & full fallbacks
  let hero = GameAssets.titleHero && GameAssets.titleHero();
  if (!hero) {
    const direct = GameAssets._lazy(GameAssets.front, '_title_hero', 'assets/ui/title/mega_charizard_x_blend.png?v=8');
    hero = (GameAssets._ready(direct) ? direct : null) || GameAssets.frontFor('charizard', true) || GameAssets.frontFor('charizard') || Sprites.creature('charizard');
  }
  ctx.save();
  ctx.shadowColor = 'rgba(0, 188, 255, 0.55)';
  ctx.shadowBlur = 10;
  ctx.drawImage(hero, hx, hy, 108, 108);
  ctx.restore();

  // foreground drifting blue sparks around hero
  for (let i = 0; i < 8; i++) {
    ctx.fillStyle = i % 2 === 0 ? 'rgba(170,244,255,.9)' : 'rgba(64,204,255,.85)';
    const sx = hx + 8 + ((i * 29 + Math.sin(t * 1.4 + i) * 14 + 92) % 92);
    const sy = 148 - ((t * (18 + i * 2.5) + i * 19) % 108);
    ctx.fillRect(Math.round(sx), Math.round(sy), i % 3 === 0 ? 2 : 1, 1);
  }

  ctx.textAlign = 'center';
  ctx.font = '20px "Press Start 2P", monospace';
  ctx.fillStyle = '#051028';
  ctx.fillText('POKÉLEARN', CX + 2, 37);
  ctx.fillText('POKÉLEARN', CX, 37);
  ctx.fillStyle = '#103878';
  ctx.fillText('POKÉLEARN', CX + 2, 36);
  ctx.fillStyle = '#f4a420';
  ctx.fillText('POKÉLEARN', CX, 34);
  ctx.fillStyle = '#ffe662';
  ctx.fillText('POKÉLEARN', CX - 1, 32);

  ctx.font = '6.5px "Press Start 2P", monospace';
  ctx.fillStyle = '#051024';
  ctx.fillText('AI INTERACTIVE LEARNING RPG', CX + 1, 51);
  ctx.fillStyle = '#d8f4ff';
  ctx.fillText('AI INTERACTIVE LEARNING RPG', CX, 50);

  if (Math.floor(t * 1.5) % 2 === 0) {
    ctx.fillStyle = '#040a18';
    ctx.fillText('TURN COURSES INTO ADVENTURES!', CX + 1, 155);
    ctx.fillStyle = '#d8f6ff';
    ctx.fillText('TURN COURSES INTO ADVENTURES!', CX, 154);
  }
  ctx.textAlign = 'left';
}

async function titleFlow() {
  Game.mode = 'title';
  Sfx.playBgm('title');
  while (true) {
    const res = await UI.titleCourseMenu({ hasSave: SaveSys.hasLocal() });
    const label = res && res.action;

    if (label === 'NEW GAME') {
      Game.player = newPlayer();
      await enterWorld(true, res.course || null);
      return;
    }
    if (label === 'CONTINUE') {
      try {
        SaveSys.fromLocal();
        await enterWorld(false, null);
        return;
      } catch (e) {
        UI.toast('Save data is corrupted!');
      }
    }
    if (label === 'IMPORT CODE') {
      const code = await UI.importModal();
      if (!code) continue;
      try {
        SaveSys.fromCode(code);
        UI.toast('Save loaded!');
        await enterWorld(false, null);
        return;
      } catch (e) {
        UI.toast('Invalid save code!');
      }
    }
    if (label === 'DEMO BATTLE') {
      await UI.fadeOut(180);
      Game.player = newPlayer();
      Game.player.map = 'route1';
      Game.player.party = [
        makeCreature('charmander', 7),
        makeCreature('bulbasaur', 7),
        makeCreature('squirtle', 7),
      ];
      Game.player.bag = { potion: 3, superpotion: 1, pokeball: 5, greatball: 2 };
      Game.player.flags.starter = true;
      Game.player.flags.starter_id = 'charmander';
      Game.mode = 'boot';
      await UI.fadeIn(80);
      await Battle.start({
        trainer: {
          flag: 'tr_rex',
          name: 'Rival RONAN',
          party: [['squirtle', 6], ['pidgey', 5]],
          prize: 240,
        },
      });
      await UI.fadeOut(180);
      Game.player = null;
      Game.mode = 'title';
      await UI.fadeIn(180);
      continue;
    }
    if (label === 'DEMO OVERWORLD') {
      await UI.fadeOut(200);
      Game.player = newPlayer();
      Game.player.bag = { potion: 2, pokeball: 5 };
      Game.mode = 'overworld';
      Sfx.playMapBgm(Game.player.map);
      await UI.fadeIn(220);
      UI.showLocationBanner((MAPS[Game.player.map] && MAPS[Game.player.map].name) || 'YOUR ROOM');
      Game.busy = true;
      try {
        await UI.sayLines([
          'Morning light pours across your room in SAUDADE TOWN! Today you meet Prof. HICKORY at his Solar Lab.',
          'Check your STUDY DESK (Notes to Knowledge), MIRROR (appearance), CAMERA / PC (Oral Studio), or take the NORTH DOORWAY into the hallway!',
          '(ARROWS/WASD: move   hold X: run   Z: talk/confirm   X: back   ENTER: menu   M: sound)',
        ]);
      } finally {
        Game.busy = false;
        Input.clearPressed();
      }
      return;
    }
  }
}

async function enterWorld(isNew, uploadedCourse = null) {
  Game.busy = true;
  try {
    let courseTitle = 'your uploaded course';
    let statusObj = null;
    if (typeof AITutor !== 'undefined') {
      if (isNew) {
        if (uploadedCourse && uploadedCourse.course_id) {
          courseTitle = uploadedCourse.course_title || uploadedCourse.course_id;
          await AITutor.refreshStatus();
        } else {
          await AITutor.resetSession('vision_yolo_ocr', 'average');
        }
      } else {
        await AITutor.syncFromPlayerSave();
      }
      statusObj = AITutor.getStatus ? AITutor.getStatus() : null;
      if (statusObj && statusObj.course_title) courseTitle = statusObj.course_title;
    }

    const story = (typeof AITutor !== 'undefined' && AITutor.getCourseStory) ? AITutor.getCourseStory() : null;

    if (isNew) {
      await UI.fadeOut(240);
      await UI.incomingCallIntro({
        courseTitle,
        concepts: (statusObj && statusObj.concepts) || [],
        story,
      });
    } else {
      await UI.fadeOut(350);
    }

    Game.mode = 'overworld';
    Sfx.playMapBgm(Game.player.map);
    await UI.fadeIn(350);
    UI.showLocationBanner((MAPS[Game.player.map] && MAPS[Game.player.map].name) || 'YOUR ROOM');

    if (isNew) {
      await UI.sayLines([
        `YOU: Okay... Professor HICKORY and PECAN are waiting downstairs for me to begin "${courseTitle}"!`,
        `YOU: Let's inspect my STUDY DESK (Notes to Knowledge) or MIRROR if needed, then head through the NORTH DOORWAY downstairs!`,
      ]);
      if (story && Array.isArray(story.story_intro) && story.story_intro.length) {
        await UI.sayLines([...story.story_intro, '(ARROWS/WASD: move   hold X: run   Z: talk/confirm   ENTER: menu   M: sound)']);
      } else {
        await UI.say('(ARROWS/WASD: move   hold X: run   Z: talk/confirm   X: back   ENTER: menu   M: sound)');
      }
    }
  } finally {
    Game.busy = false;
    Input.clearPressed();
  }
}

// ---------------- boot ----------------
window.addEventListener('load', () => {
  const cv = document.getElementById('game');
  _ctx = cv.getContext('2d');
  _ctx.imageSmoothingEnabled = false;
  Sprites.init();
  GameAssets.init();
  UI.init();
  if (typeof AITutor !== 'undefined') AITutor.init();
  setupMobile();
  // Title-screen roar: audio needs a user gesture, so it plays on the
  // first key press / touch while the title is showing.
  let roared = false;
  const titleRoar = () => {
    if (roared || Game.mode !== 'title') return;
    roared = true;
    setTimeout(() => Sfx.roar(), 100);
  };
  window.addEventListener('keydown', titleRoar, true);
  window.addEventListener('touchstart', titleRoar, true);
  requestAnimationFrame(mainLoop);
  titleFlow();
  // Warm every asset in the background right after first paint — the page
  // load is unaffected, but everything is cached before it's needed.
  setTimeout(() => GameAssets.preloadAll(), 150);
});

// ---------------- scaling + fullscreen + touch controls ----------------
function setupMobile() {
  const screenEl = document.getElementById('screen');
  const cv = document.getElementById('game');

  // The logical viewport WIDENS to match the screen's aspect ratio
  // (240..360 logical px), then the stage scales to fill — so the game
  // takes the entire screen on desktop and phones with no black bars.
  function updateViewport() {
    const aspect = window.innerWidth / Math.max(1, window.innerHeight);
    const w = Math.max(240, Math.min(360, Math.round(160 * aspect / 2) * 2));
    if (Game.viewW !== w) {
      Game.viewW = w;
      cv.width = w * 2;          // 2x internal resolution
      cv.height = 320;
      _ctx.imageSmoothingEnabled = false; // canvas resize resets ctx state
      screenEl.style.width = (w * 3) + 'px';
    }
  }

  function fitScreen() {
    updateViewport();
    const s = Math.min(window.innerWidth / (Game.viewW * 3), window.innerHeight / 480);
    screenEl.style.transform = `scale(${Math.max(0.3, s)})`;
  }
  window.addEventListener('resize', fitScreen);
  window.addEventListener('orientationchange', () => setTimeout(fitScreen, 200));

  // F toggles real browser fullscreen on desktop.
  window.addEventListener('keydown', (e) => {
    if (e.key !== 'f' && e.key !== 'F') return;
    if (e.target && e.target.tagName === 'TEXTAREA') return;
    const root = document.documentElement;
    if (!document.fullscreenElement) {
      if (root.requestFullscreen) root.requestFullscreen().catch(() => {});
    } else if (document.exitFullscreen) {
      document.exitFullscreen().catch(() => {});
    }
  });

  // PWA: register the service worker (https/installed app only; file:// skips).
  if ('serviceWorker' in navigator && location.protocol.startsWith('http')) {
    navigator.serviceWorker.register('sw.js').catch(() => {});
  }

  // Touch detection: controls appear only when touch is the PRIMARY input
  // (coarse pointer AND no hover) — a touchscreen laptop with a keyboard
  // stays in keyboard mode. A real tap shows them; a keypress hides them.
  const touchPrimary = window.matchMedia
    && matchMedia('(pointer: coarse)').matches
    && matchMedia('(hover: none)').matches;
  if (touchPrimary) document.body.classList.add('touch');

  window.addEventListener('touchstart', () => {
    if (!document.body.classList.contains('touch')) {
      document.body.classList.add('touch');
      fitScreen();
    }
  }, { passive: true });
  window.addEventListener('keydown', () => {
    if (document.body.classList.contains('touch')) {
      document.body.classList.remove('touch');
      fitScreen();
    }
  });

  // Kill page panning/bounce entirely while in touch mode — the game is the
  // whole page. (Textareas keep their internal scrolling for save codes.)
  document.addEventListener('touchmove', (e) => {
    if (!document.body.classList.contains('touch')) return;
    if (e.target && e.target.tagName === 'TEXTAREA') return;
    if (e.target && e.target.closest && e.target.closest('.ai-scroll')) return;
    e.preventDefault();
  }, { passive: false });

  // Try to lock to landscape where the platform allows it (needs fullscreen
  // on most Android browsers; harmless no-op elsewhere).
  const tryLock = () => {
    try {
      if (screen.orientation && screen.orientation.lock) {
        screen.orientation.lock('landscape').catch(() => {});
      }
    } catch (e) { /* unsupported — CSS overlay handles portrait */ }
  };
  document.addEventListener('touchstart', tryLock, { once: true });

  // Wire every on-screen button into the shared Input press/release path
  // (always wired; they're only visible in touch mode).
  document.querySelectorAll('#touch-controls [data-k]').forEach(btn => {
    const k = btn.dataset.k;
    const down = (e) => { e.preventDefault(); btn.classList.add('on'); Input.press(k); };
    const up = (e) => { e.preventDefault(); btn.classList.remove('on'); Input.release(k); };
    btn.addEventListener('touchstart', down, { passive: false });
    btn.addEventListener('touchend', up, { passive: false });
    btn.addEventListener('touchcancel', up, { passive: false });
    btn.addEventListener('mousedown', down);
    btn.addEventListener('mouseup', up);
    btn.addEventListener('mouseleave', (e) => { if (btn.classList.contains('on')) up(e); });
    btn.addEventListener('contextmenu', (e) => e.preventDefault());
  });
  fitScreen();
}

// ---------------- debug hooks (console only) ----------------
window.DEBUG = {
  game: Game,
  give(speciesId, level = 5) {
    Game.player.party.push(makeCreature(speciesId, level));
  },
  heal() {
    for (const c of Game.player.party) { c.hp = c.maxHp; c.status = null; }
  },
  money(n = 99999) { Game.player.money = n; },
  warp(map, x, y) { Game.player.map = map; Game.player.x = x; Game.player.y = y; },
};
