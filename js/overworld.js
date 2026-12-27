// ===== Overworld engine =====
const DELTA = { up: [0, -1], down: [0, 1], left: [-1, 0], right: [1, 0] };
const OPPOSITE = { up: 'down', down: 'up', left: 'right', right: 'left' };

// The rival always picks the starter that counters the player's choice.
const RIVAL_COUNTER = { bulbasaur: 'charmander', charmander: 'squirtle', squirtle: 'bulbasaur' };

const Overworld = (() => {
  const TILE = 16, VIEW_W = 240, VIEW_H = 160;
  const STEP_TIME = 0.18;   // seconds per tile
const RUN_STEP_TIME = 0.1; // holding B outdoors (Pokemon Void running shoes)
  const FACE_DELAY = 0.07;  // tap-to-turn grace period

  let moving = null;        // { fromX, fromY, t }
  let faceTimer = 0;
  let bumpCooldown = 0;
  let blockedDir = null;    // direction of a gate that just refused us; re-arm on release
  let escortActors = [];
  let escortPlayer = null;
  let playerEmote = null;
  const dustPuffs = [];

  function map() { return MAPS[Game.player.map]; }
  function mapW() { return map().rows[0].length; }
  function mapH() { return map().rows.length; }
  function tileAt(x, y) {
    const m = map();
    if (y < 0 || y >= m.rows.length || x < 0 || x >= m.rows[y].length) return null;
    return m.rows[y][x];
  }
  function visibleNpcs() {
    return (map().npcs || []).filter(n => !(n.hiddenIf && Game.player.flags[n.hiddenIf]));
  }
  function npcAt(x, y) {
    return visibleNpcs().find(n => n.x === x && n.y === y) || null;
  }
  function isSolid(x, y) {
    const ch = tileAt(x, y);
    if (ch === null) return true;
    if (SOLID_TILES.has(ch)) return true;
    if (Game.player.map === 'moms_room' && !Game.player.flags.moms_room_gift && x === 8 && y === 4) return true;
    // tiles under a building image are solid (doors stay enterable)
    if (ch !== 'D' && GameAssets.decalSolid(Game.player.map, x, y)) return true;
    if (npcAt(x, y)) return true;
    return false;
  }

  function runAsync(fn) {
    if (Game.busy) return;
    Game.busy = true;
    Promise.resolve(fn()).catch(e => console.error(e)).finally(() => {
      Game.busy = false;
      Input.clearPressed();
    });
  }

  // ---------------- update ----------------
  function update(dt) {
    for (let i = dustPuffs.length - 1; i >= 0; i--) {
      dustPuffs[i].life -= dt;
      if (dustPuffs[i].life <= 0) dustPuffs.splice(i, 1);
    }
    if (Game.mode !== 'overworld' || Game.busy) return;
    const p = Game.player;
    if (bumpCooldown > 0) bumpCooldown -= dt;

    if (moving) {
      moving.t += dt / (moving.run ? RUN_STEP_TIME : STEP_TIME);
      if (moving.t >= 1) {
        moving = null;
        onStepComplete();
      }
      return;
    }

    if (Input.consume('start')) { runAsync(startMenu); return; }
    if (Input.consume('a')) { runAsync(interact); return; }
    Input.consume('b');

    const dir = Input.dirHeld();
    if (!dir) { faceTimer = 0; blockedDir = null; return; }
    if (blockedDir && dir !== blockedDir) blockedDir = null;

    if (p.facing !== dir) {
      p.facing = dir;
      faceTimer = FACE_DELAY;
      return;
    }
    if (faceTimer > 0) { faceTimer -= dt; return; }

    const [dx, dy] = DELTA[dir];
    const tx = p.x + dx, ty = p.y + dy;

    // map edge → link to neighbor map
    if (tileAt(tx, ty) === null) {
      if (dir === blockedDir) return; // gate already warned; wait for key release
      const link = (map().links || {})[dir];
      if (link) runAsync(() => traverseLink(dir, link));
      return;
    }
    if (isSolid(tx, ty)) {
      if (bumpCooldown <= 0) { Sfx.bump(); bumpCooldown = 0.4; }
      return;
    }
    // Holding B outdoors = Pokémon Void running shoes (Run sheet + faster steps + light dust puff).
    const isRun = !!(Input.held.b && map().outdoor);
    if (isRun && dustPuffs.length < 18) {
      dustPuffs.push({ x: p.x * TILE + 8, y: p.y * TILE + 14, life: 0.24 });
    }
    moving = { fromX: p.x, fromY: p.y, t: 0, run: isRun };
    p.x = tx; p.y = ty;
  }

  function onStepComplete() {
    const p = Game.player;
    const ch = tileAt(p.x, p.y);

    // warp tiles (doors / exit mats / stairs)
    const warp = (map().warps || {})[`${p.x},${p.y}`];
    if (warp) { runAsync(() => doWarp(warp)); return; }

    // wild encounters in tall grass
    const enc = map().encounters;
    if (ch === 't' && enc && Math.random() < enc.rate) {
      runAsync(() => startWildEncounter(enc));
      return;
    }

    // trainer line-of-sight
    for (const npc of visibleNpcs()) {
      if (!npc.trainer || npc.trainer.range <= 0) continue;
      if (Game.player.flags[npc.trainer.flag]) continue;
      if (seesPlayer(npc)) {
        runAsync(() => trainerApproach(npc));
        return;
      }
    }
  }

  // Trainers watch all four directions — sneaking behind them doesn't work.
  // When they spot the player they spin to face that direction first.
  function seesPlayer(npc) {
    const p = Game.player;
    for (const dir of ['up', 'down', 'left', 'right']) {
      const [dx, dy] = DELTA[dir];
      for (let i = 1; i <= npc.trainer.range; i++) {
        const x = npc.x + dx * i, y = npc.y + dy * i;
        if (p.x === x && p.y === y) { npc.facing = dir; return true; }
        const ch = tileAt(x, y);
        if (ch === null || SOLID_TILES.has(ch) || npcAt(x, y)) break;
      }
    }
    return false;
  }

  // ---------------- warps & links ----------------
  function expandWaypoints(pts) {
    if (!pts || !pts.length) return [];
    const out = [[pts[0][0], pts[0][1]]];
    for (let i = 0; i < pts.length - 1; i++) {
      let [x, y] = pts[i];
      const [tx, ty] = pts[i + 1];
      while (x !== tx || y !== ty) {
        if (x < tx) x++;
        else if (x > tx) x--;
        else if (y < ty) y++;
        else if (y > ty) y--;
        out.push([x, y]);
      }
    }
    return out;
  }

  function sampleRunnerAt(path, delayTiles, sec, tileSec, run, endFacing) {
    const L = path.length;
    if (L <= 1) {
      return { px: path[0][0] * TILE, py: path[0][1] * TILE, facing: endFacing || 'down', frame: 0, run: false, finished: true };
    }
    const startSec = (delayTiles || 0) * tileSec;
    const u = Math.max(0, Math.min(L - 1, (sec - startSec) / tileSec));
    if (sec < startSec) {
      const dx0 = path[1][0] - path[0][0], dy0 = path[1][1] - path[0][1];
      const f0 = dx0 > 0 ? 'right' : dx0 < 0 ? 'left' : dy0 > 0 ? 'down' : 'up';
      return { px: path[0][0] * TILE, py: path[0][1] * TILE, facing: f0, frame: 0, run: false, finished: false };
    }
    if (u >= L - 1) {
      const dxE = path[L - 1][0] - path[L - 2][0], dyE = path[L - 1][1] - path[L - 2][1];
      const fE = endFacing || (dxE > 0 ? 'right' : dxE < 0 ? 'left' : dyE > 0 ? 'down' : 'up');
      return { px: path[L - 1][0] * TILE, py: path[L - 1][1] * TILE, facing: fE, frame: 0, run: false, finished: true };
    }
    const idx = Math.floor(u);
    const frac = u - idx;
    const [x0, y0] = path[idx], [x1, y1] = path[idx + 1];
    const dx = x1 - x0, dy = y1 - y0;
    const facing = dx > 0 ? 'right' : dx < 0 ? 'left' : dy > 0 ? 'down' : 'up';
    return {
      px: (x0 + dx * frac) * TILE,
      py: (y0 + dy * frac) * TILE,
      facing,
      frame: Math.floor(u * 4) % 4,
      run,
      finished: false,
    };
  }

  function runEscortSegment(runners, playerSpec, tileSec) {
    const compiled = runners.map(r => ({
      kind: r.kind,
      stopKind: r.stopKind || r.kind,
      delay: r.delay || 0,
      endFacing: r.endFacing || null,
      path: expandWaypoints(r.pts),
    }));
    const pCompiled = {
      delay: playerSpec.delay || 0,
      run: playerSpec.run !== false,
      endFacing: playerSpec.endFacing || null,
      path: expandWaypoints(playerSpec.pts),
    };
    const allSpecs = compiled.concat([pCompiled]);
    const totalSec = Math.max(...allSpecs.map(s => (Math.max(0, s.path.length - 1) + s.delay) * tileSec));

    return new Promise((resolve) => {
      let t0 = null;
      function tick(ts) {
        if (t0 === null) t0 = ts;
        const sec = Math.min(totalSec, (ts - t0) / 1000);
        escortActors = compiled.map(r => {
          const st = sampleRunnerAt(r.path, r.delay, sec, tileSec, false, r.endFacing);
          return {
            kind: st.finished ? r.stopKind : r.kind,
            px: st.px, py: st.py, facing: st.facing, frame: st.frame,
          };
        });
        const pst = sampleRunnerAt(pCompiled.path, pCompiled.delay, sec, tileSec, pCompiled.run, pCompiled.endFacing);
        escortPlayer = pst;
        Game.player.x = Math.round(pst.px / TILE);
        Game.player.y = Math.round(pst.py / TILE);
        Game.player.facing = pst.facing;
        if (sec >= totalSec) {
          resolve();
          return;
        }
        requestAnimationFrame(tick);
      }
      requestAnimationFrame(tick);
    });
  }

  async function rivalLabEscortCutscene() {
    const introPecan = visibleNpcs().find(n => n.id === 'intro_pecan');
    try {
      await wait(160);
      Sfx.stopBgm();
      await UI.say("???: Heyyyy! Wait up!");
      playerEmote = '?';
      Sfx.exclaim();
      await wait(450);
      playerEmote = null;
      Sfx.playBgm('pecan', { loop: true, vol: 0.44 });
      if (introPecan) {
        introPecan.emote = '!';
        Sfx.exclaim();
        await wait(380);
        introPecan.emote = null;
      }
      await UI.sayLines([
        "PECAN: Morning, rookie! Right on time — everyone met out front so we can head to Dad's Solar Lab together!",
        "RONAN: I already timed the clean sandy road down Saudade Avenue. Hold X (or B) outdoors to sprint with your Running Shoes!",
        "NYA: Last one through the southern arch gets the sleepiest starter!",
        "SEREN: Stay behind us down Saudade Avenue so you know the exact route back anytime. Let's run!",
      ]);

      Game.player.flags.met_rivals_intro = true;
      await runEscortSegment(
        [
          { kind: 'rival_ronan_run', stopKind: 'rival_ronan', delay: 0.0, pts: [[27, 18], [27, 46], [48, 46], [48, 63]] },
          { kind: 'rival_nya_run',   stopKind: 'rival_nya',   delay: 0.5, pts: [[28, 18], [27, 18], [27, 46], [48, 46], [48, 63]] },
          { kind: 'rival_seren_run', stopKind: 'rival_seren', delay: 1.0, pts: [[29, 18], [27, 18], [27, 46], [48, 46], [48, 63]] },
          { kind: 'void_pecan',      stopKind: 'void_pecan',  delay: 2.2, pts: [[28, 17], [28, 18], [27, 18], [27, 46], [48, 46], [48, 63]] },
        ],
        { delay: 3.0, run: true, pts: [[28, 16], [28, 18], [27, 18], [27, 46], [48, 46], [48, 63]] },
        0.115
      );

      await UI.fadeOut(260);
      Game.player.map = 'lab_grounds';
      Game.player.x = 23;
      Game.player.y = 30;
      Game.player.facing = 'up';
      Sfx.playMapBgm('lab_grounds');
      escortPlayer = { px: 23 * TILE, py: 30 * TILE, facing: 'up', frame: 0, run: false };
      escortActors = [
        { kind: 'void_pecan',      px: 23 * TILE, py: 26 * TILE, facing: 'up', frame: 0 },
        { kind: 'rival_ronan_run', px: 23 * TILE, py: 27 * TILE, facing: 'up', frame: 0 },
        { kind: 'rival_nya_run',   px: 23 * TILE, py: 28 * TILE, facing: 'up', frame: 0 },
        { kind: 'rival_seren_run', px: 23 * TILE, py: 29 * TILE, facing: 'up', frame: 0 },
      ];
      await UI.fadeIn(240);

      await runEscortSegment(
        [
          { kind: 'void_pecan',      stopKind: 'void_pecan',  delay: 0.0, pts: [[23, 26], [23, 24], [25, 24], [25, 14]],           endFacing: 'down' },
          { kind: 'rival_ronan_run', stopKind: 'rival_ronan', delay: 0.0, pts: [[23, 27], [23, 24], [25, 24], [25, 15], [24, 15]], endFacing: 'down' },
          { kind: 'rival_nya_run',   stopKind: 'rival_nya',   delay: 0.0, pts: [[23, 28], [23, 24], [25, 24], [25, 15], [26, 15]], endFacing: 'down' },
          { kind: 'rival_seren_run', stopKind: 'rival_seren', delay: 0.0, pts: [[23, 29], [23, 24], [25, 24], [25, 16], [24, 16]], endFacing: 'right' },
        ],
        { delay: 0.0, run: true, pts: [[23, 30], [23, 24], [25, 24], [25, 16]], endFacing: 'up' },
        0.115
      );

      Game.player.x = 25;
      Game.player.y = 16;
      Game.player.facing = 'up';
      escortPlayer = null;

      await UI.sayLines([
        "PECAN: Here we are — Prof. HICKORY's Solar Lab! Step right through that front door whenever you're ready.",
        "RONAN: Inside are Tamatoo, Flaret, and Cubble — plus the Diagram Lab Consoles and Oral Verifier!",
        "NYA: We'll wait right inside by the starter table. Don't keep the Professor waiting!",
      ]);
      Sfx.door();
      escortActors = [];
      UI.showLocationBanner("HICKORY'S LAB GROUNDS");
    } finally {
      playerEmote = null;
      if (introPecan) introPecan.emote = null;
      escortActors = [];
      escortPlayer = null;
    }
  }

  async function doWarp(warp) {
    if (Game.player.map === 'house' && warp.map === 'hometown' && !Game.player.flags.sent_off) {
      const mom = visibleNpcs().find(n => n.id === 'mom');
      if (mom) {
        mom.emote = '!';
        Sfx.exclaim();
        await wait(400);
        mom.emote = null;
        mom.facing = 'down';
      }
      Game.player.facing = 'up';
      await UI.sayLines([
        "MOM: Wait a second, sweetheart! Heading off to Prof. HICKORY's Solar Lab already?",
        "MOM: Put on your father's RUNNING SHOES (hold X or B outdoors to sprint!), and take this POTION just in case.",
        "MOM: Assistant PECAN and your three rivals are waiting right outside the front door!",
      ]);
      Game.player.bag.potion = (Game.player.bag.potion || 0) + 1;
      Game.player.flags.sent_off = true;
      Sfx.itemGet();
      UI.toast('Got Running Shoes & Potion!');
      if (UI.showQuestBanner) {
        UI.showQuestBanner('THE SOLAR LAB', 'Follow your rivals south through Saudade Town');
      }
    }

    if (MAPS[warp.map] && MAPS[warp.map].outdoor && !map().outdoor) Sfx.doorExit();
    else Sfx.door();
    await UI.fadeOut(280);
    Game.player.map = warp.map;
    Game.player.x = warp.x;
    Game.player.y = warp.y;
    Game.player.facing = warp.facing || 'down';
    Sfx.playMapBgm(warp.map);
    // Reaching a healing center makes it the blackout respawn point.
    if ((MAPS[warp.map].npcs || []).some(n => n.special === 'nurse')) {
      Game.player.respawn = { map: warp.map, x: warp.x, y: warp.y };
    }
    await UI.fadeIn(280);
    if (UI.showLocationBanner && MAPS[warp.map]) {
      UI.showLocationBanner(MAPS[warp.map].name);
    }
    if (warp.map === 'hometown' && !Game.player.flags.met_rivals_intro) {
      await rivalLabEscortCutscene();
    } else if (warp.map === 'radio_studio' && !Game.player.flags.radio_intro_done) {
      await radioWelcomeScenario();
    } else if (warp.map === 'study_library' && !Game.player.flags.library_intro_done) {
      await libraryWelcomeScenario();
    }
  }

  async function traverseLink(dir, link) {
    const p = Game.player;
    // links: a map id (legacy: keep the column, wrap the row) or { map, x, y, facing }
    const targetId = typeof link === 'string' ? link : link.map;
    if (targetId === 'route1' && p.map === 'hometown' && !p.flags.starter) {
      await UI.say("Whoa there! Wild computational creatures roam the tall grass out that way.");
      await UI.say("Meet Prof. HICKORY at his Solar Lab south of town first! Follow the sandy avenue south past the market.");
      blockedDir = dir; // don't re-trigger until the key is released
      return;
    }
    const target = MAPS[targetId];
    await UI.fadeOut(220);
    p.map = targetId;
    if (typeof link === 'object') {
      p.x = link.x; p.y = link.y;
      if (link.facing) p.facing = link.facing;
    } else {
      if (dir === 'up') p.y = target.rows.length - 1;
      if (dir === 'down') p.y = 0;
    }
    Sfx.playMapBgm(targetId);
    if (UI.showLocationBanner) UI.showLocationBanner(target.name);
    else UI.toast(target.name);
    await UI.fadeIn(220);
  }

  // ---------------- interaction ----------------
  async function interact() {
    const p = Game.player;
    const [dx, dy] = DELTA[p.facing];
    let tx = p.x + dx, ty = p.y + dy;

    let npc = npcAt(tx, ty);
    // talking across a counter
    if (!npc && tileAt(tx, ty) === 'k') npc = npcAt(tx + dx, ty + dy);
    if (npc) { await talkTo(npc); return; }

    const ch = tileAt(tx, ty);
    if (Game.player.map === 'moms_room' && !Game.player.flags.moms_room_gift && tx === 8 && ty === 4) {
      Game.player.flags.moms_room_gift = true;
      Game.player.bag.superpotion = (Game.player.bag.superpotion || 0) + 1;
      Sfx.itemGet();
      await UI.say("Found a SUPER POTION tucked beside Mom's bed! Put it in the Bag.");
      return;
    }
    const sign = (map().signs || {})[`${tx},${ty}`];
    if (sign) { await UI.say(sign); return; }
    if (ch === '1' || ch === '2' || ch === '3') { await pedestal(tx, ty); return; }
    if (ch === 'H') {
      await UI.say("HICKORY'S VISION CONSOLE: Booting Course Diagram Lab...");
      await UI.dinoDiagramScreen();
      return;
    }
    if (Game.player.map === 'bedroom' && ch === 'M') {
      if (await UI.yesNo("It's your wardrobe mirror! Want to adjust your Trainer look or name?")) {
        await UI.customizeModal();
        if (typeof PlayerAvatar !== 'undefined') Game.player.avatar = PlayerAvatar.get();
        UI.toast('Looking sharp!');
      }
      return;
    }
    if (Game.player.map === 'moms_room' && ch === 'k') {
      await UI.say("MOM'S JOURNAL: \"Have a wonderful first day with Prof. Hickory! Check beside the bed if you missed my spare travel gift!\"");
      return;
    }
    if (Game.player.map === 'bedroom' && ch === 'k') {
      await openOralStudio('coach', "YOUR CAMERA & STUDIO PC: Booting ORAL STUDIO (Presentation Coach & Oral Verifier)...");
      return;
    }
    if (Game.player.map === 'bedroom' && ch === 'b') {
      await openNotesStudio('chat', "YOUR STUDY DESK: Opening NOTES TO KNOWLEDGE Study Studio...");
      return;
    }
    if (Game.player.map === 'house' && ch === 'k') {
      await UI.say("MOM'S KITCHEN & TV: Fresh tea is steeping, and the Drapalla Research channel is airing tips!");
      return;
    }
    if (Game.player.map === 'old_gym' && ch === 'k') {
      await oralCoachFlow();
      return;
    }
    if (Game.player.map === 'healstone' && ch === 'k') {
      await nurseFlow();
      return;
    }
    if (Game.player.map === 'shop1' && ch === 'k') {
      await shopFlow();
      return;
    }
    if (Game.player.map === 'radio_studio' && ch === 'k') {
      await openPodcastStudio('player', "BROADCAST CONSOLE: Tuning into EDUCAST RADIO 16-Bit AI Podcast Studio...");
      return;
    }
    if (Game.player.map === 'radio_studio' && ch === 'b') {
      await openPodcastStudio('ask', "STUDIO ARCHIVE & RECORD RACK: Opening Ask-the-Show Podcast Q&A Deck...");
      return;
    }
    if (Game.player.map === 'study_library' && ch === 'k') {
      await librarianFlow();
      return;
    }
    if (Game.player.map === 'study_library' && ch === 'b') {
      await openNotesStudio('chat', "STUDY ARCHIVE SHELF: Opening NOTES TO KNOWLEDGE Studio...");
      return;
    }
    if (Game.player.map === 'lab' && ch === 'k') {
      await openOralStudio('verify', "HICKORY'S WAVE-MONITOR PC: Booting Oral Explanation Verifier...");
      return;
    }
    if (Game.player.map === 'lab' && ch === 'b') {
      await openPodcastStudio('player', "RESEARCH AUDIO SHELF: Opening EDUCAST AI Podcast & Research Audio Logs...");
      return;
    }
    if (ch === 'B') { await UI.say('The bed is neatly made. No time for napping — adventure calls!'); return; }
    if (ch === 'b') { await UI.say('Field guides, maps, and research notebooks on learning algorithms.'); return; }
  }

  const NPC_PERSONA_MAP = {
    mom:             { key: 'mom',             speaker: 'MOM' },
    rival_mom:       { key: 'rival_mom',       speaker: "RONAN'S MOM" },
    prof:            { key: 'prof_ada',        speaker: 'PROF. HICKORY' },
    pecan:           { key: 'pecan',           speaker: 'ASSISTANT PECAN' },
    intro_pecan:     { key: 'pecan',           speaker: 'ASSISTANT PECAN' },
    kaia_coach:      { key: 'kaia_coach',      speaker: 'COACH KAIA' },
    rex:             { key: 'tr_rex',          speaker: 'RIVAL RONAN' },
    intro_ronan:     { key: 'tr_rex',          speaker: 'RIVAL RONAN' },
    nya:             { key: 'tr_nya',          speaker: 'RIVAL NYA' },
    nya_lab:         { key: 'tr_nya',          speaker: 'RIVAL NYA' },
    intro_nya:       { key: 'tr_nya',          speaker: 'RIVAL NYA' },
    seren:           { key: 'tr_seren',        speaker: 'RIVAL SEREN' },
    seren_lab:       { key: 'tr_seren',        speaker: 'RIVAL SEREN' },
    intro_seren:     { key: 'tr_seren',        speaker: 'RIVAL SEREN' },
    seren_dad:       { key: 'seren_dad',       speaker: 'DR. VANCE' },
    seren_kid:       { key: 'seren_kid',       speaker: 'LUMI' },
    lillia:          { key: 'lillia',          speaker: 'LILLIA' },
    zeryn:           { key: 'zeryn',           speaker: 'ZERYN' },
    maple_in:        { key: 'hv2',             speaker: 'MAPLE' },
    jinjoe:          { key: 'jinjoe',          speaker: 'JINJOE' },
    hv1:             { key: 'hv1',             speaker: 'HEIMSKUR' },
    hv2:             { key: 'hv2',             speaker: 'MAPLE' },
    hv3:             { key: 'hv3',             speaker: 'YUI' },
    lab_aide:        { key: 'lab_aide',        speaker: 'LAB AIDE TOMAS' },
    cal:             { key: 'tr_cal',          speaker: 'SCOUT CAL' },
    mira:            { key: 'tr_mira',         speaker: 'MIRA' },
    sv1:             { key: 'sv1',             speaker: 'BORIS' },
    sv2:             { key: 'sv2',             speaker: 'RYKER' },
    boris:           { key: 'sv1',             speaker: 'FARMER BORIS' },
    daisy_l:         { key: 'daisy_l',         speaker: 'DAISY' },
    stefan:          { key: 'stefan',          speaker: 'STEFAN' },
    linda_l:         { key: 'linda_l',         speaker: 'LINDA' },
    squiddi:         { key: 'squiddi',         speaker: 'SCHOLAR TIM' },
    nurse1:          { key: 'nurse',           speaker: 'NURSE JOYCE' },
    clerk1:          { key: 'clerk',           speaker: 'CLERK OTTO' },
    siesta:          { key: 'tr_rocco',        speaker: 'RANCHER SIESTA' },
    forest:          { key: 'tr_forest',       speaker: 'RANCHER FOREST' },
    mason:           { key: 'tr_mason',        speaker: 'LEADER CLARA' },
    dj_ella:         { key: 'dj_ella',         speaker: 'HOST ELLA' },
    cohost_leo:      { key: 'cohost_leo',      speaker: 'CO-HOST LEO' },
    librarian_clara: { key: 'librarian_clara', speaker: 'LIBRARIAN CLARA' },
    scholar_sam:     { key: 'scholar_sam',     speaker: 'SCHOLAR SAM' },
  };

  function getStoryGreeting(npcKey, fallbackText) {
    const story = (typeof AITutor !== 'undefined' && AITutor.getCourseStory) ? AITutor.getCourseStory() : null;
    if (story && story.npc_greetings && story.npc_greetings[npcKey]) {
      return story.npc_greetings[npcKey];
    }
    return fallbackText;
  }

  async function askNpcChoice(prompt, options) {
    if (prompt) await UI.say(prompt, { noWait: true, keep: true });
    const idx = await UI.choose(options, { style: { right: '14px', bottom: '126px' } });
    UI.hideDialog();
    return idx;
  }

  async function talkTo(npc) {
    // face the player
    npc.facing = OPPOSITE[Game.player.facing];
    if (npc.special === 'nurse') return nurseFlow();
    if (npc.special === 'shop') return shopFlow();
    if (npc.special === 'prof') return profFlow();
    if (npc.special === 'pecan') return pecanFlow();
    if (npc.special === 'oral_coach') return oralCoachFlow();
    if (npc.special === 'parent') return parentFlow();
    if (npc.special === 'radio_host') return radioHostFlow();
    if (npc.special === 'radio_cohost') return radioCohostFlow();
    if (npc.special === 'librarian') return librarianFlow();
    if (npc.special === 'library_student') return libraryStudentFlow();
    if (npc.trainer) return trainerFlow(npc);
    const meta = NPC_PERSONA_MAP[npc.id] || { key: 'villager', speaker: 'TOWNIE' };
    const fallbackGreet = (npc.dialog && npc.dialog[0]) || `${meta.speaker}: Lovely day for studying!`;
    const greet = getStoryGreeting(meta.key, fallbackGreet);
    await UI.say(greet);
    if (UI.npcChatModal) {
      const pick = await askNpcChoice(`Chat with ${meta.speaker} about your course?`, ['ASK ABOUT COURSE', 'BYE']);
      if (pick === 0) {
        await UI.npcChatModal({ npcKey: meta.key, speaker: meta.speaker, greeting: greet });
      }
    }
  }

  async function pecanFlow() {
    const greet = getStoryGreeting(
      'pecan',
      "PECAN: Hey there! I keep Dad's Diagram Lab Consoles and Study Journal humming smoothly."
    );
    await UI.say(greet);
    const pick = await askNpcChoice('PECAN: Which lab tool would you like to open?', [
      'DIAGRAM LAB', 'STUDY JOURNAL', 'ASK PECAN', 'BYE',
    ]);
    if (pick === 0 && UI.dinoDiagramScreen) {
      await UI.dinoDiagramScreen();
    } else if (pick === 1 && UI.questScreen) {
      await UI.questScreen(0);
    } else if (pick === 2 && UI.npcChatModal) {
      await UI.npcChatModal({ npcKey: 'pecan', speaker: 'ASSISTANT PECAN', greeting: greet });
    } else {
      await UI.say("PECAN: You can also inspect the glowing Vision Consoles along the top wall or the Wave Monitor on the left!");
    }
  }

  async function oralCoachFlow() {
    const greet = getStoryGreeting(
      'kaia_coach',
      "KAIA: Welcome to SAUDADE ORAL ARENA! Train crisp delivery with Presentation Coach or verify explanations against your slides."
    );
    await UI.say(greet);
    const pick = await askNpcChoice('KAIA: Which Oral AI Studio mode would you like?', [
      'LIVE PRESENTATION COACH', 'ORAL VERIFIER', 'ASK COACH KAIA', 'BYE',
    ]);
    if (pick === 0) {
      await openOralStudio('coach', "KAIA: Stepping up to the podium — let's analyze your pacing, clarity, and vocal energy!");
    } else if (pick === 1) {
      await openOralStudio('verify', "KAIA: Launching Oral Verifier — defend any concept against your course slides!");
    } else if (pick === 2 && UI.npcChatModal) {
      await UI.npcChatModal({ npcKey: 'kaia_coach', speaker: 'COACH KAIA', greeting: greet });
    } else {
      await UI.say("KAIA: Practice anytime right here or at your bedroom Desk PC!");
    }
  }

  async function parentFlow() {
    const f = Game.player.flags;
    const momGreet = getStoryGreeting('mom', 'MOM: Up already? Today is the day your KnowledgeQuest research begins!');
    if (!f.sent_off) {
      await UI.sayLines([
        momGreet,
        "MOM: Put on your father's RUNNING SHOES (hold X or B outdoors to sprint!) and take this POTION — Assistant PECAN and your 3 rivals are outside!",
      ]);
      Game.player.bag.potion = (Game.player.bag.potion || 0) + 1;
      Sfx.itemGet();
      UI.toast('Got Running Shoes & Potion!');
      f.sent_off = true;
      if (UI.showQuestBanner) {
        UI.showQuestBanner('THE SOLAR LAB', 'Follow your rivals south through Saudade Town');
      }
      return;
    }
    await UI.say(momGreet);
    const pick = await askNpcChoice('MOM: What do you need, sweetheart?', ['REST & HEAL', 'ASK ABOUT COURSE', 'BYE']);
    if (pick === 1 && UI.npcChatModal) {
      await UI.npcChatModal({ npcKey: 'mom', speaker: 'MOM', greeting: momGreet });
      return;
    }
    if (pick !== 0) { await UI.say('MOM: Take care out there. Dinner is whenever you come home.'); return; }
    await UI.fadeOut(300);
    Sfx.heal();
    for (const c of Game.player.party) {
      c.hp = c.maxHp;
      c.status = null;
      c.sleepTurns = 0;
      for (const m of c.moves) m.pp = m.maxPp;
    }
    Game.player.respawn = { map: Game.player.map, x: Game.player.x, y: Game.player.y };
    await wait(500);
    await UI.fadeIn(300);
    await UI.say('MOM: There. Good as new, the whole lot of you.');
  }

  async function nurseFlow() {
    const greet = getStoryGreeting('nurse', 'NURSE JOYCE: Welcome to the POKEMON CENTER.');
    await UI.say(greet);
    const pick = await askNpcChoice('NURSE JOYCE: How can I help today?', ['HEAL TEAM', 'ASK ABOUT COURSE', 'BYE']);
    if (pick === 1 && UI.npcChatModal) {
      await UI.npcChatModal({ npcKey: 'nurse', speaker: 'NURSE JOYCE', greeting: greet });
      return;
    }
    if (pick !== 0) { await UI.say('NURSE: Of course. We are here whenever you need us.'); return; }
    await UI.fadeOut(250);
    Sfx.heal();
    for (const c of Game.player.party) {
      c.hp = c.maxHp;
      c.status = null;
      c.sleepTurns = 0;
      for (const m of c.moves) m.pp = m.maxPp;
    }
    Game.player.respawn = { map: Game.player.map, x: Game.player.x, y: Game.player.y };
    await wait(500);
    await UI.fadeIn(250);
    await UI.sayLines([
      'NURSE: All done! Your team is in perfect shape.',
      'NURSE: We hope to see you again... though preferably not too soon!',
    ]);
  }

  async function shopFlow() {
    const greet = getStoryGreeting('clerk', 'CLERK OTTO: Welcome to the POKE MART, trainer! Potions for bruises, study tips on the house!');
    await UI.say(greet);
    const pick = await askNpcChoice('CLERK OTTO: What catches your eye?', ['BROWSE SHOP', 'ASK ABOUT COURSE', 'BYE']);
    if (pick === 1 && UI.npcChatModal) {
      await UI.npcChatModal({ npcKey: 'clerk', speaker: 'CLERK OTTO', greeting: greet });
      return;
    }
    if (pick !== 0) { await UI.say('CLERK: Safe roads out there. Mind the tall grass!'); return; }
    await UI.shopScreen();
    await UI.say('CLERK: Safe roads out there. Mind the tall grass!');
  }

  async function openOralStudio(initialMode = 'coach', introText = '') {
    Sfx.select();
    if (introText) await UI.say(introText);
    const summary = (UI.oralCoachScreen) ? await UI.oralCoachScreen(initialMode) : null;
    if (!summary) return;
    const f = Game.player.flags;
    const dur = Number(summary.duration_s || 0);
    const vRuns = Number(summary.verify_runs || 0);
    const pRuns = Number(summary.psa_runs || 0);
    if (dur >= 3 || vRuns > 0 || pRuns > 0) {
      if (dur >= 3) {
        f.oral_sessions = (f.oral_sessions || 0) + 1;
        f.oral_xp = (f.oral_xp || 0) + Number(summary.xp_earned || 0);
      }
      if (vRuns > 0) {
        f.oral_verifications = (f.oral_verifications || 0) + vRuns;
        f.oral_xp = (f.oral_xp || 0) + Number(summary.verify_xp || 0);
      }
      if (pRuns > 0) {
        f.psa_sessions = (f.psa_sessions || 0) + pRuns;
        f.oral_xp = (f.oral_xp || 0) + Number(summary.psa_xp || 0);
      }
      const parts = [];
      if (dur >= 3) {
        parts.push(`Live Delivery: ${dur.toFixed(0)}s | Lv ${summary.level || 1} | +${summary.xp_earned || 0} XP`);
      }
      if (pRuns > 0) {
        parts.push(`Script & Speech Report: ${pRuns} run(s) (+${summary.psa_xp || 0} XP)`);
      }
      if (vRuns > 0) {
        parts.push(`Verifier: ${summary.correct_claims || 0}/${summary.verified_claims || 0} claims OK (+${summary.verify_xp || 0} XP)`);
      }
      await UI.say(`ORAL STUDIO SESSION COMPLETE!\n${parts.join('\n')}`);
    }
  }

  async function openPodcastStudio(initialTab = 'player', introText = '') {
    Sfx.select();
    if (introText) await UI.say(introText);
    const summary = (typeof PodcastStudio !== 'undefined' && PodcastStudio.open)
      ? await PodcastStudio.open(initialTab)
      : null;
    if (!summary) return;
    const f = Game.player.flags;
    const played = Number(summary.turns_played || 0);
    const generated = Number(summary.episodes_generated || 0);
    const asked = Number(summary.questions_asked || 0);
    if (played > 0 || generated > 0 || asked > 0) {
      f.podcast_sessions = (f.podcast_sessions || 0) + 1;
      const notes = [];
      if (generated > 0) notes.push(`Generated ${generated} episode(s)`);
      if (played > 0) notes.push(`Played ${played} turn(s)`);
      if (asked > 0) notes.push(`Asked ${asked} question(s)`);
      await UI.say(`EDUCAST RADIO WRAP-UP!\n${notes.join(' | ')}`);
    }
  }

  async function radioWelcomeScenario() {
    UI.toast('EDUCAST RADIO');
    const st = (typeof AITutor !== 'undefined' && AITutor.getStatus) ? AITutor.getStatus() : null;
    const courseTitle = (st && st.course_title) ? st.course_title : 'Computer Vision & Neural Agents';
    const ella = visibleNpcs().find(n => n.id === 'dj_ella');
    const leo = visibleNpcs().find(n => n.id === 'cohost_leo');

    if (ella) {
      ella.alert = 1;
      Sfx.encounter();
      await wait(500);
      ella.alert = 0;
      ella.facing = 'down';
    }
    if (leo) leo.facing = 'down';
    Game.player.facing = 'up';

    await UI.sayLines([
      "ELLA: Hey there, researcher! Welcome to EDUCAST RADIO — SAUDADE TOWN's live 16-bit broadcast station!",
      "ELLA: I'm ELLA, producer & lead host. Over at the guest booth is my co-host LEO.",
    ]);
    await UI.sayLines([
      `LEO: Yo! Our mixing console is already cued up with "${courseTitle}"!`,
      "ELLA: Every episode orders topics from foundations up, writes a conversational EN/FR/AR script, checks every fact, and voices both hosts live!",
      "ELLA: Even cooler — pause the show anytime to ask us questions by text or voice and get grounded page citations back!",
    ]);

    if (ella) ella.facing = 'down';
    if (leo) leo.facing = 'left';
    Game.player.flags.radio_intro_done = true;

    const pick = await askNpcChoice(
      'ELLA: The ON-AIR light is warm! Ready to jump into the Broadcast Booth?',
      ['TUNE IN / GENERATE PODCAST', 'ASK THE PODCAST', 'EXPLORE STUDIO']
    );
    if (pick === 0) {
      await openPodcastStudio('player');
    } else if (pick === 1) {
      await openPodcastStudio('ask');
    } else {
      await UI.say("ELLA: Make yourself at home! Talk to me, LEO, or the mixing desk anytime you're ready to go on air.");
    }
  }

  async function radioHostFlow() {
    const greet = getStoryGreeting(
      'dj_ella',
      'ELLA: Welcome back to EDUCAST RADIO! Ready to broadcast an AI podcast on your active course?'
    );
    await UI.say(greet);
    const pick = await askNpcChoice(
      'ELLA: What would you like to do on the airwaves?',
      ['BROADCAST BOOTH', 'ASK THE PODCAST', 'REPLAY STUDIO INTRO', 'BYE']
    );
    if (pick === 0) {
      await openPodcastStudio('player');
    } else if (pick === 1) {
      await openPodcastStudio('ask');
    } else if (pick === 2) {
      Game.player.flags.radio_intro_done = false;
      await radioWelcomeScenario();
    } else {
      await UI.say("ELLA: Stay curious — we're always broadcasting live from SAUDADE TOWN!");
    }
  }

  async function radioCohostFlow() {
    const greet = getStoryGreeting(
      'cohost_leo',
      "LEO: Wait — so why do prerequisites go in topological order? Oh!! Now it clicks! Want to test us?"
    );
    await UI.say(greet);
    const pick = await askNpcChoice(
      'LEO: Jump straight into Ask-the-Podcast Q&A or chat with me?',
      ['ASK THE PODCAST', 'CHAT WITH LEO', 'BYE']
    );
    if (pick === 0) {
      await openPodcastStudio('ask');
    } else if (pick === 1 && UI.npcChatModal) {
      await UI.npcChatModal({ npcKey: 'cohost_leo', speaker: 'CO-HOST LEO', greeting: greet });
    } else {
      await UI.say("LEO: Catch you on the next live episode!");
    }
  }

  async function openNotesStudio(initialTab = 'chat', introText = '') {
    Sfx.select();
    if (introText) await UI.say(introText);
    const summary = (typeof NotesStudio !== 'undefined' && NotesStudio.open)
      ? await NotesStudio.open(initialTab)
      : null;
    if (!summary) return;
    const f = Game.player.flags;
    const chats = Number(summary.chats || 0);
    const gens = Number(summary.generated || 0);
    const judged = Number(summary.judged || 0);
    if (chats > 0 || gens > 0 || judged > 0) {
      f.notes_sessions = (f.notes_sessions || 0) + 1;
      const parts = [];
      if (chats > 0) parts.push(`${chats} cited answer(s)`);
      if (gens > 0) parts.push(`${gens} course/revision sheet(s)`);
      if (judged > 0) parts.push(`${judged} judge eval(s)`);
      await UI.say(`NOTES TO KNOWLEDGE SESSION COMPLETE!\n${parts.join(' | ')}`);
    }
  }

  async function libraryWelcomeScenario() {
    UI.toast('LIMERICO STUDY LIBRARY');
    const st = (typeof AITutor !== 'undefined' && AITutor.getStatus) ? AITutor.getStatus() : null;
    const courseTitle = (st && st.course_title) ? st.course_title : 'your active course';
    const clara = visibleNpcs().find(n => n.id === 'librarian_clara');
    const sam = visibleNpcs().find(n => n.id === 'scholar_sam');

    if (clara) {
      clara.alert = 1;
      Sfx.encounter();
      await wait(500);
      clara.alert = 0;
    }
    if (sam) sam.facing = 'down';
    Game.player.facing = 'up';

    await UI.sayLines([
      "CLARA: Welcome to the LIMERICO STUDY LIBRARY! I'm CLARA, the head archivist (yes — Ranch Leader CLARA's twin sister at the desk!).",
      `CLARA: I've already linked your "${courseTitle}" materials into our smart study catalog!`,
    ]);
    await UI.sayLines([
      "SAM: Hey! Upload handwritten lecture photos or PDFs of your notes — we align them semantically to every chapter of the course!",
      "CLARA: Ask anything in French or English with verified [file, p. X] citations, build a structured chapter course, or compare your notes vs the course (Noted / Partial / Missing) with an independent quality check!",
    ]);

    if (sam) sam.facing = 'left';
    Game.player.flags.library_intro_done = true;

    const pick = await askNpcChoice(
      'CLARA: Which study bench would you like to open first?',
      ['OPEN STUDY NOTEBOOK (CHAT)', 'REVISION SHEET (NOTES VS COURSE)', 'EXPLORE LIBRARY']
    );
    if (pick === 0) {
      await openNotesStudio('chat');
    } else if (pick === 1) {
      await openNotesStudio('revision');
    } else {
      await UI.say("CLARA: Step up to our counter or talk to SAM anytime — and you can also open your own bookshelf back in YOUR BEDROOM!");
    }
  }

  async function librarianFlow() {
    const greet = getStoryGreeting(
      'librarian_clara',
      'CLARA: Welcome to the LIMERICO STUDY LIBRARY! Ready to turn your lecture notes into verified knowledge?'
    );
    await UI.say(greet);
    const pick = await askNpcChoice(
      'CLARA: What would you like to open?',
      ['STUDY CHAT & SOURCES', 'STRUCTURED COURSE', 'REVISION SHEET (NOTES VS COURSE)', 'REPLAY INTRO', 'BYE']
    );
    if (pick === 0) await openNotesStudio('chat');
    else if (pick === 1) await openNotesStudio('course');
    else if (pick === 2) await openNotesStudio('revision');
    else if (pick === 3) {
      Game.player.flags.library_intro_done = false;
      await libraryWelcomeScenario();
    } else {
      await UI.say('CLARA: Study smart — cite every fact and verify every claim!');
    }
  }

  async function libraryStudentFlow() {
    const greet = getStoryGreeting(
      'scholar_sam',
      'SAM: Comparing my handwritten pages against the PDF caught three formulas I completely missed! Wanna try?'
    );
    await UI.say(greet);
    const pick = await askNpcChoice(
      'SAM: Check my Revision Sheet or chat about the active course?',
      ['OPEN REVISION SHEET', 'CHAT WITH SAM', 'BYE']
    );
    if (pick === 0) await openNotesStudio('revision');
    else if (pick === 1 && UI.npcChatModal) {
      await UI.npcChatModal({ npcKey: 'scholar_sam', speaker: 'SCHOLAR SAM', greeting: greet });
    } else {
      await UI.say('SAM: Good luck mastering every badge in LIMERICO!');
    }
  }

  async function profFlow() {
    const f = Game.player.flags;
    const hickoryGreet = getStoryGreeting('prof_ada', 'HICKORY: Ah, welcome! I am Professor HICKORY of the Solar Research Lab.');
    if (!f.starter) {
      await UI.sayLines([
        hickoryGreet,
        'HICKORY: Step up to the blue table and choose your research partner: TAMATOO, FLARET, or CUBBLE!',
      ]);
      if (UI.npcChatModal) {
        const askNow = await askNpcChoice('HICKORY: Ready to pick a starter, or want to test/ask about the course?', ['PICK STARTER', 'ASK HICKORY', 'ORAL VERIFIER']);
        if (askNow === 1) {
          await UI.npcChatModal({
            npcKey: 'prof_ada',
            speaker: 'PROF. HICKORY',
            greeting: hickoryGreet,
          });
        } else if (askNow === 2) {
          await openOralStudio('verify', "HICKORY: Let's verify your spoken explanation against the slides!");
        }
      }
    } else {
      const partnerName = creatureName(Game.player.party[0]);
      let profLines = null;
      if (typeof AITutor !== 'undefined' && AITutor.isOnline() && AITutor.getNpcDialogue) {
        const dlg = await AITutor.getNpcDialogue('prof_ada', partnerName);
        if (dlg && Array.isArray(dlg.lines) && dlg.lines.length) {
          profLines = dlg.lines;
        }
      }
      if (profLines) {
        await UI.sayLines(profLines);
      } else {
        await UI.say(getStoryGreeting('prof_ada', `HICKORY: How is ${partnerName}? Looking sharp! Ask me anything about this course!`));
      }
      if (UI.npcChatModal) {
        const pick = await askNpcChoice('HICKORY: How can I help with your research?', ['ASK HICKORY', 'DIAGRAM LAB', 'ORAL VERIFIER', 'BYE']);
        if (pick === 0) {
          await UI.npcChatModal({
            npcKey: 'prof_ada',
            speaker: 'PROF. HICKORY',
            greeting: (profLines && profLines[0]) || getStoryGreeting('prof_ada', 'HICKORY: Fire away with any course question!'),
          });
        } else if (pick === 1 && UI.dinoDiagramScreen) {
          await UI.dinoDiagramScreen();
        } else if (pick === 2) {
          await openOralStudio('verify', "HICKORY: Explain any slides aloud — we will verify your claims page by page!");
        }
      }
    }
  }

  async function pedestal(tx, ty) {
    if (Game.player.flags.starter) {
      const pFlags = Game.player.flags;
      const leftCol = pFlags.starter_id === 'bulbasaur' ? 7 : (pFlags.starter_id === 'charmander' ? 5 : 6);
      if (tx === leftCol) {
        await UI.say("HICKORY: That research companion is reserved for our next Drapalla researcher.");
      } else {
        await UI.say('The incubator spot is empty.');
      }
      return;
    }
    const id = await UI.starterChoice();
    if (!id) return; // backed out — the table stays available
    const ok = await UI.yesNo(`Initialize research partner ${SPECIES[id].name}?`);
    if (!ok) return;
    const starter = makeCreature(id, 5);
    Game.player.party.push(starter);
    Game.player.flags.starter = true;
    Game.player.flags.starter_id = id;
    Sfx.caught();
    await UI.say(`You partnered with ${SPECIES[id].name}!`);
    await UI.sayLines([
      'HICKORY: A magnificent choice! Your learning philosophies align well.',
      'HICKORY: Take these 5 POKE BALLS for field study. You can record and capture wild creatures once they are weakened in battle.',
    ]);
    Game.player.bag.pokeball = (Game.player.bag.pokeball || 0) + 5;
    UI.toast('Got 5 Poke Balls!');

    // The rival grabs the counter-pick and challenges immediately with course-aware LLM humor!
    const rivalId = RIVAL_COUNTER[id];
    const rexGreet = getStoryGreeting(
      'tr_rex',
      `RONAN: Done analyzing? Then I'll choose ${SPECIES[rivalId].name}! Let's run a diagnostic battle right here!`
    );
    await UI.sayLines([
      rexGreet,
      `RONAN: I picked ${SPECIES[rivalId].name} as your counter-pick. Let's test your course knowledge right now!`,
    ]);
    const tr = {
      flag: 'tr_rex', name: 'Rival RONAN',
      party: [[rivalId, 5]], prize: 175,
    };
    const result = await Battle.start({ trainer: tr });
    Game.player.flags.rex_gone = true;
    if (result === 'win') {
      Game.player.flags.tr_rex = true;
      await UI.sayLines([
        'RONAN: ...Tsk! An unexpected variance in my calculations. You got lucky with your tactical tempo!',
        'RONAN: Enjoy your beginner\'s advantage. Next time I\'ll have optimized my team\'s parameters. Count on it!',
      ]);
      await UI.say('RONAN, NYA, and SEREN dashed out toward Route 1!');
      await UI.sayLines([
        'HICKORY: Remarkable composure in your first trial! Ronan\'s competitive drive will keep you sharp — while NYA and SEREN are waiting ahead on ROUTE 1 and in LIMERICO TOWN.',
        'HICKORY: Test our Diagram Lab Consoles along the north wall, verify your voice on the left Wave Monitor, or head east out of SAUDADE TOWN to ROUTE 1 toward LIMERICO GYM!',
      ]);
    } else if (result === 'lose') {
      await blackout();
      await UI.sayLines([
        'You hear RONAN analyzing his victory data outside the lab.',
        'No matter. Review your battle data, ask Prof. HICKORY questions, and formulate a new strategy.',
      ]);
    }
  }

  // ---------------- trainers ----------------
  async function trainerFlow(npc) {
    const tr = npc.trainer;
    const trGreet = getStoryGreeting(tr.flag, (tr.intro && tr.intro[0]) || `${tr.name}: Ready to test your knowledge?`);
    if (Game.player.flags[tr.flag]) {
      await UI.say(trGreet);
      if (UI.npcChatModal) {
        const pick = await askNpcChoice(`${tr.name}: Want to discuss the course?`, ['ASK ABOUT COURSE', 'BYE']);
        if (pick === 0) {
          await UI.npcChatModal({ npcKey: tr.flag, speaker: tr.name.toUpperCase(), greeting: trGreet });
        }
      }
      return;
    }
    await UI.say(trGreet);
    if (UI.npcChatModal) {
      const pick = await askNpcChoice(`${tr.name}: What's your move?`, ['BATTLE!', 'ASK ABOUT COURSE', 'NOT YET']);
      if (pick === 1) {
        await UI.npcChatModal({ npcKey: tr.flag, speaker: tr.name.toUpperCase(), greeting: trGreet });
        const ready = await UI.yesNo(`${tr.name}: Got the info you needed? Ready to battle now?`);
        if (!ready) return;
      } else if (pick === 2 || pick < 0) {
        return;
      }
    }
    const result = await Battle.start({ trainer: tr });
    if (result === 'win') {
      Game.player.flags[tr.flag] = true;
      await UI.say(`${tr.name}: ${tr.loseText}`);
      if (tr.badge && !Game.player.badges.includes(tr.badge)) {
        Game.player.badges.push(tr.badge);
        Sfx.badge();
        await UI.say(`You received the ${tr.badge} from ${tr.name}!`);
        await UI.say(`The ${tr.badge} proves your mastery of Computer Vision & OCR pipelines!`);
      }
      await UI.sayLines(tr.after);
    } else if (result === 'lose') {
      await blackout();
    }
  }

  async function trainerApproach(npc) {
    npc.alert = 1;
    Sfx.encounter();
    await wait(700);
    npc.alert = 0;
    // walk along the line of sight until adjacent to the player
    const p = Game.player;
    while (Math.abs(npc.x - p.x) + Math.abs(npc.y - p.y) > 1) {
      await stepNpc(npc, npc.facing);
    }
    p.facing = OPPOSITE[npc.facing];
    await trainerFlow(npc);
  }

  async function stepNpc(npc, dir) {
    const [dx, dy] = DELTA[dir];
    npc.ox = 0; npc.oy = 0;
    for (let k = 1; k <= 8; k++) {
      npc.ox = dx * 2 * k; npc.oy = dy * 2 * k;
      await wait(20);
    }
    npc.x += dx; npc.y += dy;
    npc.ox = 0; npc.oy = 0;
  }

  // ---------------- battles from the overworld ----------------
  async function startWildEncounter(enc) {
    const total = enc.table.reduce((s, [, w]) => s + w, 0);
    let roll = randInt(1, total);
    let speciesId = enc.table[0][0];
    for (const [id, w] of enc.table) {
      roll -= w;
      if (roll <= 0) { speciesId = id; break; }
    }
    const level = randInt(enc.levels[0], enc.levels[1]);
    const result = await Battle.start({ wild: makeCreature(speciesId, level) });
    if (result === 'lose') await blackout();
  }

  async function blackout() {
    await UI.say('You have no team members left that can fight!');
    Game.player.money = Math.floor(Game.player.money / 2);
    await UI.say('You blacked out!');
    await UI.fadeOut(600);
    for (const c of Game.player.party) {
      c.hp = c.maxHp; c.status = null; c.sleepTurns = 0;
      for (const m of c.moves) m.pp = m.maxPp;
    }
    const r = Game.player.respawn;
    Game.player.map = r.map; Game.player.x = r.x; Game.player.y = r.y;
    Game.player.facing = 'down';
    Sfx.playMapBgm(Game.player.map);
    await wait(400);
    await UI.fadeIn(400);
    if (UI.showLocationBanner && MAPS[Game.player.map]) UI.showLocationBanner(MAPS[Game.player.map].name);
    await UI.say('You hurried somewhere safe, shielding your exhausted team...');
  }

  // ---------------- start menu ----------------
  async function startMenu() {
    Sfx.menuOpen();
    while (true) {
      const OPTIONS = ['JOURNAL', 'DIAGRAM LAB', 'ORAL STUDIO', 'NEW COURSE', 'PARTY', 'BAG', 'REGION MAP', 'TRAINER CARD', 'SAVE', 'EXIT'];
      const choice = await UI.choose(OPTIONS, {
        style: { right: '12px', top: '12px' },
      });
      const label = OPTIONS[choice];
      if (choice === -1 || label === 'EXIT') return;
      if (label === 'ORAL STUDIO') {
        await openOralStudio('coach');
        continue;
      }
      if (label === 'REGION MAP' && UI.regionMapScreen) {
        const dest = await UI.regionMapScreen({ current: Game.player.map });
        if (dest && MAPS[dest.map]) {
          if (dest.map === 'route1' || dest.map === 'stonegate') {
            if (!Game.player.flags.starter) {
              await UI.say("Prof. HICKORY's voice crackles over your PokeGear: 'Not without a partner! Come to the Solar Lab first.'");
              continue;
            }
          }
          Sfx.door();
          await UI.fadeOut(260);
          Game.player.map = dest.map;
          Game.player.x = dest.x;
          Game.player.y = dest.y;
          Game.player.facing = dest.facing || 'down';
          Sfx.playMapBgm(dest.map);
          await UI.fadeIn(260);
          if (UI.showLocationBanner) UI.showLocationBanner(MAPS[dest.map].name);
          else UI.toast(MAPS[dest.map].name);
          return;
        }
        continue;
      }
      if (label === 'TRAINER CARD' && UI.trainerCardScreen) { await UI.trainerCardScreen(); continue; }
      const pick = ['JOURNAL', 'DIAGRAM LAB', 'NEW COURSE', 'PARTY', 'BAG', 'SAVE'].indexOf(label);
      if (pick === 0) await UI.questScreen(0);
      if (pick === 1) await UI.dinoDiagramScreen();
      if (pick === 2) await UI.questScreen(2);
      if (pick === 3) await partyManage();
      if (pick === 4) await overworldBag();
      if (pick === 5) {
        const s = await UI.choose(['SAVE TO BROWSER', 'GET SAVE CODE', 'CANCEL'], {
          style: { right: '12px', top: '12px' },
        });
        if (s === 0) {
          UI.toast(SaveSys.toLocal() ? 'Game saved!' : 'Save failed!');
          Sfx.saveChime();
        } else if (s === 1) {
          SaveSys.toLocal();
          await UI.saveModal(SaveSys.exportCode());
        }
      }
    }
  }

  async function partyManage() {
    while (true) {
      const i = await UI.partyScreen({ title: 'PARTY' });
      if (i === -1) return;
      if (Game.player.party.length < 2) { UI.toast('Nothing to swap with yet!'); continue; }
      const j = await UI.partyScreen({ title: 'Swap with which team member?' });
      if (j === -1 || j === i) continue;
      const party = Game.player.party;
      [party[i], party[j]] = [party[j], party[i]];
      Sfx.select();
    }
  }

  async function overworldBag() {
    while (true) {
      const id = await UI.bagScreen({});
      if (!id) return;
      if (ITEMS[id].kind === 'orb') { await UI.say('Best saved for battle!'); continue; }
      const t = await UI.partyScreen({ title: 'Use on which team member?' });
      if (t === -1) continue;
      const c = Game.player.party[t];
      const it = ITEMS[id];
      if (it.kind === 'heal') {
        if (c.hp <= 0 || c.hp >= c.maxHp) { await UI.say("It won't have any effect."); continue; }
        const from = c.hp;
        c.hp = Math.min(c.maxHp, c.hp + it.amount);
        Game.player.bag[id]--;
        Sfx.heal();
        await UI.say(`${creatureName(c)} recovered ${c.hp - from} HP!`);
      } else {
        const works = c.hp > 0 && c.status && (it.cures.includes('ALL') || it.cures.includes(c.status));
        if (!works) { await UI.say("It won't have any effect."); continue; }
        const txt = STATUS_INFO[c.status].text;
        c.status = null; c.sleepTurns = 0;
        Game.player.bag[id]--;
        Sfx.heal();
        await UI.say(`${creatureName(c)} is no longer ${txt}!`);
      }
    }
  }

  // ---------------- drawing ----------------
  const PIX_FONT_3X5 = {
    R: ['110', '101', '110', '101', '101'],
    A: ['010', '101', '111', '101', '101'],
    D: ['110', '101', '101', '101', '110'],
    I: ['111', '010', '010', '010', '111'],
    O: ['111', '101', '101', '101', '111'],
    N: ['101', '111', '111', '111', '101'],
    S: ['011', '100', '010', '001', '110'],
    T: ['111', '010', '010', '010', '010'],
    U: ['101', '101', '101', '101', '111'],
    Y: ['101', '101', '010', '010', '010'],
    L: ['100', '100', '100', '100', '111'],
    B: ['110', '101', '110', '101', '110'],
    K: ['101', '101', '110', '101', '101'],
    E: ['111', '100', '110', '100', '111'],
    ' ': ['000', '000', '000', '000', '000'],
  };

  function drawPixelText3x5(ctx, str, x0, y0, color, px = 1) {
    ctx.fillStyle = color;
    let cx = x0;
    for (const ch of str) {
      const g = PIX_FONT_3X5[ch] || PIX_FONT_3X5[' '];
      for (let r = 0; r < 5; r++) {
        for (let c = 0; c < 3; c++) {
          if (g[r][c] === '1') ctx.fillRect(cx + c * px, y0 + r * px, px, px);
        }
      }
      cx += 4 * px;
    }
  }

  function drawRadioHouseExterior(ctx, camX, camY) {
    const snap = v => Math.round(v * 2) / 2;
    const gx = snap(4.6 * TILE - camX);
    const gy = snap(10.5 * TILE - camY);
    // Cover baked fence/flower garden patch on hometown.png under (5..9, 10..13)
    ctx.fillStyle = '#bdeed5';
    ctx.fillRect(gx, gy, 88, 56);
    ctx.fillStyle = '#a0dab8';
    ctx.fillRect(gx + 6, gy + 50, 76, 4);

    const bx = snap(5 * TILE - camX);
    const by = snap(10 * TILE - camY);
    const pulse = Math.floor(performance.now() / 420) % 2 === 0;

    // Broadcast antenna mast + pulsing radio wave arcs (top-right roof corner)
    ctx.fillStyle = '#203048';
    ctx.fillRect(bx + 68, by - 9, 2, 13);
    ctx.fillStyle = '#8aa8cc';
    ctx.fillRect(bx + 65, by - 5, 8, 1);
    ctx.fillStyle = pulse ? '#ff3848' : '#8a1c28';
    ctx.fillRect(bx + 67, by - 11, 4, 3);
    ctx.fillStyle = pulse ? '#ffd0d8' : '#d05868';
    ctx.fillRect(bx + 68, by - 10, 2, 1);
    ctx.fillStyle = pulse ? '#58e8ff' : '#3098c0';
    ctx.fillRect(bx + 62, by - 10, 1, 3);
    ctx.fillRect(bx + 60, by - 11, 1, 5);
    ctx.fillRect(bx + 75, by - 10, 1, 3);
    ctx.fillRect(bx + 77, by - 11, 1, 5);

    // Pitched indigo-teal broadcast roof + amber fascia
    ctx.fillStyle = '#101d32';
    ctx.fillRect(bx - 1, by + 2, 82, 28);
    ctx.fillStyle = '#234470';
    ctx.fillRect(bx, by + 3, 80, 25);
    ctx.fillStyle = '#335d94';
    ctx.fillRect(bx + 2, by + 4, 76, 8);
    for (let sx = 6; sx < 76; sx += 8) {
      ctx.fillStyle = '#1b3559';
      ctx.fillRect(bx + sx, by + 4, 1, 22);
    }
    ctx.fillStyle = '#f0a830';
    ctx.fillRect(bx - 1, by + 27, 82, 3);

    // Rooftop "RADIO" marquee board (centered cleanly)
    ctx.fillStyle = '#101828';
    ctx.fillRect(bx + 17, by + 7, 46, 16);
    ctx.fillStyle = '#f8c840';
    ctx.fillRect(bx + 18, by + 8, 44, 14);
    ctx.fillStyle = '#18243c';
    ctx.fillRect(bx + 19, by + 9, 42, 12);
    drawPixelText3x5(ctx, 'RADIO', bx + 21, by + 10, pulse ? '#fff4b0' : '#f8d060', 2);

    // Studio walls & stone plinth
    ctx.fillStyle = '#182234';
    ctx.fillRect(bx + 1, by + 30, 78, 34);
    ctx.fillStyle = '#e8eef8';
    ctx.fillRect(bx + 2, by + 30, 76, 28);
    ctx.fillStyle = '#c8d6ea';
    for (let wy = by + 35; wy < by + 57; wy += 6) {
      ctx.fillRect(bx + 2, wy, 76, 1);
    }
    ctx.fillStyle = '#6e82a2';
    ctx.fillRect(bx + 2, by + 58, 76, 5);

    // Glowing studio windows (left & right)
    for (const wx of [bx + 7, bx + 53]) {
      ctx.fillStyle = '#1c2a42';
      ctx.fillRect(wx, by + 36, 19, 13);
      ctx.fillStyle = pulse ? '#78e4ff' : '#58c4e8';
      ctx.fillRect(wx + 2, by + 38, 7, 9);
      ctx.fillStyle = '#b8f4ff';
      ctx.fillRect(wx + 3, by + 39, 3, 3);
      ctx.fillStyle = pulse ? '#ffe088' : '#e8be60';
      ctx.fillRect(wx + 10, by + 38, 7, 9);
      ctx.fillStyle = '#fff4c8';
      ctx.fillRect(wx + 11, by + 39, 3, 3);
    }

    // Center entrance door on tile (7, 13) -> bx + 32..48
    ctx.fillStyle = '#1a2030';
    ctx.fillRect(bx + 32, by + 44, 16, 20);
    ctx.fillStyle = '#a85828';
    ctx.fillRect(bx + 34, by + 46, 12, 18);
    ctx.fillStyle = '#cc7638';
    ctx.fillRect(bx + 35, by + 47, 10, 16);
    ctx.fillStyle = '#68d8ff';
    ctx.fillRect(bx + 36, by + 49, 8, 5);
    ctx.fillStyle = '#f8d048';
    ctx.fillRect(bx + 43, by + 56, 2, 2);

    // Distinct blue/amber "RADIO" signpost emblem on (5, 14)
    const sgx = snap(5 * TILE - camX);
    const sgy = snap(14 * TILE - camY);
    ctx.fillStyle = '#503418';
    ctx.fillRect(sgx + 7, sgy + 10, 2, 5);
    ctx.fillStyle = '#162848';
    ctx.fillRect(sgx + 1, sgy + 2, 14, 9);
    ctx.fillStyle = '#f8c840';
    ctx.fillRect(sgx + 2, sgy + 3, 12, 7);
    ctx.fillStyle = '#204078';
    ctx.fillRect(sgx + 3, sgy + 4, 10, 5);
    ctx.fillStyle = pulse ? '#fff4b0' : '#78e8ff';
    ctx.fillRect(sgx + 4, sgy + 6, 8, 1);
  }

  function drawRadioStudioInterior(ctx, camX, camY) {
    const snap = v => Math.round(v * 2) / 2;
    const pulse = Math.floor(performance.now() / 420) % 2 === 0;
    const eqTick = Math.floor(performance.now() / 160);

    // Broadcast carpet runner covering center floor tiles (5..7, 4..7)
    const cx = snap(5 * TILE - camX);
    const cy = snap(4 * TILE - camY);
    ctx.fillStyle = '#682038';
    ctx.fillRect(cx - 2, cy, 52, 58);
    ctx.fillStyle = '#882c48';
    ctx.fillRect(cx, cy + 2, 48, 54);
    ctx.fillStyle = '#d8a438';
    ctx.fillRect(cx + 2, cy + 4, 44, 1);
    ctx.fillRect(cx + 2, cy + 53, 44, 1);

    // Glowing "ON AIR" studio sign on back wall centered at (5..7, 0)
    const ax = snap(5 * TILE + 8 - camX);
    const ay = snap(0 * TILE + 3 - camY);
    ctx.fillStyle = '#101420';
    ctx.fillRect(ax, ay, 32, 10);
    ctx.fillStyle = pulse ? '#e82838' : '#7c1824';
    ctx.fillRect(ax + 1, ay + 1, 30, 8);
    drawPixelText3x5(ctx, 'ON AIR', ax + 4, ay + 2, '#fff8f0', 1);

    // Animated VU mixer equalizer screens along back counter (x=4..8, y=1)
    const eqColors = ['#58f098', '#58e0ff', '#f8d048', '#ff7088', '#58f098'];
    for (let i = 0; i < 5; i++) {
      const mx = snap((4 + i) * TILE + 2 - camX);
      const my = snap(1 * TILE + 2 - camY);
      ctx.fillStyle = '#141e2e';
      ctx.fillRect(mx, my, 12, 9);
      for (let b = 0; b < 3; b++) {
        const bh = 2 + ((eqTick + i * 2 + b * 3) % 5);
        ctx.fillStyle = eqColors[(i + b) % eqColors.length];
        ctx.fillRect(mx + 2 + b * 3, my + 8 - bh, 2, bh);
      }
    }

    // Twin desktop studio microphones on front broadcast counter (x=5, y=3) & (x=7, y=3)
    for (const tx of [5, 7]) {
      const mx = snap(tx * TILE + 6 - camX);
      const my = snap(3 * TILE - 3 - camY);
      ctx.fillStyle = '#202838';
      ctx.fillRect(mx, my + 6, 4, 2);
      ctx.fillRect(mx + 1, my + 3, 2, 3);
      ctx.fillStyle = '#d8e4f4';
      ctx.fillRect(mx + 1, my, 2, 3);
      ctx.fillStyle = '#40d8ff';
      ctx.fillRect(mx + 1, my + 1, 2, 1);
    }
  }

  function drawStudyLibraryExterior(ctx, camX, camY) {
    const snap = v => Math.round(v * 2) / 2;
    const bx = snap(14 * TILE - camX);
    const by = snap(3 * TILE - camY);
    const pulse = Math.floor(performance.now() / 460) % 2 === 0;

    // Ground shadow
    ctx.fillStyle = 'rgba(0,0,0,0.22)';
    ctx.fillRect(bx + 2, by + 62, 76, 4);

    // Emerald-teal gabled roof (x=14..18, y=3..4 => 80x32)
    ctx.fillStyle = '#0e2824';
    ctx.fillRect(bx, by + 2, 80, 31);
    ctx.fillStyle = '#185c4c';
    ctx.fillRect(bx + 1, by + 3, 78, 28);
    ctx.fillStyle = '#247c66';
    for (let ry = 0; ry < 24; ry += 5) {
      ctx.fillRect(bx + 2, by + 5 + ry, 76, 2);
    }
    ctx.fillStyle = '#123e34';
    ctx.fillRect(bx + 2, by + 30, 76, 3);

    // Golden "STUDY" bookish marquee
    ctx.fillStyle = '#101822';
    ctx.fillRect(bx + 16, by + 9, 48, 12);
    ctx.fillStyle = '#d8a430';
    ctx.fillRect(bx + 17, by + 10, 46, 10);
    ctx.fillStyle = '#142a3a';
    ctx.fillRect(bx + 18, by + 11, 44, 8);
    drawPixelText3x5(ctx, 'STUDY', bx + 30, by + 12, pulse ? '#fff098' : '#78f0b8', 1);

    // Cream/stone walls + emerald trim (y=5..6 => by+32..64)
    ctx.fillStyle = '#1c2430';
    ctx.fillRect(bx + 2, by + 32, 76, 32);
    ctx.fillStyle = '#eef0e4';
    ctx.fillRect(bx + 3, by + 33, 74, 25);
    ctx.fillStyle = '#3c886c';
    ctx.fillRect(bx + 3, by + 33, 74, 3);
    ctx.fillStyle = '#8e9688';
    ctx.fillRect(bx + 3, by + 58, 74, 5);

    // Arched stained-glass library windows (left & right)
    for (const wx of [bx + 7, bx + 53]) {
      ctx.fillStyle = '#243038';
      ctx.fillRect(wx, by + 37, 19, 13);
      ctx.fillStyle = '#48b8d0';
      ctx.fillRect(wx + 2, by + 39, 7, 9);
      ctx.fillStyle = '#f8d060';
      ctx.fillRect(wx + 10, by + 39, 7, 9);
      ctx.fillStyle = '#fff8d4';
      ctx.fillRect(wx + 11, by + 40, 2, 4);
    }

    // Center entrance door at tile (16, 6) -> bx + 32..48
    ctx.fillStyle = '#1c202a';
    ctx.fillRect(bx + 32, by + 44, 16, 20);
    ctx.fillStyle = '#7c4820';
    ctx.fillRect(bx + 34, by + 46, 12, 18);
    ctx.fillStyle = '#a46430';
    ctx.fillRect(bx + 35, by + 47, 10, 16);
    ctx.fillStyle = '#68d898';
    ctx.fillRect(bx + 36, by + 49, 8, 5);
    ctx.fillStyle = '#f8d048';
    ctx.fillRect(bx + 43, by + 56, 2, 2);

    // Emerald & gold signpost at (14, 7)
    const sgx = snap(14 * TILE - camX);
    const sgy = snap(7 * TILE - camY);
    ctx.fillStyle = '#503418';
    ctx.fillRect(sgx + 7, sgy + 10, 2, 5);
    ctx.fillStyle = '#122820';
    ctx.fillRect(sgx + 1, sgy + 2, 14, 9);
    ctx.fillStyle = '#e8b838';
    ctx.fillRect(sgx + 2, sgy + 3, 12, 7);
    ctx.fillStyle = '#1c5844';
    ctx.fillRect(sgx + 3, sgy + 4, 10, 5);
    ctx.fillStyle = pulse ? '#fff8b8' : '#80f4b8';
    ctx.fillRect(sgx + 4, sgy + 6, 8, 1);
  }

  function drawStudyLibraryInterior(ctx, camX, camY) {
    const snap = v => Math.round(v * 2) / 2;
    const pulse = Math.floor(performance.now() / 460) % 2 === 0;

    // Emerald & gold study carpet runner covering center floor tiles (5..7, 4..7)
    const cx = snap(5 * TILE - camX);
    const cy = snap(4 * TILE - camY);
    ctx.fillStyle = '#18543c';
    ctx.fillRect(cx - 2, cy, 52, 58);
    ctx.fillStyle = '#247454';
    ctx.fillRect(cx, cy + 2, 48, 54);
    ctx.fillStyle = '#e8c048';
    ctx.fillRect(cx + 2, cy + 4, 44, 1);
    ctx.fillRect(cx + 2, cy + 53, 44, 1);

    // "NOTES" golden crest on top center wall
    const ax = snap(5 * TILE + 8 - camX);
    const ay = snap(0 * TILE + 3 - camY);
    ctx.fillStyle = '#141820';
    ctx.fillRect(ax, ay, 32, 10);
    ctx.fillStyle = '#1c5c44';
    ctx.fillRect(ax + 1, ay + 1, 30, 8);
    drawPixelText3x5(ctx, 'NOTES', ax + 6, ay + 2, pulse ? '#ffe888' : '#90f8c0', 1);

    // Warm desk lamps on library archive counter (x=4..8, y=3)
    for (const tx of [4, 8]) {
      const lx = snap(tx * TILE + 5 - camX);
      const ly = snap(3 * TILE - 3 - camY);
      ctx.fillStyle = '#382a18';
      ctx.fillRect(lx + 2, ly + 5, 2, 3);
      ctx.fillStyle = pulse ? '#ffe478' : '#e0b848';
      ctx.fillRect(lx, ly + 1, 6, 4);
      ctx.fillStyle = '#fff8c8';
      ctx.fillRect(lx + 1, ly + 2, 4, 2);
    }
  }

  function playerRenderPos() {
    if (escortPlayer) return [escortPlayer.px, escortPlayer.py];
    const p = Game.player;
    let px = p.x * TILE, py = p.y * TILE;
    if (moving) {
      px = (moving.fromX + (p.x - moving.fromX) * moving.t) * TILE;
      py = (moving.fromY + (p.y - moving.fromY) * moving.t) * TILE;
    }
    return [px, py];
  }

  function drawEmoteBubble(ctx, bx, by, kind, nowMs) {
    const x = Math.round(bx * 2) / 2;
    const y = Math.round(by * 2) / 2;
    ctx.fillStyle = '#181424';
    ctx.fillRect(x + 2, y - 1, 12, 12);
    ctx.fillRect(x + 1, y, 14, 10);
    ctx.fillRect(x + 6, y + 11, 3, 2);
    ctx.fillStyle = '#ffffff';
    ctx.fillRect(x + 2, y, 12, 10);
    ctx.fillRect(x + 7, y + 10, 1, 2);
    if (kind === '?') {
      ctx.fillStyle = '#2458d8';
      ctx.fillRect(x + 6, y + 2, 4, 1);
      ctx.fillRect(x + 9, y + 3, 1, 2);
      ctx.fillRect(x + 7, y + 5, 2, 1);
      ctx.fillRect(x + 7, y + 7, 2, 2);
    } else if (kind === '...') {
      const step = Math.floor(nowMs / 220) % 4;
      ctx.fillStyle = '#303448';
      if (step >= 1) ctx.fillRect(x + 4, y + 5, 2, 2);
      if (step >= 2) ctx.fillRect(x + 7, y + 5, 2, 2);
      if (step >= 3) ctx.fillRect(x + 10, y + 5, 2, 2);
    } else {
      ctx.fillStyle = '#d82828';
      ctx.fillRect(x + 7, y + 2, 2, 4);
      ctx.fillRect(x + 7, y + 7, 2, 2);
    }
  }

  function drawItemBall(ctx, bx, by) {
    const ballImg = GameAssets.labBallImg();
    if (ballImg) {
      ctx.drawImage(ballImg, bx, by, 10, 10);
    } else {
      ctx.fillStyle = '#d03028'; ctx.fillRect(bx + 1, by + 1, 8, 4);
      ctx.fillStyle = '#f8f8f8'; ctx.fillRect(bx + 1, by + 5, 8, 4);
      ctx.fillStyle = '#202020'; ctx.fillRect(bx, by + 4, 10, 2);
      ctx.fillRect(bx + 3, by + 3, 4, 4);
      ctx.fillStyle = '#ffffff'; ctx.fillRect(bx + 4, by + 4, 2, 2);
    }
  }

  let hudReady = false;
  let hudEls = null;
  let lastHudState = {};

  function getFacingPrompt() {
    const p = Game.player;
    if (!p) return '';
    const [dx, dy] = DELTA[p.facing] || [0, 1];
    const tx = p.x + dx, ty = p.y + dy;
    let npc = npcAt(tx, ty);
    if (!npc && tileAt(tx, ty) === 'k') npc = npcAt(tx + dx, ty + dy);
    if (npc) return `[Z] Talk to ${npc.name || 'NPC'}`;
    if (p.map === 'moms_room' && !p.flags.moms_room_gift && tx === 8 && ty === 4) return '[Z] Pick up Gift';
    if ((map().signs || {})[`${tx},${ty}`]) return '[Z] Read Sign';
    const ch = tileAt(tx, ty);
    if (ch === '1' || ch === '2' || ch === '3') return '[Z] Choose Partner';
    if (ch === 'H') return '[Z] Diagram Lab';
    if (p.map === 'bedroom' && ch === 'M') return '[Z] Wardrobe Mirror';
    if (p.map === 'bedroom' && ch === 'k') return '[Z] Oral Studio PC';
    if (p.map === 'bedroom' && ch === 'b') return '[Z] Study Desk · Notes Studio';
    if (p.map === 'moms_room' && ch === 'k') return "[Z] Mom's Journal";
    if (p.map === 'radio_studio' && ch === 'k') return '[Z] EduCast Radio';
    if (p.map === 'radio_studio' && ch === 'b') return '[Z] Research Audio';
    if (p.map === 'study_library' && ch === 'b') return '[Z] Notes Studio';
    if (p.map === 'lab' && ch === 'k') return '[Z] Oral Verifier PC';
    if (p.map === 'healstone' && ch === 'k') return '[Z] Heal Party';
    if (p.map === 'shop1' && ch === 'k') return '[Z] Open Mart';
    if (p.map === 'old_gym' && ch === 'k') return '[Z] Oral Arena';
    if (p.map === 'bedroom' && tx === 6 && ty === 2) return '[↑] Go to Hallway';
    return '';
  }

  function getObjectiveText() {
    const p = Game.player;
    if (!p) return '';
    if (!p.flags.starter) return "Visit Prof. Hickory's Lab";
    if (typeof AITutor !== 'undefined' && AITutor.getStatus) {
      const st = AITutor.getStatus() || {};
      const done = Array.isArray(st.consolidated) ? st.consolidated.filter(Boolean).length : 0;
      return `Masteries: ${done}/5`;
    }
    return `Badges: ${(p.badges || []).length}`;
  }

  function updateSoundBtn() {
    if (!hudEls || !hudEls.soundBtn) return;
    const on = (typeof Sfx !== 'undefined' && Sfx.isOn) ? Sfx.isOn() : true;
    const label = on ? 'SFX ON' : 'SFX OFF';
    if (lastHudState.sound !== label) {
      hudEls.soundBtn.textContent = label;
      hudEls.soundBtn.classList.toggle('muted', !on);
      lastHudState.sound = label;
    }
  }

  function initHud() {
    if (hudReady) return;
    const hud = document.getElementById('ow-hud');
    const loc = document.getElementById('ow-hud-loc');
    const goal = document.getElementById('ow-hud-goal');
    const journalBtn = document.getElementById('ow-btn-journal');
    const menuBtn = document.getElementById('ow-btn-menu');
    const soundBtn = document.getElementById('ow-btn-sound');
    const promptBtn = document.getElementById('ow-prompt');
    if (!hud || !promptBtn) return;
    hudEls = { hud, loc, goal, journalBtn, menuBtn, soundBtn, promptBtn };
    if (journalBtn) {
      journalBtn.onclick = async () => {
        if (Game.busy || Game.mode !== 'overworld') return;
        Game.busy = true;
        try { await UI.questScreen(0); } finally { Game.busy = false; Input.clearPressed(); }
      };
    }
    if (menuBtn) {
      menuBtn.onclick = async () => {
        if (Game.busy || Game.mode !== 'overworld') return;
        Game.busy = true;
        try { await startMenu(); } finally { Game.busy = false; Input.clearPressed(); }
      };
    }
    if (soundBtn) {
      soundBtn.onclick = () => {
        if (typeof Sfx !== 'undefined' && Sfx.toggle) Sfx.toggle();
        updateSoundBtn();
      };
    }
    promptBtn.onclick = async () => {
      if (Game.busy || Game.mode !== 'overworld') return;
      Game.busy = true;
      try { await interact(); } finally { Game.busy = false; Input.clearPressed(); }
    };
    window.addEventListener('pokelearn-sound-change', () => updateSoundBtn());
    hudReady = true;
  }

  function hideHud() {
    initHud();
    if (!hudEls) return;
    if (lastHudState.show !== false) {
      hudEls.hud.classList.add('hidden');
      hudEls.promptBtn.classList.add('hidden');
      lastHudState.show = false;
      lastHudState.prompt = '';
    }
  }

  function syncHud() {
    initHud();
    if (!hudEls) return;
    const dlg = document.getElementById('dialog');
    const ml = document.getElementById('menu-layer');
    const dialogVisible = !!(dlg && !dlg.classList.contains('hidden'));
    const menuOpen = !!(ml && ml.children.length > 0);
    const shouldShow = Game.mode === 'overworld' && !!Game.player && !Game.busy && !dialogVisible && !menuOpen;
    if (!shouldShow) {
      hideHud();
      return;
    }
    if (lastHudState.show !== true) {
      hudEls.hud.classList.remove('hidden');
      lastHudState.show = true;
    }
    const locName = (map() && map().name) || 'DRAPALLA';
    if (lastHudState.loc !== locName) {
      hudEls.loc.textContent = locName;
      lastHudState.loc = locName;
    }
    const goalText = getObjectiveText();
    if (lastHudState.goal !== goalText) {
      hudEls.goal.textContent = goalText;
      lastHudState.goal = goalText;
    }
    updateSoundBtn();
    const promptText = getFacingPrompt();
    if (lastHudState.prompt !== promptText) {
      if (promptText) {
        hudEls.promptBtn.textContent = promptText;
        hudEls.promptBtn.classList.remove('hidden');
      } else {
        hudEls.promptBtn.classList.add('hidden');
      }
      lastHudState.prompt = promptText;
    }
  }

  function draw(ctx) {
    const now = performance.now();
    const m = map();
    const w = mapW(), h = mapH();
    const VW = Game.viewW; // logical viewport width adapts to the screen
    const [prx, pry] = playerRenderPos();

    let camX, camY;
    camX = w * TILE <= VW ? -(VW - w * TILE) / 2
      : Math.max(0, Math.min(w * TILE - VW, prx - (VW - TILE) / 2));
    camY = h * TILE <= VIEW_H ? -(VIEW_H - h * TILE) / 2
      : Math.max(0, Math.min(h * TILE - VIEW_H, pry - (VIEW_H - TILE) / 2));
    // snap the camera to whole device pixels (the canvas runs at 2x) —
    // fractional scroll offsets cause visible seams between tile rows
    camX = Math.round(camX * 2) / 2;
    camY = Math.round(camY * 2) / 2;

    ctx.fillStyle = '#101018';
    ctx.fillRect(0, 0, VW, VIEW_H);

    const mapId = Game.player.map;
    const indoor = !m.outdoor;
    const mapBg = GameAssets.mapBackground(mapId);
    if (mapBg && m.tilePx) {
      // Pokémon Void painted map: 32px source tiles land 1:1 on the 2x canvas.
      ctx.drawImage(mapBg, Math.round(-camX * 2) / 2, Math.round(-camY * 2) / 2, w * TILE, h * TILE);
    } else if (mapBg) {
      ctx.drawImage(mapBg, Math.round(-camX), Math.round(-camY));
    }
    if (mapBg) {
      if (mapId === 'lab') {
        const pulse = 0.08 + 0.06 * Math.sin(now / 420);
        ctx.fillStyle = `rgba(88, 224, 255, ${pulse.toFixed(3)})`;
        ctx.fillRect(Math.round((84 - camX) * 2) / 2, Math.round((46 - camY) * 2) / 2, 46, 20);
        const pFlags = Game.player.flags;
        const leftCol = pFlags.starter_id === 'bulbasaur' ? 7 : (pFlags.starter_id === 'charmander' ? 5 : 6);
        const ballXs = { 5: 91.5, 6: 103.5, 7: 115.5 };
        for (let col = 5; col <= 7; col++) {
          if (pFlags.starter && col !== leftCol) continue;
          const bx = Math.round((ballXs[col] - camX) * 2) / 2;
          const by = Math.round((56.5 - camY) * 2) / 2;
          drawItemBall(ctx, bx, by);
        }
      } else if (mapId === 'moms_room' && !Game.player.flags.moms_room_gift) {
        const bx = Math.round((8 * TILE + 3 - camX) * 2) / 2;
        const by = Math.round((4 * TILE + 4 - camY) * 2) / 2;
        drawItemBall(ctx, bx, by);
      } else if (mapId === 'bedroom') {
        const glint = 0.35 + 0.55 * (0.5 + 0.5 * Math.sin(now / 380));
        ctx.save();
        ctx.fillStyle = `rgba(255, 224, 108, ${glint.toFixed(3)})`;
        // Subtle glint above Study Desk (6, 7) and Studio PC (10, 5)
        const spots = [[6 * TILE + 8, 7 * TILE - 3], [10 * TILE + 6, 5 * TILE - 2]];
        for (const [sx, sy] of spots) {
          const gx = Math.round((sx - camX) * 2) / 2;
          const gy = Math.round((sy - camY) * 2) / 2;
          ctx.fillRect(gx, gy - 1, 1, 3);
          ctx.fillRect(gx - 1, gy, 3, 1);
        }
        ctx.restore();
      }
    } else {
      const x0 = Math.floor(Math.max(0, camX) / TILE) - 1;
      const y0 = Math.floor(Math.max(0, camY) / TILE) - 1;
      const xSpan = Math.ceil(VW / TILE) + 3;
      for (let y = Math.max(0, y0); y < Math.min(h, y0 + 14); y++) {
        for (let x = Math.max(0, x0); x < Math.min(w, x0 + xSpan); x++) {
          // building footprints render as grass; the decal image goes on top
          const ch = GameAssets.tileCovered(mapId, x, y) ? '.' : m.rows[y][x];
          const dx = x * TILE - camX, dy = y * TILE - camY;
          if (!GameAssets.drawTile(ctx, ch, dx, dy, indoor)) {
            ctx.drawImage(Sprites.tile(ch), dx, dy);
          }
        }
      }
      GameAssets.drawDecals(ctx, mapId, camX, camY);
    }
    if (mapId === 'hometown' && !m.tilePx) drawRadioHouseExterior(ctx, camX, camY);
    if (mapId === 'radio_studio' && !m.tilePx) drawRadioStudioInterior(ctx, camX, camY);
    if (mapId === 'stonegate' && !m.tilePx) drawStudyLibraryExterior(ctx, camX, camY);
    if (mapId === 'study_library' && !m.tilePx) drawStudyLibraryInterior(ctx, camX, camY);

    // Running shoes dust puffs (drawn cleanly under actors)
    for (const d of dustPuffs) {
      const a = Math.max(0, Math.min(1, d.life / 0.24)) * 0.6;
      ctx.fillStyle = `rgba(235, 220, 188, ${a.toFixed(2)})`;
      const dx = Math.round((d.x - camX) * 2) / 2;
      const dy = Math.round((d.y - camY) * 2) / 2;
      ctx.fillRect(dx - 2, dy - 1, 3, 2);
      ctx.fillRect(dx + 1, dy - 2, 2, 2);
    }

    // entities sorted by y so lower ones draw in front
    const ents = [];
    for (const npc of visibleNpcs()) {
      ents.push({
        y: npc.y * TILE + (npc.oy || 0),
        draw: () => {
          const nx = npc.x * TILE + (npc.ox || 0) - camX;
          const ny = npc.y * TILE + (npc.oy || 0) - camY;
          const stepping = (npc.ox || npc.oy);
          const frame = stepping ? (Math.floor(Math.abs(npc.ox + npc.oy) / 4) % 4) : 0;
          if (!GameAssets.drawActor(ctx, npc.kind, npc.facing, frame, nx, ny)) {
            ctx.drawImage(Sprites.human(npc.kind, npc.facing), nx, ny - 1);
          }
          const emo = npc.emote || (npc.alert ? '!' : null);
          if (emo) drawEmoteBubble(ctx, nx, ny - 16, emo, now);
        },
      });
    }
    for (const ea of escortActors) {
      ents.push({
        y: ea.py,
        draw: () => {
          const ex = ea.px - camX;
          const ey = ea.py - camY;
          if (!GameAssets.drawActor(ctx, ea.kind, ea.facing, ea.frame, ex, ey)) {
            ctx.drawImage(Sprites.human(ea.kind, ea.facing), ex, ey - 1);
          }
        },
      });
    }
    const pMoving = escortPlayer || moving;
    const bob = moving && moving.t > 0.2 && moving.t < 0.7 ? -1 : 0;
    const pFrame = escortPlayer ? escortPlayer.frame : (moving ? (Math.floor(moving.t * 4) % 4) : 0);
    const pKind = pMoving && pMoving.run ? 'player_run' : 'player';
    const pFace = escortPlayer ? escortPlayer.facing : Game.player.facing;
    ents.push({
      y: pry,
      draw: () => {
        if (!GameAssets.drawActor(ctx, pKind, pFace, pFrame, prx - camX, pry - camY)) {
          ctx.drawImage(Sprites.human('player', pFace), prx - camX, pry - camY - 1 + bob);
        }
        if (playerEmote) {
          drawEmoteBubble(ctx, prx - camX, pry - camY - 16, playerEmote, now);
        }
        // tall grass partly covers the player
        if (tileAt(Game.player.x, Game.player.y) === 't' && !moving) {
          const dx = Game.player.x * TILE - camX, dy = Game.player.y * TILE - camY;
          if (mapBg && m.tilePx) {
            // re-draw the lower strip of the painted grass tile over the legs
            ctx.drawImage(mapBg, Game.player.x * 32, Game.player.y * 32 + 18, 32, 14, dx, dy + 9, 16, 7);
            return;
          }
          ctx.save();
          ctx.beginPath();
          ctx.rect(dx, dy + 9, 16, 7);
          ctx.clip();
          if (!GameAssets.drawTile(ctx, 't', dx, dy, indoor)) {
            ctx.drawImage(Sprites.tile('t'), 0, 9, 16, 7, dx, dy + 9, 16, 7);
          }
          ctx.restore();
        }
      },
    });
    ents.sort((a, b) => a.y - b.y);
    for (const e of ents) e.draw();

    // Overhead layer (Archway crossbar, 20 street lamp lanterns/shafts & Radio mast tip) so actors tuck behind!
    const mapOv = GameAssets.mapOverhead ? GameAssets.mapOverhead(mapId) : null;
    if (mapOv && m.tilePx) {
      ctx.drawImage(mapOv, Math.round(-camX * 2) / 2, Math.round(-camY * 2) / 2, w * TILE, h * TILE);
    }

    // Calm EduCast Radio beacons ("ON AIR" roof mast LED in Saudade; warm studio sign & sunbeams inside radio_studio)
    if (mapId === 'hometown') {
      const bx = Math.round((55 * TILE + 6 - camX) * 2) / 2;
      const by = Math.round((10 * TILE + 13.5 - camY) * 2) / 2;
      const glow = 0.25 + 0.35 * (0.5 + 0.5 * Math.sin(now / 520));
      ctx.save();
      ctx.fillStyle = `rgba(255, 110, 82, ${(glow * 0.45).toFixed(3)})`;
      ctx.fillRect(bx - 1.5, by - 1.5, 4.5, 4.5);
      ctx.fillStyle = `rgba(255, 180, 120, ${glow.toFixed(3)})`;
      ctx.fillRect(bx, by, 1.5, 1.5);
      ctx.restore();
    } else if (mapId === 'radio_studio') {
      const glow = 0.07 + 0.05 * Math.sin(now / 620);
      ctx.save();
      ctx.fillStyle = `rgba(255, 208, 108, ${glow.toFixed(3)})`;
      ctx.fillRect(Math.round((7 * TILE - 1 - camX) * 2) / 2, Math.round((1 * TILE + 2 - camY) * 2) / 2, 2 * TILE + 2, 12);
      ctx.restore();
    }

    // Outdoor Pokemon Void golden-hour sunbeams, floating motes & fluttering pixel butterflies
    if (!indoor) {
      const tSec = now / 1000;
      const beamBase = mapId === 'hometown' ? 0.085 : 0.042;
      const pulse = beamBase + Math.sin(tSec * 0.7) * 0.015;
      ctx.save();
      ctx.fillStyle = `rgba(255, 224, 142, ${pulse.toFixed(3)})`;
      for (let i = 0; i < 3; i++) {
        const bx = ((i * 118 + tSec * 4 - camX * 0.25) % (VW + 120)) - 60;
        ctx.beginPath();
        ctx.moveTo(bx, 0);
        ctx.lineTo(bx + 36 + i * 8, 0);
        ctx.lineTo(bx + 92 + i * 8, VIEW_H);
        ctx.lineTo(bx + 52, VIEW_H);
        ctx.closePath();
        ctx.fill();
      }
      // Subtle floating sunlight pollen motes
      ctx.fillStyle = 'rgba(255, 245, 195, 0.45)';
      for (let i = 0; i < 9; i++) {
        const mx = Math.round(((i * 47 + tSec * (5 + (i % 3) * 2) - camX * 0.35 + 400) % (VW + 16)) - 8);
        const my = Math.round(((i * 29 + Math.sin(tSec * 1.1 + i) * 14 - camY * 0.35 + 320) % (VIEW_H + 8)) - 4);
        ctx.fillRect(mx, my, 1, 1);
      }
      // Fluttering 3px pixel butterflies (Saudade / Lab Grounds / Route 1 / Limerico)
      const bfCols = ['#fff29a', '#ffd2e8', '#b8f0ff'];
      for (let i = 0; i < 3; i++) {
        const flap = ((Math.floor(now / 150) + i) % 2) === 0;
        const bx = Math.round(((64 + i * 95 + Math.sin(tSec * 0.65 + i * 2.1) * 28 + tSec * 7 - camX * 0.45 + 600) % (VW + 20)) - 10);
        const by = Math.round(36 + i * 34 + Math.cos(tSec * 1.4 + i) * 10 - (camY * 0.15 % 16));
        ctx.fillStyle = bfCols[i];
        if (flap) {
          ctx.fillRect(bx - 1, by, 1, 2);
          ctx.fillRect(bx + 1, by, 1, 2);
        } else {
          ctx.fillRect(bx, by, 1, 2);
        }
        ctx.fillStyle = '#382a20';
        ctx.fillRect(bx, by + 1, 1, 1);
      }
      ctx.restore();
    }
    syncHud();
  }

  return { update, draw, hideHud };
})();
