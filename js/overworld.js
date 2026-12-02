// ===== Overworld engine =====
const DELTA = { up: [0, -1], down: [0, 1], left: [-1, 0], right: [1, 0] };
const OPPOSITE = { up: 'down', down: 'up', left: 'right', right: 'left' };

// The rival always picks the starter that counters the player's choice.
const RIVAL_COUNTER = { bulbasaur: 'charmander', charmander: 'squirtle', squirtle: 'bulbasaur' };

const Overworld = (() => {
  const TILE = 16, VIEW_W = 240, VIEW_H = 160;
  const STEP_TIME = 0.18;   // seconds per tile
  const FACE_DELAY = 0.07;  // tap-to-turn grace period

  let moving = null;        // { fromX, fromY, t }
  let faceTimer = 0;
  let bumpCooldown = 0;
  let blockedDir = null;    // direction of a gate that just refused us; re-arm on release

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
    if (Game.mode !== 'overworld' || Game.busy) return;
    const p = Game.player;
    if (bumpCooldown > 0) bumpCooldown -= dt;

    if (moving) {
      moving.t += dt / STEP_TIME;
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
    moving = { fromX: p.x, fromY: p.y, t: 0 };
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
  async function doWarp(warp) {
    Sfx.door();
    await UI.fadeOut(280);
    Game.player.map = warp.map;
    Game.player.x = warp.x;
    Game.player.y = warp.y;
    Game.player.facing = warp.facing || 'down';
    // Reaching a healing center makes it the blackout respawn point.
    if ((MAPS[warp.map].npcs || []).some(n => n.special === 'nurse')) {
      Game.player.respawn = { map: warp.map, x: warp.x, y: warp.y };
    }
    await UI.fadeIn(280);
    if (warp.map === 'radio_studio' && !Game.player.flags.radio_intro_done) {
      await radioWelcomeScenario();
    } else if (warp.map === 'study_library' && !Game.player.flags.library_intro_done) {
      await libraryWelcomeScenario();
    }
  }

  async function traverseLink(dir, targetId) {
    const p = Game.player;
    if (targetId === 'route1' && p.map === 'hometown' && !p.flags.starter) {
      await UI.say("Whoa there! Wild computational creatures roam the tall grass out that way.");
      await UI.say('Meet Professor ADA down at the Research Lab first. Her lab is the large brick building at the south end of town.');
      blockedDir = dir; // don't re-trigger until the key is released
      return;
    }
    const target = MAPS[targetId];
    await UI.fadeOut(220);
    p.map = targetId;
    if (dir === 'up') p.y = target.rows.length - 1;
    if (dir === 'down') p.y = 0;
    UI.toast(target.name);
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
    const sign = (map().signs || {})[`${tx},${ty}`];
    if (sign) { await UI.say(sign); return; }
    if (ch === '1' || ch === '2' || ch === '3') { await pedestal(tx, ty); return; }
    if (ch === 'H') {
      await UI.say("ADA'S LAB CONSOLE: Booting Grounding DINO Open-Vocabulary Vision Calibration Terminal...");
      await UI.dinoDiagramScreen();
      return;
    }
    if (Game.player.map === 'bedroom' && ch === 'k' && ty === 1 && (tx === 1 || tx === 2)) {
      await openOralStudio('coach', "PLAYER'S PC: Booting ORAL STUDIO (Presentation Coach & Gemma 4 Verifier)...");
      return;
    }
    if (Game.player.map === 'lab' && ch === 'k' && ty === 1 && (tx === 3 || tx === 4)) {
      await openOralStudio('verify', "ADA'S ORAL VERIFICATION TERMINAL: Booting Gemma 4 E4B Multimodal Explanation Verifier...");
      return;
    }
    if (Game.player.map === 'radio_studio' && ch === 'k') {
      await openPodcastStudio('player', "BROADCAST CONSOLE: Tuning into EDUCAST RADIO 16-Bit Podcast Studio...");
      return;
    }
    if (Game.player.map === 'bedroom' && ch === 'b') {
      await openNotesStudio('chat', "YOUR BOOKSHELF: Opening NOTES TO KNOWLEDGE Study Notebook...");
      return;
    }
    if (Game.player.map === 'study_library' && (ch === 'k' || ch === 'b')) {
      await openNotesStudio('chat', "STUDY ARCHIVE TERMINAL: Opening NOTES TO KNOWLEDGE Studio...");
      return;
    }
    if (Game.player.map === 'bedroom' && ch === 'k' && ty === 4 && (tx === 6 || tx === 7)) {
      await UI.say("RETRO CONSOLE: Ready for study breaks! Use the PC desk in the top-left corner of your room (Z) to open the Oral Studio (Coach + Gemma 4 Verifier).");
      return;
    }
    if (ch === 'k' && Game.player.map === 'lab') {
      const cid = Math.max(0, Math.min(4, (tx - 1) % 5));
      const st = (typeof AITutor !== 'undefined') ? AITutor.getStatus() : null;
      const c = st && st.concepts ? st.concepts[cid] : null;
      if (c && typeof AITutor !== 'undefined') {
        AITutor.playPodcast(c.podcast_audio, c.podcast_hint);
        await UI.say(`RESEARCH AUDIO LOG [C${cid} - ${c.short_title || c.title}]:\n${c.podcast_hint}`);
        AITutor.stopPodcast();
        return;
      }
    }
    if (ch === 'B') { await UI.say('The bed is neatly made. No time for napping — adventure calls!'); return; }
    if (ch === 'b') { await UI.say('Field guides, maps, and research notebooks on learning algorithms.'); return; }
  }

  const NPC_PERSONA_MAP = {
    mom:       { key: 'mom',       speaker: 'MOM' },
    rival_mom: { key: 'rival_mom', speaker: "REX'S MOM" },
    prof:      { key: 'prof_ada',  speaker: 'PROF. ADA' },
    rex:       { key: 'tr_rex',    speaker: 'RIVAL REX' },
    hv1:       { key: 'hv1',       speaker: 'BRAM' },
    hv2:       { key: 'hv2',       speaker: 'LUNA' },
    cal:       { key: 'tr_cal',    speaker: 'SCOUT CAL' },
    mira:      { key: 'tr_mira',   speaker: 'MIRA' },
    sv1:       { key: 'sv1',       speaker: 'GARR' },
    sv2:       { key: 'sv2',       speaker: 'PIPA' },
    nurse1:    { key: 'nurse',     speaker: 'NURSE JOYCE' },
    clerk1:    { key: 'clerk',     speaker: 'CLERK OTTO' },
    rocco:      { key: 'tr_rocco',   speaker: 'ROCCO' },
    mason:      { key: 'tr_mason',   speaker: 'LEADER MASON' },
    dj_ella:    { key: 'dj_ella',    speaker: 'HOST ELLA' },
    cohost_leo: { key: 'cohost_leo', speaker: 'CO-HOST LEO' },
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

  async function parentFlow() {
    const f = Game.player.flags;
    const momGreet = getStoryGreeting('mom', 'MOM: Up already? Today is the day your KnowledgeQuest research begins!');
    if (!f.sent_off) {
      await UI.sayLines([
        momGreet,
        "MOM: I packed a POTION in your bag — go see Prof. ADA at her lab, and ask anyone in town about your course!",
      ]);
      Game.player.bag.potion = (Game.player.bag.potion || 0) + 1;
      UI.toast('Got a Potion!');
      f.sent_off = true;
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
    const ella = npcAt(6, 4);
    const leo = npcAt(9, 4);
    const canWalkOut = !!(ella && (Game.player.x !== ella.x || Game.player.y >= 7));

    if (ella) {
      ella.alert = 1;
      Sfx.encounter();
      await wait(550);
      ella.alert = 0;
      if (canWalkOut) {
        await stepNpc(ella, 'down');
        await stepNpc(ella, 'down');
      }
      ella.facing = 'down';
    }
    Game.player.facing = 'up';

    await UI.sayLines([
      "ELLA: Hey there, researcher! Welcome to EDUCAST RADIO — Willowbrook's live 16-bit broadcast station!",
      "ELLA: I'm ELLA, producer & lead host. Over at the guest desk is my co-host LEO.",
    ]);
    if (leo) leo.facing = 'down';
    await UI.sayLines([
      `LEO: Yo! Our mixing console is already cued up with "${courseTitle}"!`,
      "ELLA: Every episode builds a prerequisite Knowledge Graph DAG, writes a Socratic EN/FR/AR script, checks facts with an NLI Critic, and voices both hosts live!",
      "ELLA: Even cooler — pause the show anytime to ask us questions by text or voice and get grounded page citations back!",
    ]);

    if (ella) {
      if (canWalkOut && ella.y === 6) {
        await stepNpc(ella, 'up');
        await stepNpc(ella, 'up');
      }
      ella.facing = 'down';
    }
    if (leo) leo.facing = 'left';
    Game.player.flags.radio_intro_done = true;

    const pick = await askNpcChoice(
      'ELLA: The ON-AIR light is warm! Ready to jump into the Broadcast Booth?',
      ['TUNE IN / GENERATE PODCAST', 'ASK THE PODCAST (RAG)', 'EXPLORE STUDIO']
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
      await UI.say("ELLA: Stay curious — we're always broadcasting live from Willowbrook!");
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
      ['ASK THE PODCAST (RAG)', 'CHAT WITH LEO', 'BYE']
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
      if (chats > 0) parts.push(`${chats} cited RAG answer(s)`);
      if (gens > 0) parts.push(`${gens} course/revision sheet(s)`);
      if (judged > 0) parts.push(`${judged} judge eval(s)`);
      await UI.say(`NOTES TO KNOWLEDGE SESSION COMPLETE!\n${parts.join(' | ')}`);
    }
  }

  async function libraryWelcomeScenario() {
    UI.toast('STUDY LIBRARY');
    const st = (typeof AITutor !== 'undefined' && AITutor.getStatus) ? AITutor.getStatus() : null;
    const courseTitle = (st && st.course_title) ? st.course_title : 'your active course';
    const clara = npcAt(6, 4);
    const sam = npcAt(9, 5);
    const canWalkOut = !!(clara && (Game.player.x !== clara.x || Game.player.y >= 7));

    if (clara) {
      clara.alert = 1;
      Sfx.encounter();
      await wait(550);
      clara.alert = 0;
      if (canWalkOut) {
        await stepNpc(clara, 'down');
        await stepNpc(clara, 'down');
      }
      clara.facing = 'down';
    }
    Game.player.facing = 'up';

    await UI.sayLines([
      "CLARA: Welcome to the STONEGATE STUDY LIBRARY! I'm CLARA, the head archivist.",
      `CLARA: I've already linked your "${courseTitle}" materials into our hybrid RAG catalog!`,
    ]);
    if (sam) sam.facing = 'down';
    await UI.sayLines([
      "SAM: Hey! Upload handwritten lecture photos or PDFs of your notes — we align them semantically to every chapter of the course!",
      "CLARA: Ask anything in French or English with verified [file, p. X] citations, build a structured chapter course, or compare your notes vs the course (Noted / Partial / Missing) and check them with an independent LLM Judge!",
    ]);

    if (clara) {
      if (canWalkOut && clara.y === 6) {
        await stepNpc(clara, 'up');
        await stepNpc(clara, 'up');
      }
      clara.facing = 'down';
    }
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
      await UI.say("CLARA: Every shelf and archive desk opens Notes to Knowledge — and you can also open your own bookshelf back in YOUR ROOM!");
    }
  }

  async function librarianFlow() {
    const greet = getStoryGreeting(
      'librarian_clara',
      'CLARA: Welcome to the STONEGATE STUDY LIBRARY! Ready to turn your lecture notes into verified knowledge?'
    );
    await UI.say(greet);
    const pick = await askNpcChoice(
      'CLARA: What would you like to open?',
      ['RAG CHAT & SOURCES', 'STRUCTURED COURSE', 'REVISION SHEET (NOTES VS COURSE)', 'REPLAY INTRO', 'BYE']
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
      await UI.say('SAM: Good luck mastering every badge in Stonegate!');
    }
  }

  async function profFlow() {
    const f = Game.player.flags;
    const adaGreet = getStoryGreeting('prof_ada', 'ADA: Ah, welcome! I am Professor ADA of the Willowbrook Research Lab.');
    if (!f.starter) {
      await UI.sayLines([
        adaGreet,
        'ADA: Pick your research partner from those three consoles: BULBASAUR, CHARMANDER, or SQUIRTLE!',
      ]);
      if (UI.npcChatModal) {
        const askNow = await askNpcChoice('ADA: Ready to pick a starter, or want to test/ask about the course?', ['PICK STARTER', 'ASK ADA', 'ORAL VERIFIER']);
        if (askNow === 1) {
          await UI.npcChatModal({
            npcKey: 'prof_ada',
            speaker: 'PROF. ADA',
            greeting: adaGreet,
          });
        } else if (askNow === 2) {
          await openOralStudio('verify', "ADA: Let's verify your spoken explanation against the slides with Gemma 4 E4B!");
        }
      }
    } else {
      const partnerName = creatureName(Game.player.party[0]);
      let adaLines = null;
      if (typeof AITutor !== 'undefined' && AITutor.isOnline() && AITutor.getNpcDialogue) {
        const dlg = await AITutor.getNpcDialogue('prof_ada', partnerName);
        if (dlg && Array.isArray(dlg.lines) && dlg.lines.length) {
          adaLines = dlg.lines;
        }
      }
      if (adaLines) {
        await UI.sayLines(adaLines);
      } else {
        await UI.say(getStoryGreeting('prof_ada', `ADA: How is ${partnerName}? Looking sharp! Ask me anything about this course!`));
      }
      if (UI.npcChatModal) {
        const pick = await askNpcChoice('ADA: How can I help with your research?', ['ASK ADA', 'LAB MONITOR', 'ORAL VERIFIER', 'BYE']);
        if (pick === 0) {
          await UI.npcChatModal({
            npcKey: 'prof_ada',
            speaker: 'PROF. ADA',
            greeting: (adaLines && adaLines[0]) || getStoryGreeting('prof_ada', 'ADA: Fire away with any course question!'),
          });
        } else if (pick === 1 && UI.dinoDiagramScreen) {
          await UI.dinoDiagramScreen();
        } else if (pick === 2) {
          await openOralStudio('verify', "ADA: Explain any slides aloud — Gemma 4 E4B will verify your claims page by page!");
        }
      }
    }
  }

  async function pedestal(tx, ty) {
    if (Game.player.flags.starter) {
      const pFlags = Game.player.flags;
      const leftCol = pFlags.starter_id === 'bulbasaur' ? 10 : (pFlags.starter_id === 'charmander' ? 8 : 9);
      if (tx === leftCol) {
        await UI.say("ADA: That research companion is reserved for the next prospective researcher.");
      } else {
        await UI.say('The console is empty.');
      }
      return;
    }
    const id = await UI.starterChoice();
    if (!id) return; // backed out — the desks stay available
    const ok = await UI.yesNo(`Initialize research partner ${SPECIES[id].name}?`);
    if (!ok) return;
    const starter = makeCreature(id, 5);
    Game.player.party.push(starter);
    Game.player.flags.starter = true;
    Game.player.flags.starter_id = id;
    Sfx.caught();
    await UI.say(`You partnered with ${SPECIES[id].name}!`);
    await UI.sayLines([
      'ADA: A magnificent choice! Your learning philosophies align well.',
      'ADA: Take these 5 POKE BALLS for field study. You can record and capture wild creatures once they are weakened in battle.',
    ]);
    Game.player.bag.pokeball = (Game.player.bag.pokeball || 0) + 5;
    UI.toast('Got 5 Poke Balls!');

    // The rival grabs the counter-pick and challenges immediately with course-aware LLM humor!
    const rivalId = RIVAL_COUNTER[id];
    const rexGreet = getStoryGreeting(
      'tr_rex',
      `REX: Done analyzing? Then I'll choose ${SPECIES[rivalId].name}! Let's run a diagnostic battle right here!`
    );
    await UI.sayLines([
      rexGreet,
      `REX: I picked ${SPECIES[rivalId].name} as your counter-pick. Let's test your course knowledge right now!`,
    ]);
    const tr = {
      flag: 'tr_rex', name: 'Rival REX',
      party: [[rivalId, 5]], prize: 175,
    };
    const result = await Battle.start({ trainer: tr });
    Game.player.flags.rex_gone = true;
    if (result === 'win') {
      Game.player.flags.tr_rex = true;
      await UI.sayLines([
        'REX: ...Tsk! An unexpected variance in my calculations. You got lucky with your tactical tempo!',
        'REX: Enjoy your beginner\'s advantage. Next time I\'ll have optimized my team\'s parameters. Count on it!',
      ]);
      await UI.say('REX dashed out of the lab.');
      await UI.sayLines([
        'ADA: Remarkable composure in your first trial! Rex\'s competitive drive will keep you sharp.',
        'ADA: Talk to anyone in town to ask questions about your course, or head north up FERNWAY TRAIL toward STONEGATE GYM!',
      ]);
    } else if (result === 'lose') {
      await blackout();
      await UI.sayLines([
        'You hear REX analyzing his victory data outside the lab.',
        'No matter. Review your battle data, ask Prof. ADA questions, and formulate a new strategy.',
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
      if (tr.badge && !Game.player.badges.includes('GRANITE BADGE')) {
        Game.player.badges.push('GRANITE BADGE');
        Sfx.badge();
        await UI.say('You received the GRANITE BADGE from MASON!');
        await UI.say('The GRANITE BADGE proves you can move what refuses to be moved.');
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
    await wait(400);
    await UI.fadeIn(400);
    await UI.say('You hurried somewhere safe, shielding your exhausted team...');
  }

  // ---------------- start menu ----------------
  async function startMenu() {
    Sfx.select();
    while (true) {
      const pick = await UI.choose(['JOURNAL', 'DINO LAB', 'NEW COURSE', 'PARTY', 'BAG', 'BADGES', 'SAVE', 'EXIT'], {
        style: { right: '12px', top: '12px' },
      });
      if (pick === -1 || pick === 7) return;
      if (pick === 0) await UI.questScreen(0);
      if (pick === 1) await UI.dinoDiagramScreen();
      if (pick === 2) await UI.questScreen(2);
      if (pick === 3) await partyManage();
      if (pick === 4) await overworldBag();
      if (pick === 5) {
        const b = Game.player.badges;
        await UI.say(b.length ? `BADGES: ${b.join(', ')}` : 'You have no badges yet. The STONEGATE gym awaits!');
      }
      if (pick === 6) {
        const s = await UI.choose(['SAVE TO BROWSER', 'GET SAVE CODE', 'CANCEL'], {
          style: { right: '12px', top: '12px' },
        });
        if (s === 0) {
          UI.toast(SaveSys.toLocal() ? 'Game saved!' : 'Save failed!');
          Sfx.heal();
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
    const p = Game.player;
    let px = p.x * TILE, py = p.y * TILE;
    if (moving) {
      px = (moving.fromX + (p.x - moving.fromX) * moving.t) * TILE;
      py = (moving.fromY + (p.y - moving.fromY) * moving.t) * TILE;
    }
    return [px, py];
  }

  function draw(ctx) {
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
    if (mapBg) {
      ctx.drawImage(mapBg, Math.round(-camX), Math.round(-camY));
      if (mapId === 'lab') {
        const ballImg = GameAssets.labBallImg();
        const pFlags = Game.player.flags;
        const leftCol = pFlags.starter_id === 'bulbasaur' ? 10 : (pFlags.starter_id === 'charmander' ? 8 : 9);
        for (let col = 8; col <= 10; col++) {
          if (pFlags.starter && col !== leftCol) continue;
          const bx = col * TILE - camX;
          const by = 4 * TILE + 2 - camY;
          if (ballImg) {
            ctx.drawImage(ballImg, Math.round(bx), Math.round(by));
          } else {
            ctx.fillStyle = '#d03028'; ctx.fillRect(Math.round(bx) + 4, Math.round(by) + 4, 8, 4);
            ctx.fillStyle = '#f8f8f8'; ctx.fillRect(Math.round(bx) + 4, Math.round(by) + 8, 8, 4);
            ctx.fillStyle = '#202020'; ctx.fillRect(Math.round(bx) + 3, Math.round(by) + 7, 10, 2);
            ctx.fillRect(Math.round(bx) + 6, Math.round(by) + 6, 4, 4);
            ctx.fillStyle = '#ffffff'; ctx.fillRect(Math.round(bx) + 7, Math.round(by) + 7, 2, 2);
          }
        }
        // Subtle animated violet/cyan power glint on Ada's Lab Oral Verifier PC at tile (3, 1)
        const labPulse = Math.floor(performance.now() / 420) % 2 === 0;
        const lgx = Math.round((3 * TILE + 2 - camX) * 2) / 2;
        const lgy = Math.round((1 * TILE + 4 - camY) * 2) / 2;
        ctx.fillStyle = labPulse ? '#c894ff' : '#58d8ff';
        ctx.fillRect(lgx, lgy, 4, 2);
        ctx.fillStyle = labPulse ? '#f0dcff' : '#c0f4ff';
        ctx.fillRect(lgx + 1, lgy, 2, 1);
      }
      if (mapId === 'bedroom') {
        // Subtle animated power glint on the bedroom PC monitor at tile (1, 1)
        const pulse = Math.floor(performance.now() / 420) % 2 === 0;
        const gx = Math.round((1 * TILE + 5 - camX) * 2) / 2;
        const gy = Math.round((1 * TILE + 1 - camY) * 2) / 2;
        ctx.fillStyle = pulse ? '#58e8ff' : '#2890c8';
        ctx.fillRect(gx, gy, 4, 2);
        ctx.fillStyle = pulse ? '#d8ffff' : '#68c8e8';
        ctx.fillRect(gx + 1, gy, 2, 1);

        // Golden study glint on the bedroom bookshelf at tile (4, 1) for Notes to Knowledge
        const bx = Math.round((4 * TILE + 4 - camX) * 2) / 2;
        const by = Math.round((1 * TILE + 2 - camY) * 2) / 2;
        ctx.fillStyle = pulse ? '#ffe260' : '#40d890';
        ctx.fillRect(bx, by, 5, 2);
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
    if (mapId === 'hometown') drawRadioHouseExterior(ctx, camX, camY);
    if (mapId === 'radio_studio') drawRadioStudioInterior(ctx, camX, camY);
    if (mapId === 'stonegate') drawStudyLibraryExterior(ctx, camX, camY);
    if (mapId === 'study_library') drawStudyLibraryInterior(ctx, camX, camY);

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
          if (npc.alert) {
            ctx.fillStyle = '#fff';
            ctx.fillRect(nx + 4, ny - 17, 8, 10);
            ctx.fillStyle = '#d03028';
            ctx.fillRect(nx + 7, ny - 15, 2, 4);
            ctx.fillRect(nx + 7, ny - 10, 2, 2);
          }
        },
      });
    }
    const bob = moving && moving.t > 0.2 && moving.t < 0.7 ? -1 : 0;
    const pFrame = moving ? (Math.floor(moving.t * 4) % 4) : 0;
    ents.push({
      y: pry,
      draw: () => {
        if (!GameAssets.drawActor(ctx, 'player', Game.player.facing, pFrame, prx - camX, pry - camY)) {
          ctx.drawImage(Sprites.human('player', Game.player.facing), prx - camX, pry - camY - 1 + bob);
        }
        // tall grass partly covers the player
        if (tileAt(Game.player.x, Game.player.y) === 't' && !moving) {
          const dx = Game.player.x * TILE - camX, dy = Game.player.y * TILE - camY;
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
  }

  return { update, draw };
})();
