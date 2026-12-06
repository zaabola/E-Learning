// Dev-only data validation (node validate.js). Not loaded by the game.
const fs = require('fs');
const path = require('path');
global.document = { createElement: () => ({ getContext: () => ({ fillRect(){}, drawImage(){}, strokeRect(){}, beginPath(){}, moveTo(){}, lineTo(){}, stroke(){}, fill(){}, ellipse(){}, arc(){}, save(){}, restore(){}, translate(){}, rotate(){}, fillText(){} }), width: 0, height: 0 }) };
global.window = {};
global.Image = function () {};

let src = '';
for (const f of ['data/types.js', 'data/moves.js', 'data/species.js', 'data/items.js', 'data/maps.js', 'data/sprites.js', 'data/void_player_assets.js', 'data/void_region.js', 'data/assets.js', 'ai_tutor.js']) {
  src += fs.readFileSync(path.join(__dirname, 'js', f), 'utf8') + '\n';
}
// Run data files + validation body in one scope so consts are visible.
eval(src + '\n;(' + validate.toString() + ')();');

function validate() {
let errors = 0;
const err = m => { console.log('ERROR:', m); errors++; };

// 1. Map rows: consistent width, known tile chars
const KNOWN = new Set(['.', ':', 't', 'T', 'W', 'F', 'f', 'r', 'w', 'D', 's', '_', 'k', 'm', 'b', 'O', 'B', 'h',
  'R', 'M', 'c', 'g', 'H', 'G', 'n', '1', '2', '3', 'x']);
for (const [id, m] of Object.entries(MAPS)) {
  const w = m.rows[0].length;
  m.rows.forEach((r, y) => {
    if (r.length !== w) err(`${id} row ${y} width ${r.length} != ${w}: "${r}"`);
    for (const ch of r) if (!KNOWN.has(ch)) err(`${id} row ${y} unknown tile '${ch}'`);
  });
  // warps reference valid maps and land on walkable, in-bounds tiles
  for (const [key, wp] of Object.entries(m.warps || {})) {
    const [x, y] = key.split(',').map(Number);
    if (!['D', 'm', 'h'].includes(m.rows[y]?.[x])) err(`${id} warp at ${key} is on '${m.rows[y]?.[x]}'`);
    const t = MAPS[wp.map];
    if (!t) { err(`${id} warp ${key} -> missing map ${wp.map}`); continue; }
    const ch = t.rows[wp.y]?.[wp.x];
    if (ch === undefined) err(`${id} warp ${key} -> out of bounds ${wp.map} ${wp.x},${wp.y}`);
    else if (SOLID_TILES.has(ch)) err(`${id} warp ${key} -> lands on solid '${ch}' in ${wp.map}`);
  }
  // every door tile ('D') in the map must declare a destination warp
  m.rows.forEach((r, y) => {
    for (let x = 0; x < r.length; x++) {
      if (r[x] === 'D' && !(m.warps && m.warps[`${x},${y}`])) {
        err(`${id} door 'D' at ${x},${y} has no warp entry`);
      }
    }
  });
  for (const [dir, target] of Object.entries(m.links || {})) {
    // links are either a map id (legacy: keep column, wrap row) or { map, x, y, facing }
    const tid = typeof target === 'string' ? target : target && target.map;
    if (!MAPS[tid]) { err(`${id} link ${dir} -> missing map ${tid}`); continue; }
    if (typeof target === 'object') {
      const ch = MAPS[tid].rows[target.y]?.[target.x];
      if (ch === undefined || SOLID_TILES.has(ch)) err(`${id} link ${dir} -> lands on '${ch}' in ${tid}`);
    }
  }
  // 32px-tile Void maps need a valid PNG background image on disk
  if (m.tilePx) {
    if (m.tilePx !== 32) err(`${id} unsupported tilePx ${m.tilePx}`);
    if (!m.bg || !fs.existsSync(path.join(__dirname, m.bg))) err(`${id} missing background ${m.bg}`);
    else {
      const hdr = fs.readFileSync(path.join(__dirname, m.bg));
      const pngMagic = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
      if (hdr.length < 24 || !hdr.subarray(0, 8).equals(pngMagic)) err(`${id} invalid PNG background ${m.bg}`);
    }
  }
  // signs on solid sign tiles
  for (const key of Object.keys(m.signs || {})) {
    const [x, y] = key.split(',').map(Number);
    if (m.rows[y]?.[x] !== 's') err(`${id} sign at ${key} is on '${m.rows[y]?.[x]}'`);
  }
  // npcs stand on walkable tiles
  for (const n of (m.npcs || [])) {
    const ch = m.rows[n.y]?.[n.x];
    if (ch === undefined || SOLID_TILES.has(ch)) err(`${id} npc ${n.id} on solid/missing tile '${ch}'`);
    if (n.trainer) for (const [sp] of n.trainer.party) if (!SPECIES[sp]) err(`${id} trainer ${n.id} unknown species ${sp}`);
  }
  // encounter tables
  if (m.encounters) for (const [sp] of m.encounters.table) if (!SPECIES[sp]) err(`${id} encounter unknown species ${sp}`);
}

// 2. Species: learnset moves exist, evolutions exist, sprite art exists, types exist
for (const [id, sp] of Object.entries(SPECIES)) {
  for (const e of sp.learnset) if (!MOVES[e.move]) err(`${id} learnset unknown move ${e.move}`);
  if (sp.evolve && !SPECIES[sp.evolve.to]) err(`${id} evolves to unknown ${sp.evolve.to}`);
  for (const t of sp.types) if (!TYPES[t]) err(`${id} unknown type ${t}`);
  if (!CREATURE_ART[id]) err(`${id} has no sprite art`);
  if (sp.learnset.filter(e => e.lv === 1).length === 0) err(`${id} has no level-1 moves`);
}
for (const id of Object.keys(CREATURE_ART)) if (!SPECIES[id]) err(`art for unknown species ${id}`);

// 3. Sprite art rows: 16 rows of 8 chars (or 16 chars when wide: true)
for (const [id, a] of Object.entries(CREATURE_ART)) {
  const want = a.wide ? 16 : 8;
  if (a.rows.length !== 16) err(`${id} art has ${a.rows.length} rows`);
  a.rows.forEach((r, i) => { if (r.length !== want) err(`${id} art row ${i} length ${r.length} != ${want}: "${r}"`); });
}

// 4. Moves reference valid types; type chart rows valid
for (const [id, mv] of Object.entries(MOVES)) {
  if (!TYPES[mv.type]) err(`move ${id} unknown type ${mv.type}`);
  if (mv.effect && mv.effect.status && !['PSN','BRN','PAR','SLP','FRZ'].includes(mv.effect.status)) err(`move ${id} bad status`);
}
for (const [atk, row] of Object.entries(TYPE_CHART)) {
  if (!TYPES[atk]) err(`chart unknown attacker ${atk}`);
  for (const d of Object.keys(row)) if (!TYPES[d]) err(`chart unknown defender ${d} (under ${atk})`);
}

// 5. Shop stock items exist
for (const id of SHOP_STOCK) if (!ITEMS[id]) err(`shop stock unknown item ${id}`);

// 6. makeCreature smoke test for every species
for (const id of Object.keys(SPECIES)) {
  const c = makeCreature(id, 10);
  if (!(c.maxHp > 10 && c.moves.length >= 1 && c.moves.length <= 4)) err(`makeCreature(${id}) bad: hp=${c.maxHp} moves=${c.moves.length}`);
}

// 7. KnowledgeQuest Computer Vision (YOLO & OCR) course + AITutor integrity
const courseFile = path.join(__dirname, 'course_material', 'vision_yolo_ocr', 'course_curriculum.json');
if (!fs.existsSync(courseFile)) {
  err('missing course_material/vision_yolo_ocr/course_curriculum.json');
} else {
  const pkg = JSON.parse(fs.readFileSync(courseFile, 'utf8'));
  if (!Array.isArray(pkg.concepts) || pkg.concepts.length !== 5) err('course_curriculum.json must have 5 concepts');
  pkg.concepts.forEach((c, idx) => {
    if (c.concept_id !== idx) err(`concept ${idx} bad concept_id ${c.concept_id}`);
    for (const p of (c.prereqs || [])) if (p < 0 || p >= 5 || p === idx) err(`concept ${idx} bad prereq ${p}`);
    if (!c.podcast_audio || !fs.existsSync(path.join(__dirname, c.podcast_audio))) {
      err(`concept ${idx} missing podcast audio ${c.podcast_audio}`);
    }
    for (const tier of ['easy_mc', 'medium_mc']) {
      if (!Array.isArray(c[tier]) || c[tier].length === 0) err(`concept ${idx} empty ${tier}`);
      for (const q of c[tier]) {
        if (!q.question || !q.reference) err(`concept ${idx} ${tier} missing question/reference`);
        if (!Array.isArray(q.choices) || q.choices.length !== 4) err(`concept ${idx} ${tier} must have 4 choices`);
        if (typeof q.correct_idx !== 'number' || q.correct_idx < 0 || q.correct_idx >= 4) err(`concept ${idx} ${tier} bad correct_idx`);
      }
    }
    if (!Array.isArray(c.boss_open) || c.boss_open.length === 0) err(`concept ${idx} empty boss_open`);
    for (const q of c.boss_open) {
      if (!q.question || !q.reference) err(`concept ${idx} boss_open missing question/reference`);
    }
  });
}
if (typeof AITutor === 'undefined' || typeof AITutor.getStatus !== 'function') {
  err('AITutor global missing or invalid');
} else {
  const st = AITutor.getStatus();
  if (!st || !Array.isArray(st.concepts) || st.concepts.length !== 5) err('AITutor offline fallback concepts invalid');
}

// 8. GBA FireRed battle sprites, arenas, trainers & FX PNG magic-byte integrity
const PNG_MAGIC = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
function checkPng(rel) {
  const full = path.join(__dirname, rel);
  if (!fs.existsSync(full)) { err(`missing PNG asset ${rel}`); return; }
  const buf = fs.readFileSync(full);
  if (buf.length < 24 || !buf.subarray(0, 8).equals(PNG_MAGIC)) err(`invalid PNG header ${rel}`);
}
for (const arena of ['grass', 'lab', 'gym']) {
  checkPng(`assets/battle/back_${arena}.png`);
  checkPng(`assets/battle/sky_${arena}.png`);
  checkPng(`assets/battle/pad_${arena}_enemy.png`);
  checkPng(`assets/battle/pad_${arena}_player.png`);
}
checkPng('assets/trainers/player_back.png');
checkPng('assets/trainers/player_back_throw.png');
checkPng('assets/trainers/professor_alt.png');
for (const tf of Object.values(GameAssets.TRAINER_SPRITE_FILE)) {
  checkPng(`assets/trainers/${tf}.png`);
}
for (const fn of GameAssets.BATTLE_FX_FILES) {
  checkPng(`assets/battle_fx/${fn}.png`);
}
for (const n of Object.values(DEX_NUM)) {
  for (const dir of ['front', 'front-f2', 'front-shiny', 'front-shiny-f2', 'back', 'back-shiny', 'icons']) {
    checkPng(`assets/sprites/${dir}/${n}.png`);
  }
}
for (const id of SHOP_STOCK) {
  const f = ITEM_ICON_FILE[id];
  if (!f) err(`missing ITEM_ICON_FILE for ${id}`);
  else checkPng(`assets/items/${f}.png`);
}
checkPng('assets/items/growth-badge.png');
checkPng('assets/items/culinary-badge.png');
for (const bUi of ['void_battle_bar', 'void_pill_fight', 'void_pill_bag', 'void_pill_switch', 'void_pill_run']) {
  checkPng(`assets/ui/battle/${bUi}.png`);
}

// 9. Character customization Void layers & PlayerAvatar normalization
for (const body of ['nya', 'ronan', 'seren']) {
  for (const view of ['front', 'overworld', 'back', 'portrait']) {
    for (const part of ['skin', 'hair']) {
      for (let i = 1; i <= 4; i++) checkPng(`assets/custom/${body}/${view}/${part}/${i}.png`);
    }
  }
  for (const sw of ['skin_ui', 'hair_ui']) {
    for (let i = 1; i <= 4; i++) checkPng(`assets/custom/${body}/${sw}/${i}.png`);
  }
}
if (typeof PlayerAvatar === 'undefined' || typeof PlayerAvatar.normalize !== 'function') {
  err('PlayerAvatar global missing or invalid');
} else {
  const defAv = PlayerAvatar.normalize(null);
  const badAv = PlayerAvatar.normalize({ body: 'invalid', skin: 9, hair: 0, pose: 9, main: 99, secondary: -3, twoTone: 'yes', name: '<b>Hero</b>' });
  const goodAv = PlayerAvatar.normalize({ body: 'seren', skin: 3, hair: 4, pose: 2, main: 18, secondary: 31, twoTone: true, name: 'Nova' });
  if (defAv.body !== 'nya' || defAv.skin !== 1 || defAv.hair !== 1 || defAv.pose !== 1 || defAv.main !== 0 || defAv.secondary !== 0 || defAv.twoTone !== false || defAv.name !== 'TRAINER') err('PlayerAvatar default bad');
  if (badAv.body !== 'nya' || badAv.skin !== 1 || badAv.hair !== 1 || badAv.pose !== 1 || badAv.main !== 0 || badAv.secondary !== 0 || badAv.twoTone !== true || badAv.name !== 'bHero/b') err('PlayerAvatar sanitize bad');
  if (goodAv.body !== 'seren' || goodAv.skin !== 3 || goodAv.hair !== 4 || goodAv.pose !== 2 || goodAv.main !== 18 || goodAv.secondary !== 31 || !goodAv.twoTone || goodAv.name !== 'Nova') err('PlayerAvatar valid clamp bad');
}

// 10. Pokémon Void Region Atlas (21 maps, 45 polygons), full 333 player-assets, and 3 Rivals
if (!Array.isArray(window.VOID_REGION) || window.VOID_REGION.length !== 45) {
  err(`VOID_REGION expected 45 polygons, got ${window.VOID_REGION && window.VOID_REGION.length}`);
} else {
  window.VOID_REGION.forEach((r, idx) => {
    if (!r.name || !r.slug || typeof r.path !== 'string' || !Array.isArray(r.cells)) err(`VOID_REGION[${idx}] invalid entry`);
  });
}
if (!Array.isArray(window.VOID_MAP_CATALOG) || window.VOID_MAP_CATALOG.length !== 21) {
  err(`VOID_MAP_CATALOG expected 21 maps, got ${window.VOID_MAP_CATALOG && window.VOID_MAP_CATALOG.length}`);
} else {
  window.VOID_MAP_CATALOG.forEach((m) => {
    if (!m.slug || !m.file || !m.name || !m.concept || !m.summary) err(`VOID_MAP_CATALOG incomplete: ${m.slug}`);
    checkPng(`assets/maps/void/${m.file}`);
    if (m.overworldMapId && !MAPS[m.overworldMapId]) err(`VOID_MAP_CATALOG ${m.slug} references missing map ${m.overworldMapId}`);
  });
}
const vpa = window.VOID_PLAYER_ASSETS;
if (!vpa || !Array.isArray(vpa.PALETTE) || vpa.PALETTE.length !== 42 || !Array.isArray(vpa.POSES) || vpa.POSES.length !== 3 || !Array.isArray(vpa.files) || vpa.files.length !== 333) {
  err('VOID_PLAYER_ASSETS schema/counts invalid');
} else {
  for (const rel of vpa.files) checkPng(`assets/${rel}`);
}
checkPng('assets/player-assets/badges/GROWTH_BADGE.png');
checkPng('assets/player-assets/badges/CULINARY_BADGE.png');
for (const r of ['nya', 'ronan', 'seren']) {
  checkPng(`assets/characters/rival_${r}.png`);
  checkPng(`assets/trainers/rival_${r}.png`);
}
for (const kind of CHAR_FILES) {
  checkPng(`assets/characters/${kind}.png`);
}
for (const tr of ['pecan', 'kayden', 'farmer', 'florist', 'herder', 'lass', 'leader_clara', 'scientist', 'schoolboy', 'student_f', 'student_m', 'void_grunt_m', 'void_grunt_f']) {
  checkPng(`assets/trainers/${tr}.png`);
}
for (const interior of ['bedroom', 'upstairs_hall', 'moms_room', 'house', 'ronan_house', 'seren_house', 'radio_studio', 'neighbor_1', 'neighbor_2', 'neighbor_3', 'old_gym', 'lab', 'healstone', 'shop1', 'study_library', 'gym', 'limerico_barn', 'limerico_h1', 'limerico_h2', 'limerico_h3', 'limerico_h4']) {
  checkPng(`assets/maps/void_interiors/${interior}.png`);
}
for (const qUi of ['main_quest_accepted', 'main_quest_completed']) {
  checkPng(`assets/ui/quest/${qUi}.png`);
}
checkPng('assets/maps/void/saudade_overhead.png');

// Regression checks for Saudade Town collision & Radio Studio bounds
if (MAPS.radio_studio.rows.length !== 12 || MAPS.radio_studio.rows[0].length !== 16) {
  err('radio_studio must be 16x12');
}
for (const npc of (MAPS.radio_studio.npcs || [])) {
  if (SOLID_TILES.has(MAPS.radio_studio.rows[npc.y]?.[npc.x])) {
    err(`radio_studio npc ${npc.id} sits on solid tile`);
  }
}
for (const [wx, wy] of [[32, 27], [35, 28], [48, 51], [15, 25]]) {
  if (SOLID_TILES.has(MAPS.hometown.rows[wy]?.[wx])) err(`hometown open road (${wx},${wy}) wrongly solid`);
}
for (const [sx, sy] of [[50, 39], [58, 43], [66, 43], [37, 37], [37, 38], [21, 45], [58, 45], [43, 44]]) {
  if (!SOLID_TILES.has(MAPS.hometown.rows[sy]?.[sx])) err(`hometown prop/base (${sx},${sy}) must be solid`);
}
const OGG_MAGIC = Buffer.from('OggS');
function checkOgg(rel) {
  const full = path.join(__dirname, rel);
  if (!fs.existsSync(full)) { err(`missing OGG audio ${rel}`); return; }
  const buf = fs.readFileSync(full);
  if (buf.length < 16 || !buf.subarray(0, 4).equals(OGG_MAGIC)) err(`invalid OggS header ${rel}`);
}
for (const bgm of ['battle_gym', 'battle_rival', 'battle_trainer', 'battle_wild', 'center', 'gym', 'house', 'intro', 'lab', 'library', 'limerico', 'mart', 'pecan', 'route1', 'saudade', 'title', 'victory']) {
  checkOgg(`assets/audio/bgm/${bgm}.ogg`);
}
for (const me of ['badge_get', 'heal', 'item_get', 'pkmn_get', 'quest_complete', 'quest_received', 'save']) {
  checkOgg(`assets/audio/me/${me}.ogg`);
}
for (const se of ['bump', 'cancel', 'cursor', 'door_enter', 'door_exit', 'exclaim', 'menu_open', 'select']) {
  checkOgg(`assets/audio/se/${se}.ogg`);
}
for (const port of ['prof', 'prof_smile', 'pecan', 'mom', 'rival', 'nia', 'seren', 'nurse', 'kaden']) {
  checkPng(`assets/portraits/${port}.png`);
}
for (const rs of ['ronan', 'nya', 'seren']) {
  checkPng(`assets/characters/rival_${rs}_run.png`);
}
// Verify both escort cutscene paths are 100% obstacle-free & non-hidden-NPC-free
for (const [mid, pts] of [
  ['hometown', [[28,16],[28,18],[27,18],[27,46],[48,46],[48,63]]],
  ['lab_grounds', [[23,30],[23,24],[25,24],[25,14]]],
]) {
  const m = MAPS[mid];
  const vis = new Set((m.npcs || []).filter(n => !n.hiddenIf).map(n => `${n.x},${n.y}`));
  for (let i = 0; i < pts.length - 1; i++) {
    let [x, y] = pts[i];
    const [tx, ty] = pts[i + 1];
    while (true) {
      const ch = m.rows[y]?.[x];
      if (!ch || SOLID_TILES.has(ch)) err(`escort path blocked in ${mid} at ${x},${y} ('${ch}')`);
      if (vis.has(`${x},${y}`)) err(`escort path hits NPC in ${mid} at ${x},${y}`);
      if (x === tx && y === ty) break;
      if (x < tx) x++; else if (x > tx) x--; else if (y < ty) y++; else if (y > ty) y--;
    }
  }
}

console.log(errors === 0 ? 'ALL CHECKS PASSED' : `${errors} ERRORS`);
process.exit(errors ? 1 : 0);
}
