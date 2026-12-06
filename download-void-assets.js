// Dev-only: downloads ALL Pokémon Void sprites, 2-frame animations (-f2), party icons,
// trainers (Prof. Hickory + 3 Rivals + Leaders), item/badge icons, all 21 maps/, and
// all 333 player-assets/ locally from https://github.com/Pokemonvoid/Pokemonvoid.github.io.git
// Run: node download-void-assets.js
const fs = require('fs');
const path = require('path');
const https = require('https');

const ROOT = __dirname;
const BASE = 'https://raw.githubusercontent.com/Pokemonvoid/Pokemonvoid.github.io/main/';
const SKIP_EXISTING = process.argv.includes('--skip-existing');

const DIRS = [
  'assets/sprites/front',
  'assets/sprites/front-f2',
  'assets/sprites/back',
  'assets/sprites/front-shiny',
  'assets/sprites/front-shiny-f2',
  'assets/sprites/back-shiny',
  'assets/sprites/icons',
  'assets/trainers',
  'assets/items',
  'assets/ui/battle',
  'assets/maps/void',
  'assets/player-assets',
  'assets/characters',
];
for (const d of DIRS) fs.mkdirSync(path.join(ROOT, d), { recursive: true });

// Maps POKÉLEARN slots 1..20 -> Pokémon Void Dex IDs
const VOID_SPECIES_MAP = [
  [1, '001'],  [2, '002'],  [3, '003'],   // Tamatoo -> Terradua -> Terratlus
  [4, '004'],  [5, '005'],  [6, '006'],   // Flaret -> Warrpen -> Galeliadea
  [7, '007'],  [8, '008'],  [9, '009'],   // Cubble -> Popnaut -> Kodinaut
  [10, '017'], [11, '018'], [12, '019'],  // Reetle -> Concewn -> Rihnihilate
  [13, '038'], [14, '039'], [15, '040'],  // Scalfling -> Bision -> Taurocnid
  [16, '010'], [17, '011'], [18, '012'],  // Sicklet -> Buzzant -> Grimazos
  [19, '032'], [20, '033'],               // Powse -> Boomurine
];

const VOID_TRAINERS = [
  ['trainers/PROFESSOR_HICKORY.png', 'assets/trainers/professor.png'],
  ['trainers/PROFESSOR.png', 'assets/trainers/professor_alt.png'],
  ['trainers/POKEMONTRAINER_Pecan.png', 'assets/trainers/pecan.png'],
  ['trainers/RIVAL_RONAN.png', 'assets/trainers/rival_early.png'],
  ['trainers/RIVAL_RONAN.png', 'assets/trainers/rival_ronan.png'],
  ['trainers/RIVAL_NIA.png', 'assets/trainers/rival_nya.png'],
  ['trainers/RIVAL_SEREN.png', 'assets/trainers/rival_seren.png'],
  ['trainers/RIVAL_KAYDEN.png', 'assets/trainers/kayden.png'],
  ['trainers/FARMER.png', 'assets/trainers/farmer.png'],
  ['trainers/FLORIST.png', 'assets/trainers/florist.png'],
  ['trainers/HERDER.png', 'assets/trainers/herder.png'],
  ['trainers/LASS.png', 'assets/trainers/lass.png'],
  ['trainers/SCIENTIST_F.png', 'assets/trainers/scientist.png'],
  ['trainers/SCHOOLBOY.png', 'assets/trainers/schoolboy.png'],
  ['trainers/STUDENT_F.png', 'assets/trainers/student_f.png'],
  ['trainers/STUDENT_M.png', 'assets/trainers/student_m.png'],
  ['trainers/VOIDGRUNT_M.png', 'assets/trainers/void_grunt_m.png'],
  ['trainers/VOIDGRUNT_F.png', 'assets/trainers/void_grunt_f.png'],
  ['trainers/TC_YOUNGSTER.png', 'assets/trainers/scout.png'],
  ['trainers/TC_LASS.png', 'assets/trainers/picnic.png'],
  ['trainers/TC_BACKPACKER.png', 'assets/trainers/hiker.png'],
  ['trainers/LEADER_SEIYA.png', 'assets/trainers/leader_mason.png'],
  ['trainers/LEADER_CLARA.png', 'assets/trainers/leader_clara.png'],
  ['trainers/VOIDADMIN_A.png', 'assets/trainers/void_admin.png'],
];

const VOID_ITEMS = [
  ['items/POKEBALL.png', 'assets/items/poke-ball.png'],
  ['items/GREATBALL.png', 'assets/items/great-ball.png'],
  ['items/POTION.png', 'assets/items/potion.png'],
  ['items/SUPERPOTION.png', 'assets/items/super-potion.png'],
  ['items/ANTIDOTE.png', 'assets/items/antidote.png'],
  ['items/PARALYZEHEAL.png', 'assets/items/paralyze-heal.png'],
  ['items/AWAKENING.png', 'assets/items/awakening.png'],
  ['items/BURNHEAL.png', 'assets/items/burn-heal.png'],
  ['items/ICEHEAL.png', 'assets/items/ice-heal.png'],
  ['items/FULLHEAL.png', 'assets/items/full-heal.png'],
  ['items/GROWTH_BADGE.png', 'assets/items/growth-badge.png'],
  ['items/CULINARY_BADGE.png', 'assets/items/culinary-badge.png'],
];

const VOID_MAPS = [
  'acciome-city.png',
  'aphora-town.png',
  'chateau-seiya.png',
  'consilia-town.png',
  'corrupted-route-6.png',
  'drapalla-region.png',
  'eventide-forest.png',
  'limerico-town.png',
  'pebpup-entrance.png',
  'pebpup-inner-den.png',
  'pebpup-main-den.png',
  'professor-hickorys-lab.png',
  'route-1.png',
  'route-2.png',
  'route-3.png',
  'route-4.png',
  'route-5.png',
  'route-6.png',
  'route-8.png',
  'route-9.png',
  'saudade-town.png',
];

function get(url) {
  return new Promise((resolve, reject) => {
    https.get(url, { headers: { 'User-Agent': 'pokelearn-void-fetcher' } }, (res) => {
      if (res.statusCode === 301 || res.statusCode === 302) {
        return get(res.headers.location).then(resolve, reject);
      }
      if (res.statusCode !== 200) {
        res.resume();
        return reject(new Error(`HTTP ${res.statusCode} for ${url}`));
      }
      const chunks = [];
      res.on('data', (c) => chunks.push(c));
      res.on('end', () => resolve(Buffer.concat(chunks)));
      res.on('error', reject);
    }).on('error', reject);
  });
}

function isPng(buf) {
  return buf && buf.length > 24 &&
    buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47 &&
    buf[4] === 0x0d && buf[5] === 0x0a && buf[6] === 0x1a && buf[7] === 0x0a;
}

async function fetchOne(remoteRel, localRel) {
  const out = path.join(ROOT, localRel);
  if (SKIP_EXISTING && fs.existsSync(out) && isPng(fs.readFileSync(out))) {
    return true;
  }
  fs.mkdirSync(path.dirname(out), { recursive: true });
  const encodedRel = remoteRel.split('/').map(encodeURIComponent).join('/');
  const url = BASE + encodedRel;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const buf = await get(url);
      if (!isPng(buf)) throw new Error('invalid PNG header');
      fs.writeFileSync(out, buf);
      return true;
    } catch (e) {
      if (attempt === 2) {
        console.log(`FAIL  ${localRel} <- ${remoteRel}: ${e.message}`);
        return false;
      }
      await new Promise((r) => setTimeout(r, 300 * (attempt + 1)));
    }
  }
  return false;
}

async function getRemotePlayerAssetPaths() {
  const txt = (await get(BASE + 'wiki/player-assets.js')).toString('utf8');
  const m = txt.match(/window\.VOID_PLAYER_ASSETS\s*=\s*(\{[\s\S]*\});?\s*$/);
  if (!m) throw new Error('Could not parse wiki/player-assets.js');
  const obj = JSON.parse(m[1]);
  return obj.files || [];
}

function copyLocalRivalWalkSheets() {
  const pairs = [
    ['Graphics/Characters/1_FemaleProtagonist.png', 'assets/characters/rival_nya.png'],
    ['Graphics/Characters/1_MaleProtagonist.png',   'assets/characters/rival_ronan.png'],
    ['Graphics/Characters/1_NBProtagonist.png',     'assets/characters/rival_seren.png'],
  ];
  for (const [srcRel, dstRel] of pairs) {
    const src = path.join(ROOT, srcRel);
    const dst = path.join(ROOT, dstRel);
    if (fs.existsSync(src) && isPng(fs.readFileSync(src))) {
      fs.copyFileSync(src, dst);
    }
  }
}

(async () => {
  copyLocalRivalWalkSheets();

  const jobs = [];
  for (const [slot, dex] of VOID_SPECIES_MAP) {
    jobs.push([`sprites/${dex}.png`,            `assets/sprites/front/${slot}.png`]);
    jobs.push([`sprites/${dex}-f2.png`,         `assets/sprites/front-f2/${slot}.png`]);
    jobs.push([`sprites/${dex}-back.png`,       `assets/sprites/back/${slot}.png`]);
    jobs.push([`sprites/${dex}-shiny.png`,      `assets/sprites/front-shiny/${slot}.png`]);
    jobs.push([`sprites/${dex}-shiny-f2.png`,   `assets/sprites/front-shiny-f2/${slot}.png`]);
    jobs.push([`sprites/${dex}-shiny-back.png`, `assets/sprites/back-shiny/${slot}.png`]);
    jobs.push([`sprites/${dex}-icon.png`,       `assets/sprites/icons/${slot}.png`]);
  }
  for (const pair of VOID_TRAINERS) jobs.push(pair);
  for (const pair of VOID_ITEMS) jobs.push(pair);
  for (const m of VOID_MAPS) jobs.push([`maps/${m}`, `assets/maps/void/${m}`]);

  const paFiles = await getRemotePlayerAssetPaths();
  for (const rel of paFiles) {
    const cleanRel = rel.startsWith('player-assets/') ? rel : `player-assets/${rel}`;
    jobs.push([cleanRel, `assets/${cleanRel}`]);
  }
  // Ensure badge icons under assets/player-assets/badges are also present locally
  jobs.push(['player-assets/badges/CULINARY_BADGE.png', 'assets/player-assets/badges/CULINARY_BADGE.png']);
  jobs.push(['player-assets/badges/GROWTH_BADGE.png',   'assets/player-assets/badges/GROWTH_BADGE.png']);

  let ok = 0;
  let fails = 0;
  let next = 0;
  async function worker() {
    while (next < jobs.length) {
      const idx = next++;
      const [r, l] = jobs[idx];
      const success = await fetchOne(r, l);
      if (success) ok++; else fails++;
    }
  }
  await Promise.all(Array.from({ length: 12 }, worker));
  console.log(`Void assets fetched: ${ok}/${jobs.length} ok, ${fails} failed`);
  process.exit(fails ? 1 : 0);
})();
