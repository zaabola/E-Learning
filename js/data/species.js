// ===== Species data: Pokémon Void Dex roster mapped to slots #1-#20 =====
// Internal keys ('bulbasaur'..'raticate') stay stable so maps, encounters,
// code-drawn fallbacks, and saves stay 100% compatible.
// base: [hp, atk, def, spa, spd, spe]
// catchRate: 0-255. expYield: base experience.
// All blurb text is original flavor writing.
const SPECIES = {
  // --- Tamatoo line (Void #001-#003) ---
  bulbasaur: {
    name: 'TAMATOO', types: ['GRASS'], base: [54, 58, 58, 40, 50, 50],
    catchRate: 140, expYield: 64,
    evolve: { at: 16, to: 'ivysaur' },
    learnset: [
      { lv: 1, move: 'tackle' }, { lv: 4, move: 'growl' },
      { lv: 7, move: 'leechseed' }, { lv: 10, move: 'vinewhip' },
      { lv: 15, move: 'poisonpowder' }, { lv: 15, move: 'sleeppowder' },
      { lv: 20, move: 'razorleaf' }, { lv: 25, move: 'sweetscent' },
      { lv: 32, move: 'growth' },
    ],
    blurb: 'A stout earth-tending sprout whose leafy crown draws strength from rich soil.',
  },
  ivysaur: {
    name: 'TERRADUA', types: ['GRASS', 'ROCK'], base: [64, 83, 83, 55, 65, 65],
    catchRate: 45, expYield: 142,
    evolve: { at: 32, to: 'venusaur' },
    learnset: [
      { lv: 1, move: 'tackle' }, { lv: 1, move: 'growl' }, { lv: 1, move: 'leechseed' },
      { lv: 10, move: 'vinewhip' }, { lv: 15, move: 'poisonpowder' }, { lv: 15, move: 'sleeppowder' },
      { lv: 22, move: 'razorleaf' }, { lv: 29, move: 'sweetscent' }, { lv: 38, move: 'growth' },
    ],
    blurb: 'Dense stone plates reinforce its hide while twin roots anchor its charging stance.',
  },
  venusaur: {
    name: 'TERRATLUS', types: ['GRASS', 'ROCK'], base: [84, 103, 118, 70, 80, 75],
    catchRate: 45, expYield: 236,
    learnset: [
      { lv: 1, move: 'tackle' }, { lv: 1, move: 'growl' }, { lv: 1, move: 'leechseed' },
      { lv: 1, move: 'vinewhip' }, { lv: 15, move: 'poisonpowder' }, { lv: 15, move: 'sleeppowder' },
      { lv: 22, move: 'razorleaf' }, { lv: 29, move: 'sweetscent' }, { lv: 41, move: 'growth' },
    ],
    blurb: 'An ancient sentinel carrying living cliffs and canopy blooms atop its broad shell.',
  },

  // --- Flaret line (Void #004-#006) ---
  charmander: {
    name: 'FLARET', types: ['FIRE'], base: [45, 60, 45, 52, 45, 63],
    catchRate: 140, expYield: 62,
    evolve: { at: 16, to: 'charmeleon' },
    learnset: [
      { lv: 1, move: 'scratch' }, { lv: 1, move: 'growl' },
      { lv: 7, move: 'ember' }, { lv: 13, move: 'metalclaw' },
      { lv: 19, move: 'smokescreen' }, { lv: 25, move: 'scaryface' },
      { lv: 31, move: 'flamethrower' }, { lv: 37, move: 'slash' },
    ],
    blurb: 'Quick-footed and fearless, it bounds across starlit ridges trailing hot sparks.',
  },
  charmeleon: {
    name: 'WARRPEN', types: ['FIRE', 'COSMIC'], base: [60, 81, 57, 77, 57, 83],
    catchRate: 45, expYield: 142,
    evolve: { at: 36, to: 'charizard' },
    learnset: [
      { lv: 1, move: 'scratch' }, { lv: 1, move: 'growl' }, { lv: 1, move: 'ember' },
      { lv: 13, move: 'metalclaw' }, { lv: 20, move: 'smokescreen' },
      { lv: 27, move: 'scaryface' }, { lv: 34, move: 'flamethrower' }, { lv: 41, move: 'slash' },
    ],
    blurb: 'Starfire dances along its crest as it leaps through thin mountain air.',
  },
  charizard: {
    name: 'GALELIADEA', types: ['FIRE', 'COSMIC'], base: [75, 96, 72, 102, 72, 113],
    catchRate: 45, expYield: 240,
    learnset: [
      { lv: 1, move: 'scratch' }, { lv: 1, move: 'growl' }, { lv: 1, move: 'ember' },
      { lv: 1, move: 'metalclaw' }, { lv: 20, move: 'smokescreen' }, { lv: 27, move: 'scaryface' },
      { lv: 34, move: 'flamethrower' }, { lv: 36, move: 'wingattack' }, { lv: 44, move: 'slash' },
    ],
    blurb: 'Blazing like a comet in mid-descent, its cosmic plumes outrun midnight gusts.',
  },

  // --- Cubble line (Void #007-#009) ---
  squirtle: {
    name: 'CUBBLE', types: ['WATER'], base: [65, 36, 58, 50, 68, 33],
    catchRate: 140, expYield: 63,
    evolve: { at: 16, to: 'wartortle' },
    learnset: [
      { lv: 1, move: 'tackle' }, { lv: 4, move: 'tailwhip' },
      { lv: 7, move: 'bubble' }, { lv: 10, move: 'withdraw' },
      { lv: 13, move: 'watergun' }, { lv: 18, move: 'bite' },
      { lv: 23, move: 'rapidspin' },
    ],
    blurb: 'A calm tidepool thinker that blows iridescent bubbles while plotting its next move.',
  },
  wartortle: {
    name: 'POPNAUT', types: ['WATER', 'NORMAL'], base: [75, 46, 68, 80, 88, 58],
    catchRate: 45, expYield: 142,
    evolve: { at: 36, to: 'blastoise' },
    learnset: [
      { lv: 1, move: 'tackle' }, { lv: 1, move: 'tailwhip' }, { lv: 1, move: 'bubble' },
      { lv: 10, move: 'withdraw' }, { lv: 13, move: 'watergun' },
      { lv: 19, move: 'bite' }, { lv: 25, move: 'rapidspin' },
    ],
    blurb: 'Buoyant and theatrical, it spins pressurized surf jets to dazzle opponents.',
  },
  blastoise: {
    name: 'KODINAUT', types: ['WATER', 'NORMAL'], base: [95, 66, 88, 115, 108, 58],
    catchRate: 45, expYield: 239,
    learnset: [
      { lv: 1, move: 'tackle' }, { lv: 1, move: 'tailwhip' }, { lv: 1, move: 'bubble' },
      { lv: 1, move: 'withdraw' }, { lv: 13, move: 'watergun' },
      { lv: 19, move: 'bite' }, { lv: 25, move: 'rapidspin' },
    ],
    blurb: 'An abyssal veteran clad in deep-sea gear that commands crushing ocean surges.',
  },

  // --- Reetle line (Void #017-#019) ---
  caterpie: {
    name: 'REETLE', types: ['BUG'], base: [35, 30, 30, 25, 30, 40],
    catchRate: 255, expYield: 36,
    evolve: { at: 7, to: 'metapod' },
    learnset: [
      { lv: 1, move: 'tackle' }, { lv: 1, move: 'stringshot' },
    ],
    blurb: 'A scrappy little beetle that charges headlong into brush twice its height.',
  },
  metapod: {
    name: 'CONCEWN', types: ['BUG', 'GROUND'], base: [55, 50, 80, 45, 60, 45],
    catchRate: 120, expYield: 117,
    evolve: { at: 10, to: 'butterfree' },
    learnset: [
      { lv: 1, move: 'tackle' }, { lv: 1, move: 'harden' },
    ],
    blurb: 'Wrapped in packed clay and silk, it gathers momentum beneath a tough husk.',
  },
  butterfree: {
    name: 'RIHNIHILATE', types: ['BUG', 'GROUND'], base: [80, 120, 100, 45, 70, 90],
    catchRate: 45, expYield: 253,
    learnset: [
      { lv: 1, move: 'tackle' }, { lv: 10, move: 'confusion' },
      { lv: 13, move: 'poisonpowder' }, { lv: 14, move: 'stunspore' },
      { lv: 15, move: 'sleeppowder' }, { lv: 18, move: 'supersonic' },
      { lv: 28, move: 'gust' }, { lv: 34, move: 'psybeam' },
    ],
    blurb: 'Its armored horn cleaves boulders apart when it charges across dry trails.',
  },

  // --- Scalfling line (Void #038-#040) ---
  weedle: {
    name: 'SCALFLING', types: ['NORMAL', 'POISON'], base: [70, 50, 32, 29, 32, 27],
    catchRate: 190, expYield: 50,
    evolve: { at: 7, to: 'kakuna' },
    learnset: [
      { lv: 1, move: 'poisonsting' }, { lv: 1, move: 'stringshot' },
    ],
    blurb: 'Unpredictable and bold, it wards off predators with bright venom plumes.',
  },
  kakuna: {
    name: 'BISION', types: ['NORMAL', 'POISON'], base: [90, 70, 52, 49, 52, 47],
    catchRate: 120, expYield: 131,
    evolve: { at: 10, to: 'beedrill' },
    learnset: [
      { lv: 1, move: 'poisonsting' }, { lv: 1, move: 'harden' },
    ],
    blurb: 'Heavy hooves thunder through tall grass while toxic spores shroud its charge.',
  },
  beedrill: {
    name: 'TAUROCNID', types: ['NORMAL', 'POISON'], base: [120, 100, 72, 64, 72, 92],
    catchRate: 45, expYield: 231,
    learnset: [
      { lv: 1, move: 'poisonsting' }, { lv: 10, move: 'furyattack' },
      { lv: 20, move: 'twineedle' }, { lv: 30, move: 'pursuit' },
      { lv: 35, move: 'pinmissile' }, { lv: 40, move: 'agility' },
    ],
    blurb: 'Territorial and formidable, a single glare stops careless trespassers cold.',
  },

  // --- Sicklet line (Void #010-#012) ---
  pidgey: {
    name: 'SICKLET', types: ['FLYING'], base: [43, 31, 39, 56, 47, 63],
    catchRate: 255, expYield: 49,
    evolve: { at: 18, to: 'pidgeotto' },
    learnset: [
      { lv: 1, move: 'tackle' }, { lv: 5, move: 'sandattack' },
      { lv: 9, move: 'gust' }, { lv: 13, move: 'quickattack' },
      { lv: 25, move: 'twister' }, { lv: 31, move: 'featherdance' },
      { lv: 39, move: 'agility' },
    ],
    blurb: 'Despite its ragged feathers, this clever fledgling outmaneuvers larger birds.',
  },
  pidgeotto: {
    name: 'BUZZANT', types: ['FLYING', 'POISON'], base: [57, 46, 56, 74, 68, 87],
    catchRate: 120, expYield: 119,
    evolve: { at: 36, to: 'pidgeot' },
    learnset: [
      { lv: 1, move: 'tackle' }, { lv: 1, move: 'sandattack' }, { lv: 1, move: 'gust' },
      { lv: 13, move: 'quickattack' }, { lv: 27, move: 'twister' },
      { lv: 34, move: 'featherdance' }, { lv: 43, move: 'agility' },
    ],
    blurb: 'Patrolling twilight skies on silent wings, it weaves sharp winds around foes.',
  },
  pidgeot: {
    name: 'GRIMAZOS', types: ['FLYING', 'POISON'], base: [86, 73, 68, 97, 74, 95],
    catchRate: 45, expYield: 243,
    learnset: [
      { lv: 1, move: 'tackle' }, { lv: 1, move: 'sandattack' }, { lv: 1, move: 'gust' },
      { lv: 13, move: 'quickattack' }, { lv: 27, move: 'twister' },
      { lv: 34, move: 'featherdance' }, { lv: 44, move: 'agility' },
    ],
    blurb: 'Cloaked in dark feathers with a beak like a mask, it commands the night wind.',
  },

  // --- Powse line (Void #032-#033) ---
  rattata: {
    name: 'POWSE', types: ['NORMAL'], base: [25, 71, 37, 61, 37, 65],
    catchRate: 190, expYield: 61,
    evolve: { at: 20, to: 'raticate' },
    learnset: [
      { lv: 1, move: 'tackle' }, { lv: 1, move: 'tailwhip' },
      { lv: 4, move: 'quickattack' }, { lv: 13, move: 'hyperfang' },
      { lv: 20, move: 'pursuit' }, { lv: 27, move: 'superfang' },
    ],
    blurb: 'Small and volatile, its whiskers crackle before every spring-loaded dash.',
  },
  raticate: {
    name: 'BOOMURINE', types: ['NORMAL', 'FIRE'], base: [50, 111, 57, 121, 57, 100],
    catchRate: 75, expYield: 176,
    learnset: [
      { lv: 1, move: 'tackle' }, { lv: 1, move: 'tailwhip' }, { lv: 1, move: 'quickattack' },
      { lv: 13, move: 'hyperfang' }, { lv: 20, move: 'pursuit' }, { lv: 30, move: 'superfang' },
    ],
    blurb: 'Stores explosive thermal charge in its fur and strikes with blinding speed.',
  },
};

// ===== Creature helpers =====
let _uid = 1;

// Medium-fast experience curve.
function expForLevel(level) { return level * level * level; }

function statFromBase(base, level) { return Math.floor(2 * base * level / 100) + 5; }
function hpFromBase(base, level) { return Math.floor(2 * base * level / 100) + level + 10; }

function calcStats(c) {
  const b = SPECIES[c.species].base;
  c.maxHp = hpFromBase(b[0], c.level);
  c.atk = statFromBase(b[1], c.level);
  c.def = statFromBase(b[2], c.level);
  c.spa = statFromBase(b[3], c.level);
  c.spd = statFromBase(b[4], c.level);
  c.spe = statFromBase(b[5], c.level);
}

// Moves known at a given level: the 4 most recent learnset entries.
function movesAtLevel(speciesId, level) {
  const known = SPECIES[speciesId].learnset.filter(e => e.lv <= level).map(e => e.move);
  const dedup = [...new Set(known)];
  return dedup.slice(-4);
}

function makeCreature(speciesId, level) {
  const c = {
    uid: _uid++,
    species: speciesId,
    level,
    exp: expForLevel(level),
    shiny: Math.random() < 1 / 512,   // shiny encounter rate: 1 in 512
    status: null,       // null | 'PSN' | 'BRN' | 'PAR' | 'SLP' | 'FRZ'
    sleepTurns: 0,
    moves: movesAtLevel(speciesId, level).map(id => ({
      id, pp: MOVES[id].pp, maxPp: MOVES[id].pp,
    })),
  };
  calcStats(c);
  c.hp = c.maxHp;
  return c;
}

function creatureName(c) { return SPECIES[c.species].name; }
function creatureTypes(c) { return SPECIES[c.species].types; }

// Exp needed to go from current total to the next level.
function expToNext(c) {
  if (c.level >= 100) return 0;
  return expForLevel(c.level + 1) - c.exp;
}

// 0..1 progress through the current level's exp band.
function expProgress(c) {
  if (c.level >= 100) return 1;
  const lo = expForLevel(c.level), hi = expForLevel(c.level + 1);
  return Math.max(0, Math.min(1, (c.exp - lo) / (hi - lo)));
}
