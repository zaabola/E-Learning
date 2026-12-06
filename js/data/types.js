// ===== Type system: full Gen 3 type chart =====
const TYPES = {
  NORMAL:   { name: 'NORMAL',   color: '#a8a878' },
  FIRE:     { name: 'FIRE',     color: '#f08030' },
  WATER:    { name: 'WATER',    color: '#6890f0' },
  ELECTRIC: { name: 'ELECTRIC', color: '#f8d030' },
  GRASS:    { name: 'GRASS',    color: '#78c850' },
  ICE:      { name: 'ICE',      color: '#98d8d8' },
  FIGHTING: { name: 'FIGHTING', color: '#c03028' },
  POISON:   { name: 'POISON',   color: '#a040a0' },
  GROUND:   { name: 'GROUND',   color: '#e0c068' },
  FLYING:   { name: 'FLYING',   color: '#a890f0' },
  PSYCHIC:  { name: 'PSYCHIC',  color: '#f85888' },
  BUG:      { name: 'BUG',      color: '#a8b820' },
  ROCK:     { name: 'ROCK',     color: '#b8a038' },
  GHOST:    { name: 'GHOST',    color: '#705898' },
  DRAGON:   { name: 'DRAGON',   color: '#7038f8' },
  DARK:     { name: 'DARK',     color: '#705848' },
  STEEL:    { name: 'STEEL',    color: '#b8b8d0' },
  FAIRY:    { name: 'FAIRY',    color: '#ff8ad1' },
  COSMIC:   { name: 'COSMIC',   color: '#33d6ff' },
};

// Pokémon Void celestial dark-jewel type pill palette (matched to Void Dex)
const VOID_TYPE_STYLE = {
  NORMAL:   { bg: '#45423b', glow: '#b8b4a0', fg: '#f4f0e2' },
  FIRE:     { bg: '#732418', glow: '#ff6e3a', fg: '#ffe3d6' },
  WATER:    { bg: '#183e73', glow: '#4da6ff', fg: '#dcf0ff' },
  ELECTRIC: { bg: '#695312', glow: '#ffd83b', fg: '#fff7d4' },
  GRASS:    { bg: '#1b5729', glow: '#58df6d', fg: '#dcffe4' },
  ICE:      { bg: '#1f5a5e', glow: '#5fe6e0', fg: '#dafcff' },
  FIGHTING: { bg: '#6e2420', glow: '#ff5f4c', fg: '#ffe0db' },
  POISON:   { bg: '#4a1f5e', glow: '#c45fff', fg: '#f3deff' },
  GROUND:   { bg: '#5e451f', glow: '#e0a85f', fg: '#fff0d6' },
  FLYING:   { bg: '#2f3f6e', glow: '#8aa8ff', fg: '#e0e8ff' },
  PSYCHIC:  { bg: '#7a2f57', glow: '#ff5fa2', fg: '#ffe1ee' },
  BUG:      { bg: '#4a5e1f', glow: '#b4d13c', fg: '#f1ffd6' },
  ROCK:     { bg: '#5e5230', glow: '#cbb472', fg: '#fff6dc' },
  GHOST:    { bg: '#43356b', glow: '#a07bd6', fg: '#e9defb' },
  DRAGON:   { bg: '#2d2470', glow: '#7c6cff', fg: '#e3dcff' },
  DARK:     { bg: '#2a2329', glow: '#8a7b8e', fg: '#e7e0e8' },
  STEEL:    { bg: '#3c454d', glow: '#9fb3c2', fg: '#e8edf2' },
  FAIRY:    { bg: '#6e2f55', glow: '#ff8ad1', fg: '#ffe3f4' },
  COSMIC:   { bg: '#15375e', glow: '#33d6ff', fg: '#dff1ff' },
};

// TYPE_CHART[attacker][defender] = multiplier (missing = 1x). Gen 3 values + Cosmic/Fairy.
const TYPE_CHART = {
  NORMAL:   { ROCK: 0.5, GHOST: 0, STEEL: 0.5 },
  FIRE:     { FIRE: 0.5, WATER: 0.5, GRASS: 2, ICE: 2, BUG: 2, ROCK: 0.5, DRAGON: 0.5, STEEL: 2 },
  WATER:    { FIRE: 2, WATER: 0.5, GRASS: 0.5, GROUND: 2, ROCK: 2, DRAGON: 0.5 },
  ELECTRIC: { WATER: 2, ELECTRIC: 0.5, GRASS: 0.5, GROUND: 0, FLYING: 2, DRAGON: 0.5 },
  GRASS:    { FIRE: 0.5, WATER: 2, GRASS: 0.5, POISON: 0.5, GROUND: 2, FLYING: 0.5, BUG: 0.5, ROCK: 2, DRAGON: 0.5, STEEL: 0.5 },
  ICE:      { FIRE: 0.5, WATER: 0.5, GRASS: 2, ICE: 0.5, GROUND: 2, FLYING: 2, DRAGON: 2, STEEL: 0.5 },
  FIGHTING: { NORMAL: 2, ICE: 2, POISON: 0.5, FLYING: 0.5, PSYCHIC: 0.5, BUG: 0.5, ROCK: 2, GHOST: 0, DARK: 2, STEEL: 2, FAIRY: 0.5 },
  POISON:   { GRASS: 2, POISON: 0.5, GROUND: 0.5, ROCK: 0.5, GHOST: 0.5, STEEL: 0, FAIRY: 2 },
  GROUND:   { FIRE: 2, ELECTRIC: 2, GRASS: 0.5, POISON: 2, FLYING: 0, BUG: 0.5, ROCK: 2, STEEL: 2 },
  FLYING:   { ELECTRIC: 0.5, GRASS: 2, FIGHTING: 2, BUG: 2, ROCK: 0.5, STEEL: 0.5 },
  PSYCHIC:  { FIGHTING: 2, POISON: 2, PSYCHIC: 0.5, DARK: 0, STEEL: 0.5, COSMIC: 0.5 },
  BUG:      { FIRE: 0.5, GRASS: 2, FIGHTING: 0.5, POISON: 0.5, FLYING: 0.5, PSYCHIC: 2, GHOST: 0.5, DARK: 2, STEEL: 0.5, FAIRY: 0.5, COSMIC: 2 },
  ROCK:     { FIRE: 2, ICE: 2, FIGHTING: 0.5, GROUND: 0.5, FLYING: 2, BUG: 2, STEEL: 0.5 },
  GHOST:    { NORMAL: 0, PSYCHIC: 2, GHOST: 2, DARK: 0.5, STEEL: 0.5 },
  DRAGON:   { DRAGON: 2, STEEL: 0.5, FAIRY: 0, COSMIC: 0.5 },
  DARK:     { FIGHTING: 0.5, PSYCHIC: 2, GHOST: 2, DARK: 0.5, STEEL: 0.5, FAIRY: 0.5, COSMIC: 2 },
  STEEL:    { FIRE: 0.5, WATER: 0.5, ELECTRIC: 0.5, ICE: 2, ROCK: 2, STEEL: 0.5, FAIRY: 2 },
  FAIRY:    { FIRE: 0.5, FIGHTING: 2, POISON: 0.5, DRAGON: 2, DARK: 2, STEEL: 0.5 },
  COSMIC:   { DRAGON: 2, PSYCHIC: 2, STEEL: 0.5, DARK: 0.5, COSMIC: 0.5 },
};

// Multiply across all of the defender's types.
function typeEffectiveness(moveType, defenderTypes) {
  let mult = 1;
  const row = TYPE_CHART[moveType] || {};
  for (const t of defenderTypes) {
    if (row[t] !== undefined) mult *= row[t];
  }
  return mult;
}
