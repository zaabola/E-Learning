// ===== WILDVALE — save / load (browser slot + portable save code) =====
const SaveSys = (() => {
  // v4: outdoor towns became 32px Pokemon Void maps (new coordinates) and the
  // avatar gained pose / hair-colour fields. Older saves still load: their
  // position is re-validated in applyLoaded and snapped to a safe tile.
  const SLOT = 'pokelearn_save_v4';
  const LEGACY_SLOTS = ['pokelearn_save_v3', 'wildvale_save_v2'];
  const MAGIC = 'PL4';
  const LEGACY_MAGICS = ['PL3', 'WV2'];
  const SAFE_SPOT = { map: 'hometown', x: 28, y: 16, facing: 'down' };

  function snapshot() {
    return {
      v: 1,
      player: Game.player,
    };
  }

  // Portable save code: MAGIC + base64(JSON), unicode-safe.
  function exportCode() {
    const json = JSON.stringify(snapshot());
    return MAGIC + btoa(unescape(encodeURIComponent(json)));
  }

  function decode(code) {
    // tolerate line-wraps / stray whitespace from pasting
    code = (code || '').replace(/\s+/g, '');
    const magic = [MAGIC, ...LEGACY_MAGICS].find(m => code.startsWith(m)) || null;
    if (!magic) throw new Error('bad magic');
    const json = decodeURIComponent(escape(atob(code.slice(magic.length))));
    const data = JSON.parse(json);
    if (!data.player || !Array.isArray(data.player.party)) throw new Error('bad shape');
    data.legacy = magic !== MAGIC;
    return data;
  }

  function walkable(mapId, x, y) {
    const m = MAPS[mapId];
    const ch = m && m.rows[y] && m.rows[y][x];
    return !!ch && !SOLID_TILES.has(ch);
  }

  // Legacy saves stored outdoor coordinates for the old 16px towns.
  function fixPosition(pl, legacy) {
    const outdoorMoved = ['hometown', 'route1', 'stonegate', 'bedroom', 'house', 'rexhouse', 'lab', 'radio_studio', 'study_library', 'healstone', 'shop1', 'gym'];
    if (!MAPS[pl.map] || !walkable(pl.map, pl.x, pl.y) || (legacy && outdoorMoved.includes(pl.map))) {
      Object.assign(pl, SAFE_SPOT);
    }
    if (pl.respawn && (!MAPS[pl.respawn.map] || !walkable(pl.respawn.map, pl.respawn.x, pl.respawn.y))) {
      pl.respawn = null;
    }
  }

  function applyLoaded(data) {
    for (const c of data.player.party.concat(data.player.vault || [])) {
      if (!SPECIES[c.species]) throw new Error('unknown species in save: ' + c.species);
    }
    if (!data.player.flags || typeof data.player.flags !== 'object') data.player.flags = {};
    fixPosition(data.player, !!data.legacy);
    if (typeof PlayerAvatar !== 'undefined') {
      data.player.avatar = PlayerAvatar.normalize(data.player.avatar);
      PlayerAvatar.set(data.player.avatar);
    }
    Game.player = data.player;
    // Re-derive computed stats in case data predates formula tweaks.
    for (const c of Game.player.party) {
      const hpFrac = c.maxHp ? c.hp / c.maxHp : 1;
      calcStats(c);
      c.hp = Math.min(c.maxHp, Math.max(0, Math.round(c.maxHp * hpFrac)));
    }
  }

  function toLocal() {
    try { localStorage.setItem(SLOT, exportCode()); return true; }
    catch (e) { return false; }
  }

  function hasLocal() {
    try { return !!(localStorage.getItem(SLOT) || LEGACY_SLOTS.some(k => localStorage.getItem(k))); }
    catch (e) { return false; }
  }

  function fromLocal() {
    const legacyKey = LEGACY_SLOTS.find(k => localStorage.getItem(k));
    const code = localStorage.getItem(SLOT) || (legacyKey ? localStorage.getItem(legacyKey) : null);
    if (!code) return false;
    applyLoaded(decode(code));
    return true;
  }

  function fromCode(code) {
    applyLoaded(decode(code)); // throws on invalid input
    return true;
  }

  return { exportCode, toLocal, hasLocal, fromLocal, fromCode };
})();
