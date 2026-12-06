/* Character compositing and 42-shade Void hair ramps (adapted from Pokémon Void's player-renderer.js).
 * Supports ALL player-assets folders (Front, Front_Clumsy, Front_Sporadic, Back, Overworld, Run, Fishing, Plate, UI, UI2)
 * with synchronous canvas caching for 60fps overworld/battle drawing and graceful file:// fallbacks. */
window.VoidPlayerRenderer = (() => {
  const A = typeof VOID_PLAYER_ASSETS !== 'undefined' ? VOID_PLAYER_ASSETS : null;
  const files = new Set(A && Array.isArray(A.files) ? A.files : []);
  const images = new Map();
  const compositeCache = new Map();
  const inFlight = new Map();

  const rgb = n => [(n >> 16) & 255, (n >> 8) & 255, n & 255];
  const lum = n => {
    const [r, g, b] = rgb(n);
    return 0.299 * r + 0.587 * g + 0.114 * b;
  };

  function charFolder(body) {
    const b = String(body || 'nya').toLowerCase();
    if (b === 'ronan') return 'Ronan';
    if (b === 'seren') return 'Seren';
    return 'Nya';
  }

  function tableKey(body) {
    const b = String(body || 'nya').toLowerCase();
    return b === 'nya' ? 'nia' : (b === 'ronan' || b === 'seren' ? b : 'nia');
  }

  function folderForView(look, view) {
    if (view === 'front') {
      const idx = Math.max(0, Math.min(2, (parseInt(look.pose, 10) || 1) - 1));
      return (A && A.POSES && A.POSES[idx] && A.POSES[idx].folder) || 'Front';
    }
    const MAP = {
      back: 'Back',
      overworld: 'Overworld',
      run: 'Run',
      fishing: 'Fishing',
      plate: 'Plate',
      portrait: 'UI',
      portrait2: 'UI2',
      ui: 'UI',
      ui2: 'UI2',
    };
    return MAP[view] || view || 'Front';
  }

  function lookKey(look, folder) {
    return `${charFolder(look.body)}|${folder}|s${look.skin || 1}|h${look.hair || 1}|m${look.main || 0}|x${look.secondary || 0}|t${look.twoTone ? 1 : 0}`;
  }

  function ramp(index, t) {
    if (!A || !A.PALETTE || index < 1 || index > A.PALETTE.length) return [120, 140, 200];
    const positions = [0, 0.2, 0.42, 0.62, 1];
    const keys = A.PALETTE[index - 1][1];
    const clamped = Math.max(0, Math.min(1, t));
    for (let i = 0; i < 4; i++) {
      if (clamped <= positions[i + 1]) {
        const a = rgb(keys[i]);
        const b = rgb(keys[i + 1]);
        const f = (clamped - positions[i]) / (positions[i + 1] - positions[i]);
        return a.map((v, j) => Math.round(v + (b[j] - v) * f));
      }
    }
    return rgb(keys[4]);
  }

  function family(list, anchor, index, t0 = 0.62) {
    const result = new Map();
    if (!list || !list.length || !index) return result;
    const values = list.map(lum);
    const lo = Math.min(...values);
    const hi = Math.max(...values);
    const mid = anchor || values.reduce((a, b) => a + b, 0) / values.length;
    list.forEach((n, i) => {
      const l = values[i];
      const t = l <= mid
        ? t0 - Math.pow(mid > lo ? (mid - l) / (mid - lo) : 0, 1.5) * 0.5
        : t0 + (hi > mid ? (l - mid) / (hi - mid) : 0) * 0.32;
      result.set(n, ramp(index, t));
    });
    return result;
  }

  function merge(a, b) {
    for (const [k, v] of b) a.set(k, v);
    return a;
  }

  function hairMap(look, one) {
    if (!A) return new Map();
    const key = tableKey(look.body);
    const style = look.hair || 1;
    const tbl = A.TABLE && A.TABLE[key] && A.TABLE[key][style];
    const anc = A.ANCHOR && A.ANCHOR[key] && A.ANCHOR[key][style];
    if (!tbl || !anc) return new Map();
    const [main, accent] = tbl;
    const shade = (A.SHADE && A.SHADE[key] && A.SHADE[key][style]) || [];
    const mainIdx = parseInt(look.main, 10) || 0;
    const secIdx = parseInt(look.secondary, 10) || 0;
    let map = new Map();

    if (one) {
      const list = ((A.TABLE_ONE_TONE && A.TABLE_ONE_TONE[key] && A.TABLE_ONE_TONE[key][style]) || [...main, ...accent])
        .filter(c => !shade.includes(c));
      map = family(list, (A.ANCHOR_ONE && A.ANCHOR_ONE[key] && A.ANCHOR_ONE[key][style]) || anc[0], mainIdx);
    } else if (look.twoTone && secIdx > 0) {
      map = family(main, anc[0], mainIdx);
      merge(map, family(accent, anc[1], secIdx));
    } else if (mainIdx > 0) {
      map = family([...main, ...accent], anc[0], mainIdx);
    } else {
      const normalize = list => {
        const vals = list.map(lum);
        const lo = Math.min(...vals);
        const span = Math.max(...vals) - lo || 1;
        return vals.map(v => (v - lo) / span);
      };
      const m = normalize(main);
      const a = normalize(accent);
      accent.forEach((n, i) => {
        let closest = 0;
        for (let j = 1; j < m.length; j++) {
          if (Math.abs(m[j] - a[i]) < Math.abs(m[closest] - a[i])) closest = j;
        }
        map.set(n, rgb(main[closest]));
      });
    }
    const shades = family(shade, anc[2], mainIdx, 0.45);
    for (const [n, c] of shades) {
      const l = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
      map.set(n, c.map(v => Math.round((v + l) / 2)));
    }
    return map;
  }

  function load(relPath) {
    const src = relPath.startsWith('assets/') ? relPath : 'assets/' + relPath;
    if (!images.has(src)) {
      images.set(src, new Promise((resolve, reject) => {
        const image = new Image();
        image.onload = () => resolve(image);
        image.onerror = () => {
          images.delete(src);
          reject(new Error('Could not load ' + src));
        };
        image.src = src;
      }));
    }
    return images.get(src);
  }

  async function render(look, viewOrFolder = 'front') {
    const folder = folderForView(look, viewOrFolder);
    const cacheId = lookKey(look, folder);
    if (compositeCache.has(cacheId)) return compositeCache.get(cacheId);
    if (inFlight.has(cacheId)) return inFlight.get(cacheId);

    const task = (async () => {
      const cf = charFolder(look.body);
      const base = `player-assets/${cf}/${folder}`;
      const skinPath = `${base}/skin/${look.skin || 1}.png`;
      const clothesPath = [...files].find(f => f.startsWith(`${base}/clothes/`) && f.endsWith('.png')) || null;
      const altHairPath = `${base}/hair_1tone/${look.hair || 1}.png`;
      const wantOneTone = !look.twoTone && files.has(altHairPath);
      const hairPath = wantOneTone ? altHairPath : `${base}/hair/${look.hair || 1}.png`;

      const [body, outfit, head] = await Promise.all([
        load(skinPath),
        clothesPath ? load(clothesPath) : Promise.resolve(null),
        load(hairPath),
      ]);

      const canvas = document.createElement('canvas');
      canvas.width = body.width;
      canvas.height = body.height;
      const ctx = canvas.getContext('2d');
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(body, 0, 0);
      if (outfit) ctx.drawImage(outfit, 0, 0);

      const mainIdx = parseInt(look.main, 10) || 0;
      const secIdx = parseInt(look.secondary, 10) || 0;
      const needRemap = (mainIdx > 0) || (look.twoTone && secIdx > 0) || (!look.twoTone && !wantOneTone);

      if (needRemap && A) {
        const layer = document.createElement('canvas');
        layer.width = head.width;
        layer.height = head.height;
        const lc = layer.getContext('2d');
        lc.imageSmoothingEnabled = false;
        lc.drawImage(head, 0, 0);
        try {
          const pixels = lc.getImageData(0, 0, layer.width, layer.height);
          const map = hairMap(look, wantOneTone);
          const key = tableKey(look.body);
          const keep = (A.KEEP && A.KEEP[key] && A.KEEP[key][look.hair || 1] && A.KEEP[key][look.hair || 1][folder]) || [];
          const tblMain = (A.TABLE && A.TABLE[key] && A.TABLE[key][look.hair || 1] && A.TABLE[key][look.hair || 1][0]) || [];
          const mainColors = new Set(tblMain);
          for (let i = 0; i < pixels.data.length; i += 4) {
            if (!pixels.data[i + 3]) continue;
            const n = (pixels.data[i] << 16) | (pixels.data[i + 1] << 8) | pixels.data[i + 2];
            const x = (i / 4) % layer.width;
            const y = Math.floor(i / 4 / layer.width);
            if (keep.some(([rx, ry, w, h]) => x >= rx && x < rx + w && y >= ry && y < ry + h) && !mainColors.has(n)) continue;
            const c = map.get(n);
            if (c) {
              pixels.data[i] = c[0];
              pixels.data[i + 1] = c[1];
              pixels.data[i + 2] = c[2];
            }
          }
          lc.putImageData(pixels, 0, 0);
        } catch (e) {
          // Graceful file:// tainted-canvas fallback: keep unmodified hair layer
        }
        ctx.drawImage(layer, 0, 0);
      } else {
        ctx.drawImage(head, 0, 0);
      }

      compositeCache.set(cacheId, canvas);
      return canvas;
    })();

    inFlight.set(cacheId, task);
    try {
      return await task;
    } finally {
      inFlight.delete(cacheId);
    }
  }

  // Synchronous lookup for 60fps canvas loops; triggers background render & callback if not ready yet.
  function getCached(look, viewOrFolder, onReady) {
    if (!look) return null;
    const folder = folderForView(look, viewOrFolder);
    const cacheId = lookKey(look, folder);
    const hit = compositeCache.get(cacheId);
    if (hit) return hit;
    render(look, folder).then((cv) => { if (onReady) onReady(cv); }, () => {});
    return null;
  }

  function clearCache() {
    compositeCache.clear();
  }

  return { render, getCached, clearCache, load, folderForView };
})();
