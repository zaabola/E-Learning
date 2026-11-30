import { GBA_WIDTH, DIALOGUE_BOX_Y, ROOM_PALETTE as P } from "./palette";

/**
 * Renders the 3/4 top-down GBA classroom/study stage on a strict 16x16 pixel tile grid
 * covering y = 0..111 (7 rows x 15 cols = 240x112 pixels), leaving the bottom 48px
 * exclusively for the 9-slice RPG dialogue box.
 */
export function drawClassroomTilemap(
  ctx: CanvasRenderingContext2D,
  tick: number,
  activeFormulaHint: boolean
): void {
  // 1. Back Wall Tiles (rows 0..2 => y = 0..47)
  for (let ty = 0; ty < 3; ty++) {
    for (let tx = 0; tx < 15; tx++) {
      const x = tx * 16;
      const y = ty * 16;
      // Base cream plaster wall
      ctx.fillStyle = ty === 0 ? P.wallShade : P.wallCream;
      ctx.fillRect(x, y, 16, 16);
      // Subtle vertical wallpaper stripe
      ctx.fillStyle = P.wallShade;
      ctx.fillRect(x + 7, y, 1, 16);

      // Wooden wainscoting molding on row 2 (y = 32..47)
      if (ty === 2) {
        ctx.fillStyle = P.umberOutline;
        ctx.fillRect(x, y + 3, 16, 1);
        ctx.fillStyle = P.wainscot;
        ctx.fillRect(x, y + 4, 16, 11);
        ctx.fillStyle = P.wainscotDark;
        ctx.fillRect(x + 2, y + 6, 12, 7);
        ctx.fillStyle = P.wainscot;
        ctx.fillRect(x + 3, y + 7, 10, 5);
        ctx.fillStyle = P.umberOutline;
        ctx.fillRect(x, y + 15, 16, 1);
      }
    }
  }

  // 2. Warm Wooden Floorboard Tiles (rows 3..6 => y = 48..111)
  for (let ty = 3; ty < 7; ty++) {
    for (let tx = 0; tx < 15; tx++) {
      const x = tx * 16;
      const y = ty * 16;
      drawWoodFloorTile(ctx, x, y, (tx + ty) % 2 === 0);
    }
  }

  // Subtle drop shadow directly under back wall
  ctx.fillStyle = P.woodShadow;
  ctx.fillRect(0, 48, GBA_WIDTH, 2);

  // 3. Left Bookshelf (cols 0..2, rows 0..2 => x = 4..48, y = 4..49)
  drawBookshelf(ctx, 6, 6);

  // 4. Center Slate-Green Chalkboard (x = 64..168, y = 6..42)
  drawChalkboard(ctx, 64, 6, 104, 34, tick, activeFormulaHint);

  // 5. Right Classroom Window with Dithered Sunlight Beams (x = 184..232, y = 6..38)
  drawWindowAndSunbeams(ctx, 184, 6);

  // 6. Potted Plant near left bookshelf (x = 12, y = 52)
  drawPottedPlant(ctx, 12, 52);

  // 7. Teacher's Study Podium / Desk (centered background prop behind speaking plane)
  drawStudyDesk(ctx, 96, 56);
}

function drawWoodFloorTile(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  alt: boolean
): void {
  // 4 horizontal oak planks per 16x16 tile
  const shades = alt
    ? [P.woodMid, P.woodLight, P.woodMid, P.woodLight]
    : [P.woodLight, P.woodMid, P.woodLight, P.woodMid];

  for (let p = 0; p < 4; p++) {
    const py = y + p * 4;
    ctx.fillStyle = shades[p];
    ctx.fillRect(x, py, 16, 3);
    // Plank seam
    ctx.fillStyle = P.woodDark;
    ctx.fillRect(x, py + 3, 16, 1);
    // Staggered vertical plank joint
    const jointX = x + ((p * 5 + (alt ? 3 : 10)) % 14) + 1;
    ctx.fillRect(jointX, py, 1, 3);
    // Warm wood highlight pixel
    ctx.fillStyle = P.woodHi;
    ctx.fillRect(x + ((p * 3 + 2) % 12), py, 3, 1);
  }
}

function drawBookshelf(ctx: CanvasRenderingContext2D, x: number, y: number): void {
  const w = 44;
  const h = 44;
  // Outer 1px dark umber outline
  ctx.fillStyle = P.umberOutline;
  ctx.fillRect(x, y, w, h);
  ctx.fillStyle = P.woodDark;
  ctx.fillRect(x + 1, y + 1, w - 2, h - 2);
  ctx.fillStyle = P.woodMid;
  ctx.fillRect(x + 1, y + 1, w - 2, 2);

  const bookColors = [P.bookRed, P.bookBlue, P.bookGold, P.bookGreen, P.bookRed, P.bookBlue, P.bookGold];

  // 3 shelves of colorful pixel books
  for (let shelf = 0; shelf < 3; shelf++) {
    const sy = y + 4 + shelf * 13;
    ctx.fillStyle = P.woodShadow;
    ctx.fillRect(x + 3, sy, w - 6, 10);

    let bx = x + 4;
    for (let b = 0; b < 7; b++) {
      const bw = b % 3 === 0 ? 4 : 5;
      const bh = 8 + ((b + shelf) % 2);
      if (bx + bw > x + w - 4) break;
      ctx.fillStyle = P.umberOutline;
      ctx.fillRect(bx, sy + (10 - bh), bw, bh);
      ctx.fillStyle = bookColors[(b + shelf * 2) % bookColors.length];
      ctx.fillRect(bx + 1, sy + (10 - bh) + 1, bw - 2, bh - 1);
      // Spine highlight
      ctx.fillStyle = P.wallCream;
      ctx.fillRect(bx + 1, sy + (10 - bh) + 2, bw - 2, 1);
      bx += bw;
    }

    // Shelf board
    ctx.fillStyle = P.woodLight;
    ctx.fillRect(x + 2, sy + 10, w - 4, 2);
    ctx.fillStyle = P.umberOutline;
    ctx.fillRect(x + 2, sy + 12, w - 4, 1);
  }
}

function drawChalkboard(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  tick: number,
  activeFormulaHint: boolean
): void {
  // Wooden frame
  ctx.fillStyle = P.umberOutline;
  ctx.fillRect(x, y, w, h);
  ctx.fillStyle = P.woodMid;
  ctx.fillRect(x + 1, y + 1, w - 2, h - 2);
  ctx.fillStyle = P.woodLight;
  ctx.fillRect(x + 1, y + 1, w - 2, 1);

  // Slate green surface
  ctx.fillStyle = P.boardDark;
  ctx.fillRect(x + 3, y + 3, w - 6, h - 7);
  ctx.fillStyle = P.boardMid;
  ctx.fillRect(x + 4, y + 4, w - 8, h - 9);

  // Chalk diagrams (pixel curve + DAG nodes + math notation)
  ctx.fillStyle = P.boardChalk;
  // Coordinate axes on left side
  ctx.fillRect(x + 10, y + 8, 1, 16);
  ctx.fillRect(x + 10, y + 23, 24, 1);
  // Parabolic loss curve pixels
  const curvePts = [
    [13, 10], [15, 13], [17, 17], [19, 20], [21, 21],
    [23, 20], [25, 17], [27, 13], [29, 10],
  ];
  for (const [dx, dy] of curvePts) {
    ctx.fillRect(x + dx, y + dy, 2, 1);
  }

  // Mini Knowledge Graph DAG on right side of chalkboard
  const pulse = activeFormulaHint && Math.floor(tick / 6) % 2 === 0;
  ctx.fillStyle = pulse ? P.sunBeam : P.boardChalk;
  // 3 pixel nodes + connecting edges
  ctx.fillRect(x + 50, y + 10, 6, 4);
  ctx.fillRect(x + 68, y + 8, 6, 4);
  ctx.fillRect(x + 68, y + 18, 6, 4);
  ctx.fillRect(x + 84, y + 13, 7, 5);
  // Connector pixels
  ctx.fillRect(x + 56, y + 11, 12, 1);
  ctx.fillRect(x + 56, y + 13, 4, 1);
  ctx.fillRect(x + 60, y + 15, 4, 1);
  ctx.fillRect(x + 64, y + 18, 4, 1);
  ctx.fillRect(x + 74, y + 10, 10, 1);
  ctx.fillRect(x + 74, y + 19, 10, 1);

  // Chalk dust lines
  ctx.fillStyle = "#90B8A0";
  ctx.fillRect(x + 46, y + 25, 44, 1);

  // Chalk tray + white chalk stick & red eraser
  ctx.fillStyle = P.woodLight;
  ctx.fillRect(x + 6, y + h - 4, w - 12, 2);
  ctx.fillStyle = P.boardChalk;
  ctx.fillRect(x + 16, y + h - 5, 6, 2);
  ctx.fillStyle = P.bookRed;
  ctx.fillRect(x + 78, y + h - 6, 8, 3);
}

function drawWindowAndSunbeams(ctx: CanvasRenderingContext2D, x: number, y: number): void {
  const w = 46;
  const h = 32;
  ctx.fillStyle = P.umberOutline;
  ctx.fillRect(x, y, w, h);
  ctx.fillStyle = P.woodLight;
  ctx.fillRect(x + 1, y + 1, w - 2, h - 2);

  // Sky panes
  ctx.fillStyle = P.skyMid;
  ctx.fillRect(x + 3, y + 3, w - 6, h - 6);
  ctx.fillStyle = P.skyLight;
  ctx.fillRect(x + 3, y + 3, w - 6, 12);

  // Diagonal glass reflection
  ctx.fillStyle = "#F8F8F8";
  for (let i = 0; i < 8; i++) {
    ctx.fillRect(x + 8 + i, y + 5 + i, 2, 1);
    ctx.fillRect(x + 28 + i, y + 5 + i, 2, 1);
  }

  // Mullion crossbars
  ctx.fillStyle = P.woodMid;
  ctx.fillRect(x + w / 2 - 1, y + 2, 2, h - 4);
  ctx.fillRect(x + 2, y + h / 2 - 1, w - 4, 2);

  // Authentic 2-tone checkerboard dithered sunlight beam across floorboards
  ctx.fillStyle = P.sunBeam;
  for (let sy = 48; sy < DIALOGUE_BOX_Y; sy++) {
    const shift = Math.floor((sy - 48) * 0.45);
    const startX = Math.max(148, x - 6 - shift);
    const endX = Math.min(GBA_WIDTH - 2, x + w - 4 - shift);
    for (let sx = startX; sx < endX; sx++) {
      // Sparse 2-tone GBA dithering pattern (every 2x2 diagonal pixel)
      if ((sx + sy) % 3 === 0 && (sx % 2 === 0 || sy % 2 === 0)) {
        ctx.fillRect(sx, sy, 1, 1);
      }
    }
  }
}

function drawPottedPlant(ctx: CanvasRenderingContext2D, x: number, y: number): void {
  // Ground shadow
  ctx.fillStyle = P.woodShadow;
  ctx.fillRect(x + 2, y + 20, 14, 3);
  // Terracotta pot
  ctx.fillStyle = P.umberOutline;
  ctx.fillRect(x + 3, y + 11, 12, 10);
  ctx.fillStyle = P.potMid;
  ctx.fillRect(x + 4, y + 12, 10, 8);
  ctx.fillStyle = P.potDark;
  ctx.fillRect(x + 11, y + 12, 3, 8);
  ctx.fillStyle = P.umberOutline;
  ctx.fillRect(x + 2, y + 10, 14, 3);
  ctx.fillStyle = P.potMid;
  ctx.fillRect(x + 3, y + 11, 12, 1);

  // Pixel foliage clusters
  const leaves: Array<[number, number, number, number, string]> = [
    [x + 4, y + 3, 10, 8, P.umberOutline],
    [x + 5, y + 4, 8, 6, P.leafDark],
    [x + 2, y + 5, 6, 5, P.leafMid],
    [x + 10, y + 4, 6, 5, P.leafMid],
    [x + 6, y + 1, 6, 6, P.leafHi],
    [x + 4, y + 6, 3, 2, P.leafHi],
  ];
  for (const [lx, ly, lw, lh, col] of leaves) {
    ctx.fillStyle = col;
    ctx.fillRect(lx, ly, lw, lh);
  }
}

function drawStudyDesk(ctx: CanvasRenderingContext2D, x: number, y: number): void {
  const w = 48;
  const h = 18;
  // Floor shadow
  ctx.fillStyle = P.woodShadow;
  ctx.fillRect(x + 2, y + h, w - 4, 3);
  // Desk body
  ctx.fillStyle = P.umberOutline;
  ctx.fillRect(x, y, w, h);
  // Top surface (3/4 perspective)
  ctx.fillStyle = P.woodHi;
  ctx.fillRect(x + 1, y + 1, w - 2, 7);
  ctx.fillStyle = P.woodLight;
  ctx.fillRect(x + 1, y + 7, w - 2, 2);
  // Front panel
  ctx.fillStyle = P.woodDark;
  ctx.fillRect(x + 1, y + 9, w - 2, h - 10);
  ctx.fillStyle = P.woodMid;
  ctx.fillRect(x + 4, y + 11, w - 8, 5);
  // Open notebook on desk
  ctx.fillStyle = P.navyOutline;
  ctx.fillRect(x + 16, y + 2, 14, 6);
  ctx.fillStyle = "#F8F8F8";
  ctx.fillRect(x + 17, y + 3, 5, 4);
  ctx.fillRect(x + 23, y + 3, 6, 4);
  // Mini retro desk mic
  ctx.fillStyle = P.navyOutline;
  ctx.fillRect(x + 35, y - 3, 5, 7);
  ctx.fillStyle = "#90A0B0";
  ctx.fillRect(x + 36, y - 2, 3, 3);
  ctx.fillStyle = "#D84838";
  ctx.fillRect(x + 37, y + 2, 1, 1);
}
