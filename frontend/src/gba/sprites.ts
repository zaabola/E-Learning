import type { EmoteKind, EmotionTag } from "../types/educast";
import { ROOM_PALETTE, STUDENT_PALETTE, TEACHER_PALETTE } from "./palette";

/**
 * Programmatic 16-bit GBA Sprite Engine (100% Original IP).
 * Renders two distinct 24x38 pixel-art RPG characters (with 1px dark-tinted outlines,
 * strict <=16-color palettes, cel-shading, breath bob, randomized eye-blink,
 * 3-frame audio-reactive mouth lip-sync, gesture overlays, and 2-frame emote bubbles).
 */

const TEACHER_BASE: string[] = [
  "........oooooooo........",
  "......oohHhhhhHhoo......",
  ".....ohHHhhhhhhHHho.....",
  "....oohhhhhhhHhhhhoo....",
  "....ogghhhhhhhhhhggo....",
  "....osssssssssssssso....",
  "....osogggosssogggso....",
  "....osoewgosssogweso....",
  "....osogggosssogggso....",
  "....ossssssSssssssso....",
  ".....osssssssSsssso.....",
  "......osssssssssso......",
  ".......ooSSssSSoo.......",
  "......oowwottowwoo......",
  "....oojjwwottowwjjoo....",
  "...oJJjjjoottoojjjJJo...",
  "...oJJjjjjottojjjjJJo...",
  "..ooJjjjjjottojjjjjJoo..",
  "..oJjjjjjkottokjjjjjJo..",
  "..oJjjjjjkottokjjjjjJo..",
  "..oJjjjjjkottokjjjjjJo..",
  "..okjjjjjkottokjjjjjko..",
  "..osSjjjjkottokjjjjSso..",
  "..ossokkkkkttkkkkkosso..",
  "...oo.okkkbbbbkkko.oo...",
  "......oppppppppppo......",
  "......oppppooppppo......",
  "......oppppooppppo......",
  "......oppppooppppo......",
  "......oppppooppppo......",
  "......oppppooppppo......",
  "......obbbboobbbbo......",
  ".....oobbbboobbbboo.....",
  ".....oooooooooooooo.....",
];

const STUDENT_BASE: string[] = [
  ".......oooooooooo.......",
  ".....oohHHhhhhHHhoo.....",
  "....ohHHhhhhhhhhHHho....",
  "...oohhhHhhhhhhhhhhoo...",
  "...ohhHhhhhhhhhhhHhho...",
  "...ooohsssssssssshooo...",
  "....osssssssssssssso....",
  "....ossoewssssweosso....",
  "....ossoeesssseessso....",
  "....osssssssssssssso....",
  ".....ossssssSssssso.....",
  "......osssssssssso......",
  ".....ooaaaaaaaaaaoo.....",
  "....oaaAAaaaaaAAaaao....",
  "...ooCCccaaAAaaccCCoo...",
  "..oCCccccrraaaccccCCo...",
  "..oCcccccrraaccccccCo...",
  "..oCccccccrraccccccCo...",
  "..oCcccccccraccccccCo...",
  "..odcccccccrccccccdo....",
  "..odcccccccrccccccdo....",
  "..osSdcccccrccccdSso....",
  "..ossodddccrccdddosso...",
  "...oo.oddddddddddo.oo...",
  "......oppppppppppo......",
  "......oppppooppppo......",
  "......oppppooppppo......",
  "......oppppooppppo......",
  "......oppppooppppo......",
  "......oppppooppppo......",
  "......owwwwoowwwwo......",
  ".....oowccwoowccwoo.....",
  ".....oooooooooooooo.....",
];

export interface CharacterRenderState {
  isSpeaking: boolean;
  mouthFrame: 0 | 1 | 2; // 0 = closed, 1 = half-open, 2 = open (from Web Audio RMS)
  isBlinking: boolean;
  breathOffsetY: 0 | 1;  // 1px vertical breath bob every 600ms
  emotion: EmotionTag;
  tick: number;
  emote?: EmoteKind;
}

function drawSpriteGrid(
  ctx: CanvasRenderingContext2D,
  grid: string[],
  palette: Record<string, string>,
  x: number,
  y: number,
  flipX = false
): void {
  const width = grid[0]?.length || 0;
  for (let row = 0; row < grid.length; row++) {
    const line = grid[row];
    for (let col = 0; col < line.length; col++) {
      const ch = line[col];
      const color = palette[ch];
      if (!color) continue;
      const drawX = flipX ? x + (width - 1 - col) : x + col;
      ctx.fillStyle = color;
      ctx.fillRect(drawX, y + row, 1, 1);
    }
  }
}

export function drawTeacherSprite(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  state: CharacterRenderState
): void {
  const P = TEACHER_PALETTE;
  const dy = state.breathOffsetY;

  // Ground oval shadow
  ctx.fillStyle = ROOM_PALETTE.woodShadow;
  ctx.fillRect(x + 4, y + 33, 16, 3);
  ctx.fillRect(x + 6, y + 32, 12, 1);

  drawSpriteGrid(ctx, TEACHER_BASE, P, x, y + dy, false);

  // Eye blink overlay (closes eyes cleanly over glasses row)
  if (state.isBlinking) {
    ctx.fillStyle = P["s"];
    ctx.fillRect(x + 7, y + dy + 7, 2, 1);
    ctx.fillRect(x + 15, y + dy + 7, 2, 1);
    ctx.fillStyle = P["o"];
    ctx.fillRect(x + 7, y + dy + 7, 2, 1);
    ctx.fillRect(x + 15, y + dy + 7, 2, 1);
  }

  // 3-frame audio-reactive mouth overlay (row 10..11)
  if (state.mouthFrame === 0) {
    ctx.fillStyle = P["o"];
    ctx.fillRect(x + 10, y + dy + 10, 4, 1);
  } else if (state.mouthFrame === 1) {
    ctx.fillStyle = P["o"];
    ctx.fillRect(x + 10, y + dy + 10, 4, 2);
    ctx.fillStyle = P["m"];
    ctx.fillRect(x + 11, y + dy + 10, 2, 1);
  } else {
    ctx.fillStyle = P["o"];
    ctx.fillRect(x + 9, y + dy + 10, 6, 3);
    ctx.fillStyle = P["m"];
    ctx.fillRect(x + 10, y + dy + 11, 4, 1);
    ctx.fillStyle = P["w"];
    ctx.fillRect(x + 10, y + dy + 10, 4, 1);
  }

  // Explaining hand gesture with chalk pointer when Teacher is speaking
  if (state.isSpeaking) {
    const raise = Math.floor(state.tick / 3) % 2;
    const gx = x + 21;
    const gy = y + dy + 15 - raise;
    ctx.fillStyle = P["o"];
    ctx.fillRect(gx, gy, 5, 5);
    ctx.fillStyle = P["J"];
    ctx.fillRect(gx + 1, gy + 1, 2, 3);
    ctx.fillStyle = P["s"];
    ctx.fillRect(gx + 3, gy + 1, 2, 2);
    // White chalk pointer tip
    ctx.fillStyle = P["o"];
    ctx.fillRect(gx + 5, gy - 2, 2, 4);
    ctx.fillStyle = P["w"];
    ctx.fillRect(gx + 5, gy - 2, 1, 3);
  }

  if (state.emote) {
    drawEmoteBubble(ctx, x + 5, y - 16, state.emote, state.tick);
  }
}

export function drawStudentSprite(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  state: CharacterRenderState
): void {
  const P = STUDENT_PALETTE;
  const dy = state.breathOffsetY;

  // Ground shadow
  ctx.fillStyle = ROOM_PALETTE.woodShadow;
  ctx.fillRect(x + 4, y + 32, 16, 3);
  ctx.fillRect(x + 6, y + 31, 12, 1);

  drawSpriteGrid(ctx, STUDENT_BASE, P, x, y + dy, false);

  // Eye blink overlay
  if (state.isBlinking) {
    ctx.fillStyle = P["s"];
    ctx.fillRect(x + 7, y + dy + 7, 2, 2);
    ctx.fillRect(x + 14, y + dy + 7, 2, 2);
    ctx.fillStyle = P["o"];
    ctx.fillRect(x + 7, y + dy + 8, 2, 1);
    ctx.fillRect(x + 14, y + dy + 8, 2, 1);
  }

  // 3-frame audio-reactive mouth overlay
  if (state.mouthFrame === 0) {
    ctx.fillStyle = P["o"];
    ctx.fillRect(x + 10, y + dy + 10, 4, 1);
  } else if (state.mouthFrame === 1) {
    ctx.fillStyle = P["o"];
    ctx.fillRect(x + 10, y + dy + 10, 4, 2);
    ctx.fillStyle = P["m"];
    ctx.fillRect(x + 11, y + dy + 10, 2, 1);
  } else {
    ctx.fillStyle = P["o"];
    ctx.fillRect(x + 9, y + dy + 10, 6, 3);
    ctx.fillStyle = P["m"];
    ctx.fillRect(x + 10, y + dy + 11, 4, 1);
    ctx.fillStyle = P["w"];
    ctx.fillRect(x + 10, y + dy + 10, 4, 1);
  }

  // Thinking pose (hand raised near chin) or curious excited gesture
  if (state.emotion === "thinking" && !state.isSpeaking) {
    ctx.fillStyle = P["o"];
    ctx.fillRect(x + 7, y + dy + 11, 4, 4);
    ctx.fillStyle = P["s"];
    ctx.fillRect(x + 8, y + dy + 12, 2, 2);
  } else if (state.isSpeaking) {
    const bob = Math.floor(state.tick / 3) % 2;
    ctx.fillStyle = P["o"];
    ctx.fillRect(x - 2, y + dy + 15 - bob, 4, 5);
    ctx.fillStyle = P["C"];
    ctx.fillRect(x - 1, y + dy + 16 - bob, 2, 3);
    ctx.fillStyle = P["s"];
    ctx.fillRect(x - 1, y + dy + 15 - bob, 2, 2);
  }

  if (state.emote) {
    drawEmoteBubble(ctx, x + 5, y - 16, state.emote, state.tick);
  }
}

/**
 * 2-frame classic GBA RPG Emote Bubble popping above character head
 * Supports: "!", "?", "bulb" (💡), "note" (♪)
 */
export function drawEmoteBubble(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  emote: Exclude<EmoteKind, null>,
  tick: number
): void {
  const bounce = Math.floor(tick / 4) % 2 === 0 ? 0 : -1;
  const by = y + bounce;

  // Rounded 14x13 pixel speech bubble
  ctx.fillStyle = "#181828";
  ctx.fillRect(x + 1, by, 12, 1);
  ctx.fillRect(x, by + 1, 14, 10);
  ctx.fillRect(x + 1, by + 11, 12, 1);
  // Little tail pointing down
  ctx.fillRect(x + 5, by + 12, 4, 2);
  ctx.fillRect(x + 6, by + 14, 2, 1);

  ctx.fillStyle = "#F8F8F8";
  ctx.fillRect(x + 1, by + 1, 12, 10);
  ctx.fillRect(x + 6, by + 11, 2, 2);

  if (emote === "!") {
    ctx.fillStyle = "#D84838";
    ctx.fillRect(x + 6, by + 2, 2, 5);
    ctx.fillRect(x + 6, by + 8, 2, 2);
  } else if (emote === "?") {
    ctx.fillStyle = "#3068A8";
    ctx.fillRect(x + 5, by + 2, 4, 1);
    ctx.fillRect(x + 8, by + 3, 1, 2);
    ctx.fillRect(x + 6, by + 5, 2, 1);
    ctx.fillRect(x + 6, by + 6, 2, 1);
    ctx.fillRect(x + 6, by + 8, 2, 2);
  } else if (emote === "bulb") {
    ctx.fillStyle = "#F0A830";
    ctx.fillRect(x + 5, by + 2, 4, 4);
    ctx.fillStyle = "#F8F0B8";
    ctx.fillRect(x + 6, by + 3, 2, 2);
    ctx.fillStyle = "#607080";
    ctx.fillRect(x + 5, by + 7, 4, 2);
  } else if (emote === "note") {
    ctx.fillStyle = "#309898";
    ctx.fillRect(x + 5, by + 3, 5, 1);
    ctx.fillRect(x + 5, by + 4, 1, 4);
    ctx.fillRect(x + 9, by + 4, 1, 4);
    ctx.fillRect(x + 4, by + 7, 2, 2);
    ctx.fillRect(x + 8, by + 7, 2, 2);
  }
}
