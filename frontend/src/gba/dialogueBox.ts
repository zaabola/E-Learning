import type { LanguageCode, SpeakerRole } from "../types/educast";
import { DIALOGUE_BOX_H, DIALOGUE_BOX_Y, GBA_WIDTH, UI_PALETTE as U } from "./palette";

/**
 * Authentic 9-Slice GBA RPG Dialogue Box (bottom 48px of 240x160 viewport)
 * Features:
 *   - Double pixel border with rounded inner corners & #181828 outline
 *   - Floating speaker nameplate tab above top-left edge
 *   - Warm off-white #F8F8F8 interior with 1px #D0D0D8 drop shadow under text
 *   - Typewriter character-by-character text wrapping + bouncing ▼ pixel cursor
 *   - Native RTL layout when language === "ar"
 */
export function drawGbaDialogueBox(
  ctx: CanvasRenderingContext2D,
  opts: {
    speaker: SpeakerRole;
    speakerLabel: string;
    visibleText: string;
    isComplete: boolean;
    language: LanguageCode;
    tick: number;
  }
): void {
  const x = 4;
  const y = DIALOGUE_BOX_Y;
  const w = GBA_WIDTH - 8; // 232px
  const h = DIALOGUE_BOX_H - 3; // 45px

  // 1. Floating Speaker Nameplate Tab above top-left edge
  const tabW = 68;
  const tabH = 12;
  const tabX = opts.language === "ar" ? x + w - tabW - 6 : x + 6;
  const tabY = y - tabH + 1;

  ctx.fillStyle = U.outline;
  ctx.fillRect(tabX + 1, tabY, tabW - 2, 1);
  ctx.fillRect(tabX, tabY + 1, tabW, tabH);

  const tabBg = opts.speaker === "teacher" ? U.teacherTab : U.studentTab;
  const tabHi = opts.speaker === "teacher" ? U.teacherTabHi : U.studentTabHi;
  ctx.fillStyle = tabBg;
  ctx.fillRect(tabX + 1, tabY + 1, tabW - 2, tabH - 1);
  ctx.fillStyle = tabHi;
  ctx.fillRect(tabX + 1, tabY + 1, tabW - 2, 2);

  // Speaker tab text
  ctx.save();
  ctx.font = 'bold 6px "Press Start 2P", monospace';
  ctx.textBaseline = "top";
  ctx.textAlign = "center";
  ctx.fillStyle = U.outline;
  ctx.fillText(opts.speakerLabel, tabX + tabW / 2 + 1, tabY + 4);
  ctx.fillStyle = U.bgCream;
  ctx.fillText(opts.speakerLabel, tabX + tabW / 2, tabY + 3);
  ctx.restore();

  // 2. 9-Slice Double-Bordered RPG Box
  // Outer 1px #181828 outline (rounded 1px corners)
  ctx.fillStyle = U.outline;
  ctx.fillRect(x + 2, y, w - 4, 1);
  ctx.fillRect(x + 1, y + 1, w - 2, 1);
  ctx.fillRect(x, y + 2, w, h - 4);
  ctx.fillRect(x + 1, y + h - 2, w - 2, 1);
  ctx.fillRect(x + 2, y + h - 1, w - 4, 1);

  // Colored GBA outer rim
  ctx.fillStyle = U.outerFrame;
  ctx.fillRect(x + 2, y + 1, w - 4, h - 2);
  ctx.fillRect(x + 1, y + 2, w - 2, h - 4);
  // Top rim highlight
  ctx.fillStyle = U.outerLight;
  ctx.fillRect(x + 3, y + 1, w - 6, 1);

  // Inner rounded corner border
  ctx.fillStyle = U.innerBorder;
  ctx.fillRect(x + 5, y + 3, w - 10, h - 6);
  ctx.fillRect(x + 4, y + 4, w - 8, h - 8);

  // Warm off-white interior (#F8F8F8)
  ctx.fillStyle = U.bgCream;
  ctx.fillRect(x + 6, y + 4, w - 12, h - 8);
  ctx.fillRect(x + 5, y + 5, w - 10, h - 10);

  // 3. Dialogue Typography (auto-wrapping up to 3 crisp lines, showing latest window)
  const isRtl = opts.language === "ar";
  ctx.save();
  ctx.textBaseline = "top";
  ctx.textAlign = isRtl ? "right" : "left";
  ctx.font = isRtl
    ? 'bold 9px "Tahoma", "Segoe UI", sans-serif'
    : '6px "Press Start 2P", monospace';

  const maxLineWidth = w - 26;
  const lines = wrapText(ctx, opts.visibleText, maxLineWidth);
  // Show the most recent 3 lines (classic RPG scrolling dialogue window)
  const displayLines = lines.slice(-3);
  const startX = isRtl ? x + w - 12 : x + 10;
  const lineH = isRtl ? 11 : 10;

  displayLines.forEach((line, i) => {
    const ly = y + 8 + i * lineH;
    // 1px retro drop shadow (#D0D0D8)
    ctx.fillStyle = U.textShadow;
    ctx.fillText(line, startX + 1, ly + 1);
    ctx.fillStyle = U.textMain;
    ctx.fillText(line, startX, ly);
  });
  ctx.restore();

  // 4. Bouncing Triangular Pixel Cursor (▼) at bottom-right corner
  const bounce = Math.floor(opts.tick / 4) % 2;
  const cx = isRtl ? x + 10 : x + w - 15;
  const cy = y + h - 11 + bounce;
  ctx.fillStyle = U.outline;
  ctx.fillRect(cx - 1, cy - 1, 9, 2);
  ctx.fillRect(cx, cy + 1, 7, 1);
  ctx.fillRect(cx + 1, cy + 2, 5, 1);
  ctx.fillRect(cx + 2, cy + 3, 3, 1);
  ctx.fillRect(cx + 3, cy + 4, 1, 1);

  ctx.fillStyle = opts.isComplete ? U.cursorRed : U.outerFrame;
  ctx.fillRect(cx, cy, 7, 1);
  ctx.fillRect(cx + 1, cy + 1, 5, 1);
  ctx.fillRect(cx + 2, cy + 2, 3, 1);
  ctx.fillRect(cx + 3, cy + 3, 1, 1);
}

function wrapText(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxWidth: number
): string[] {
  const words = text.split(/\s+/).filter(Boolean);
  if (words.length === 0) return [];
  const lines: string[] = [];
  let current = words[0];

  for (let i = 1; i < words.length; i++) {
    const candidate = `${current} ${words[i]}`;
    if (ctx.measureText(candidate).width <= maxWidth) {
      current = candidate;
    } else {
      lines.push(current);
      current = words[i];
    }
  }
  lines.push(current);
  return lines;
}
