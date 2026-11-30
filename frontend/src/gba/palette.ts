/**
 * Authentic 15-bit GBA RGB Color Palettes (5 bits per channel => multiples of 8).
 * Enforces:
 *   - Max 16 colors per sprite palette (index 0 = transparent)
 *   - 1px dark-tinted outlines (#181828 deep navy / #241814 dark umber) — zero pure #000000
 *   - Hard cel-shading ramps inspired by 2004 GBA RPG tile & character art
 */

export const GBA_WIDTH = 240;
export const GBA_HEIGHT = 160;
export const DIALOGUE_BOX_Y = 112; // Bottom 48px of 240x160 viewport
export const DIALOGUE_BOX_H = 48;

export const UI_PALETTE = {
  outline: "#181828",      // Deep navy 1px outline
  outerFrame: "#386890",   // Classic GBA slate-blue accent rim
  outerLight: "#6098C0",   // Highlight bevel
  innerBorder: "#90A0B0",  // Inner rounded corner border
  bgCream: "#F8F8F8",      // Warm off-white dialogue background
  textMain: "#282838",     // Crisp dark slate text
  textShadow: "#D0D0D8",   // 1px retro drop shadow
  cursorRed: "#D84838",    // Bouncing triangular cursor
  cursorLight: "#F88868",
  teacherTab: "#983838",   // Teacher warm burgundy nameplate
  teacherTabHi: "#C85848",
  studentTab: "#285888",   // Student cool indigo nameplate
  studentTabHi: "#4880B8",
} as const;

export const ROOM_PALETTE = {
  umberOutline: "#241814",
  navyOutline: "#181828",
  // Wooden floorboard ramp (3/4 RPG warm oak)
  woodDark: "#805030",
  woodMid: "#A87048",
  woodLight: "#C89060",
  woodHi: "#E0B078",
  woodShadow: "#603820",
  // Wall & trim
  wallCream: "#E8E0C8",
  wallShade: "#D0C8A8",
  wainscot: "#986840",
  wainscotDark: "#704828",
  // Chalkboard
  boardDark: "#204838",
  boardMid: "#286048",
  boardChalk: "#E8F0E8",
  // Bookshelf books
  bookRed: "#C04038",
  bookBlue: "#3868A8",
  bookGreen: "#388850",
  bookGold: "#D8A030",
  // Window & sunlight
  skyLight: "#A8E0F8",
  skyMid: "#78C0E8",
  sunBeam: "#F8F0B8",
  // Potted plant
  leafDark: "#286838",
  leafMid: "#409848",
  leafHi: "#70C058",
  potMid: "#B85838",
  potDark: "#803820",
} as const;

/**
 * Character 1 (The Teacher) — Strict 15-color + transparent (16 total) GBA sprite palette.
 * Uses #241814 dark umber outline for warm mentor readability.
 */
export const TEACHER_PALETTE: Record<string, string> = {
  ".": "",            // 0: transparent
  "o": "#241814",     // 1: 1px dark umber outline
  "h": "#483028",     // 2: chestnut hair base
  "H": "#705040",     // 3: hair highlight
  "g": "#C0C0C8",     // 4: silver temple streak / glasses rim
  "s": "#F8D0A8",     // 5: warm skin base
  "S": "#D8A078",     // 6: skin cel-shadow
  "e": "#181828",     // 7: eyes / pupils
  "w": "#F8F8F0",     // 8: crisp shirt collar / chalk / eye gleam
  "j": "#883038",     // 9: burgundy tweed jacket mid
  "J": "#B04848",     // 10: jacket highlight
  "k": "#582028",     // 11: jacket deep shadow
  "t": "#308888",     // 12: teal tie / pocket accent
  "p": "#384050",     // 13: charcoal trousers
  "b": "#583820",     // 14: leather shoes / belt
  "m": "#C85850",     // 15: mouth interior (speaking)
};

/**
 * Character 2 (The Curious Student) — Strict 15-color + transparent (16 total) GBA sprite palette.
 * Uses #181828 deep navy outline for crisp energetic contrast.
 */
export const STUDENT_PALETTE: Record<string, string> = {
  ".": "",            // 0: transparent
  "o": "#181828",     // 1: 1px deep navy outline
  "h": "#283048",     // 2: tousled dark-indigo hair
  "H": "#485878",     // 3: hair highlight
  "s": "#F8D8B0",     // 4: skin base
  "S": "#D8A880",     // 5: skin cel-shadow
  "e": "#181828",     // 6: expressive eyes
  "w": "#F8F8F8",     // 7: eye glint / tee trim / sneakers
  "c": "#3068A8",     // 8: cobalt varsity jacket base
  "C": "#5090D0",     // 9: jacket highlight
  "d": "#204070",     // 10: jacket shadow
  "a": "#F0A830",     // 11: amber scarf / accent
  "A": "#C07820",     // 12: amber shadow
  "p": "#404858",     // 13: denim trousers
  "r": "#B05830",     // 14: satchel strap
  "m": "#D05858",     // 15: mouth interior (speaking)
};
