// 100% original procedural pixel-art sprite generator matching src/super_mario_jev/game/sprites.py
// Zero copyrighted assets — exact RGB palette preserved for pure-RGB Vision Box segmentation.

import { TILE_SIZE } from "./config.js";

const rgb = (r, g, b) => `rgb(${r},${g},${b})`;

export const PALETTE = Object.freeze({
  SKY_COLOR: rgb(107, 148, 252),
  CLOUD_WHITE: rgb(242, 248, 255),
  CLOUD_SHADOW: rgb(204, 224, 252),
  HILL_LIGHT: rgb(128, 206, 158),
  HILL_DARK: rgb(98, 174, 130),

  HERO_RED: rgb(232, 34, 34),
  HERO_RED_DARK: rgb(170, 20, 20),
  HERO_BLUE: rgb(42, 92, 224),
  HERO_SKIN: rgb(252, 208, 164),
  HERO_BOOT: rgb(104, 58, 24),
  HERO_GOLD: rgb(252, 220, 64),

  WALKER_PLUM: rgb(158, 38, 138),
  WALKER_PLUM_DARK: rgb(106, 20, 92),
  WALKER_FACE: rgb(246, 226, 194),
  WALKER_DARK: rgb(32, 22, 30),

  SHELL_CYAN: rgb(20, 194, 210),
  SHELL_CYAN_DARK: rgb(12, 128, 146),
  SHELL_BELLY: rgb(248, 214, 92),

  PIPE_GREEN: rgb(34, 180, 56),
  PIPE_LIGHT: rgb(118, 234, 108),
  PIPE_DARK: rgb(14, 108, 30),

  GROUND_BASE: rgb(196, 106, 48),
  GROUND_TOP: rgb(224, 142, 74),
  GROUND_DARK: rgb(112, 52, 22),

  BRICK_BASE: rgb(188, 90, 38),
  BRICK_LIGHT: rgb(218, 124, 68),
  BRICK_MORTAR: rgb(104, 46, 18),

  QBLOCK_GOLD: rgb(248, 196, 36),
  QBLOCK_GOLD_BRIGHT: rgb(255, 214, 62),
  QBLOCK_LIGHT: rgb(255, 232, 118),
  QBLOCK_DARK: rgb(176, 112, 16),

  USED_BASE: rgb(140, 112, 86),
  USED_DARK: rgb(94, 72, 54),

  STAIR_BASE: rgb(156, 136, 116),
  STAIR_LIGHT: rgb(194, 176, 156),
  STAIR_DARK: rgb(100, 84, 70),
  STAIR_OUTLINE: rgb(66, 54, 44),

  POWERUP_ORANGE: rgb(252, 116, 20),
  POWERUP_CREAM: rgb(255, 242, 208),

  COIN_GOLD: rgb(255, 214, 36),
  COIN_SHINE: rgb(255, 246, 168),
  COIN_SHADOW: rgb(196, 136, 16),

  FLAG_POLE: rgb(228, 234, 244),
  FLAG_POLE_SHADE: rgb(130, 140, 156),
  FLAG_ORB: rgb(252, 230, 56),
  FLAG_GREEN: rgb(42, 216, 110),
  FLAG_GREEN_DARK: rgb(20, 130, 62),

  CASTLE_STONE: rgb(172, 162, 154),
  CASTLE_DARK: rgb(106, 98, 92),
  CASTLE_DOOR: rgb(36, 32, 42),
});

function makeCanvas(w, h) {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d");
  ctx.imageSmoothingEnabled = false;
  return [c, ctx];
}

function renderPixelGrid(grid, palette, scale = 2) {
  const h = grid.length;
  const w = grid[0].length;
  const [c, ctx] = makeCanvas(w * scale, h * scale);
  for (let y = 0; y < h; y++) {
    const row = grid[y];
    for (let x = 0; x < w; x++) {
      const col = palette[row[x]];
      if (col) {
        ctx.fillStyle = col;
        ctx.fillRect(x * scale, y * scale, scale, scale);
      }
    }
  }
  return c;
}

function flipCanvasX(src) {
  const [c, ctx] = makeCanvas(src.width, src.height);
  ctx.translate(src.width, 0);
  ctx.scale(-1, 1);
  ctx.drawImage(src, 0, 0);
  return c;
}

function drawBorderRect(ctx, color, w, h, thickness = 2) {
  ctx.fillStyle = color;
  ctx.fillRect(0, 0, w, thickness);
  ctx.fillRect(0, h - thickness, w, thickness);
  ctx.fillRect(0, 0, thickness, h);
  ctx.fillRect(w - thickness, 0, thickness, h);
}

export class SpriteBank {
  constructor() {
    this.ground = this._makeGround();
    this.brick = this._makeBrick();
    this.qblockFrames = [0, 1, 2].map((p) => this._makeQblock(p));
    this.usedBlock = this._makeUsedBlock();
    this.stair = this._makeStair();
    [this.pipeTL, this.pipeTR, this.pipeBL, this.pipeBR] = this._makePipeTiles();

    this.heroSmallRight = [0, 1, 2].map((s) => this._makeHero(false, s, false));
    this.heroSmallLeft = this.heroSmallRight.map(flipCanvasX);
    this.heroSmallJumpR = this._makeHero(false, 2, true);
    this.heroSmallJumpL = flipCanvasX(this.heroSmallJumpR);

    this.heroBigRight = [0, 1, 2].map((s) => this._makeHero(true, s, false));
    this.heroBigLeft = this.heroBigRight.map(flipCanvasX);
    this.heroBigJumpR = this._makeHero(true, 2, true);
    this.heroBigJumpL = flipCanvasX(this.heroBigJumpR);

    this.walkerFrames = [this._makeWalker(0), this._makeWalker(1)];
    this.walkerSquashed = this._makeWalkerSquashed();
    this.shellWalkR = [this._makeShellEnemy(0), this._makeShellEnemy(1)];
    this.shellWalkL = this.shellWalkR.map(flipCanvasX);
    this.shellTucked = this._makeShellTucked();

    this.mushroom = this._makeMushroom();
    this.coinFrames = [0, 1, 2, 3].map((p) => this._makeCoin(p));
  }

  _makeGround() {
    const [c, ctx] = makeCanvas(TILE_SIZE, TILE_SIZE);
    ctx.fillStyle = PALETTE.GROUND_BASE;
    ctx.fillRect(0, 0, TILE_SIZE, TILE_SIZE);
    ctx.fillStyle = PALETTE.GROUND_TOP;
    ctx.fillRect(0, 0, TILE_SIZE, 5);
    ctx.fillStyle = PALETTE.GROUND_DARK;
    ctx.fillRect(0, TILE_SIZE - 3, TILE_SIZE, 3);
    ctx.fillRect(0, 14, TILE_SIZE, 2);
    ctx.fillRect(14, 0, 2, 15);
    ctx.fillRect(23, 15, 2, TILE_SIZE - 15);
    ctx.fillRect(5, 15, 2, TILE_SIZE - 15);
    ctx.fillStyle = PALETTE.GROUND_TOP;
    ctx.fillRect(2, 7, 10, 2);
    ctx.fillRect(18, 18, 4, 2);
    return c;
  }

  _makeBrick() {
    const [c, ctx] = makeCanvas(TILE_SIZE, TILE_SIZE);
    ctx.fillStyle = PALETTE.BRICK_BASE;
    ctx.fillRect(0, 0, TILE_SIZE, TILE_SIZE);
    for (const y of [0, 10, 21]) {
      ctx.fillStyle = PALETTE.BRICK_LIGHT;
      ctx.fillRect(1, y + 1, TILE_SIZE - 2, 2);
      ctx.fillStyle = PALETTE.BRICK_MORTAR;
      ctx.fillRect(0, y, TILE_SIZE, 2);
    }
    ctx.fillStyle = PALETTE.BRICK_MORTAR;
    ctx.fillRect(14, 0, 2, 10);
    ctx.fillRect(6, 10, 2, 11);
    ctx.fillRect(22, 10, 2, 11);
    ctx.fillRect(14, 21, 2, TILE_SIZE - 21);
    drawBorderRect(ctx, PALETTE.BRICK_MORTAR, TILE_SIZE, TILE_SIZE, 2);
    return c;
  }

  _makeQblock(phase) {
    const [c, ctx] = makeCanvas(TILE_SIZE, TILE_SIZE);
    ctx.fillStyle = phase !== 1 ? PALETTE.QBLOCK_GOLD : PALETTE.QBLOCK_GOLD_BRIGHT;
    ctx.fillRect(0, 0, TILE_SIZE, TILE_SIZE);
    ctx.fillStyle = PALETTE.QBLOCK_LIGHT;
    ctx.fillRect(2, 2, TILE_SIZE - 4, 3);
    ctx.fillRect(2, 2, 3, TILE_SIZE - 4);
    drawBorderRect(ctx, PALETTE.QBLOCK_DARK, TILE_SIZE, TILE_SIZE, 2);
    ctx.fillStyle = PALETTE.QBLOCK_DARK;
    for (const [rx, ry] of [
      [4, 4],
      [TILE_SIZE - 7, 4],
      [4, TILE_SIZE - 7],
      [TILE_SIZE - 7, TILE_SIZE - 7],
    ]) {
      ctx.fillRect(rx, ry, 3, 3);
    }
    const qPts = [
      [11, 7, 10, 3],
      [18, 10, 3, 5],
      [14, 14, 5, 3],
      [14, 17, 3, 3],
      [14, 22, 3, 3],
    ];
    for (const [x, y, w, h] of qPts) {
      ctx.fillStyle = PALETTE.QBLOCK_DARK;
      ctx.fillRect(x + 1, y + 1, w, h);
      ctx.fillStyle = rgb(255, 250, 228);
      ctx.fillRect(x, y, w, h);
    }
    return c;
  }

  _makeUsedBlock() {
    const [c, ctx] = makeCanvas(TILE_SIZE, TILE_SIZE);
    ctx.fillStyle = PALETTE.USED_BASE;
    ctx.fillRect(0, 0, TILE_SIZE, TILE_SIZE);
    drawBorderRect(ctx, PALETTE.USED_DARK, TILE_SIZE, TILE_SIZE, 2);
    ctx.fillStyle = PALETTE.USED_DARK;
    for (const [rx, ry] of [
      [4, 4],
      [TILE_SIZE - 7, 4],
      [4, TILE_SIZE - 7],
      [TILE_SIZE - 7, TILE_SIZE - 7],
    ]) {
      ctx.fillRect(rx, ry, 3, 3);
    }
    return c;
  }

  _makeStair() {
    const [c, ctx] = makeCanvas(TILE_SIZE, TILE_SIZE);
    ctx.fillStyle = PALETTE.STAIR_BASE;
    ctx.fillRect(0, 0, TILE_SIZE, TILE_SIZE);
    // Crisp bevel edges using rects so center stays 100% pure STAIR_BASE RGB
    ctx.fillStyle = PALETTE.STAIR_LIGHT;
    ctx.fillRect(0, 0, TILE_SIZE, 5);
    ctx.fillRect(0, 0, 5, TILE_SIZE);
    ctx.fillStyle = PALETTE.STAIR_DARK;
    ctx.fillRect(0, TILE_SIZE - 5, TILE_SIZE, 5);
    ctx.fillRect(TILE_SIZE - 5, 5, 5, TILE_SIZE - 5);
    ctx.fillStyle = PALETTE.STAIR_BASE;
    ctx.fillRect(5, 5, TILE_SIZE - 10, TILE_SIZE - 10);
    drawBorderRect(ctx, PALETTE.STAIR_OUTLINE, TILE_SIZE, TILE_SIZE, 2);
    return c;
  }

  _makePipeTiles() {
    const [tl, tlCtx] = makeCanvas(TILE_SIZE, TILE_SIZE);
    tlCtx.fillStyle = PALETTE.PIPE_GREEN;
    tlCtx.fillRect(0, 0, TILE_SIZE, TILE_SIZE);
    tlCtx.fillStyle = PALETTE.PIPE_LIGHT;
    tlCtx.fillRect(5, 2, 7, TILE_SIZE - 4);
    tlCtx.fillStyle = PALETTE.PIPE_DARK;
    tlCtx.fillRect(0, 0, TILE_SIZE, 3);
    tlCtx.fillRect(0, 0, 3, TILE_SIZE);
    tlCtx.fillRect(0, TILE_SIZE - 3, TILE_SIZE, 3);

    const [tr, trCtx] = makeCanvas(TILE_SIZE, TILE_SIZE);
    trCtx.fillStyle = PALETTE.PIPE_GREEN;
    trCtx.fillRect(0, 0, TILE_SIZE, TILE_SIZE);
    trCtx.fillStyle = PALETTE.PIPE_DARK;
    trCtx.fillRect(TILE_SIZE - 9, 2, 6, TILE_SIZE - 4);
    trCtx.fillRect(0, 0, TILE_SIZE, 3);
    trCtx.fillRect(TILE_SIZE - 3, 0, 3, TILE_SIZE);
    trCtx.fillRect(0, TILE_SIZE - 3, TILE_SIZE, 3);

    const [bl, blCtx] = makeCanvas(TILE_SIZE, TILE_SIZE);
    blCtx.fillStyle = PALETTE.PIPE_GREEN;
    blCtx.fillRect(3, 0, TILE_SIZE - 3, TILE_SIZE);
    blCtx.fillStyle = PALETTE.PIPE_LIGHT;
    blCtx.fillRect(8, 0, 6, TILE_SIZE);
    blCtx.fillStyle = PALETTE.PIPE_DARK;
    blCtx.fillRect(3, 0, 3, TILE_SIZE);

    const [br, brCtx] = makeCanvas(TILE_SIZE, TILE_SIZE);
    brCtx.fillStyle = PALETTE.PIPE_GREEN;
    brCtx.fillRect(0, 0, TILE_SIZE - 3, TILE_SIZE);
    brCtx.fillStyle = PALETTE.PIPE_DARK;
    brCtx.fillRect(TILE_SIZE - 10, 0, 5, TILE_SIZE);
    brCtx.fillRect(TILE_SIZE - 6, 0, 3, TILE_SIZE);

    return [tl, tr, bl, br];
  }

  _makeHero(big, step, jumping = false) {
    const pal = {
      R: PALETTE.HERO_RED,
      D: PALETTE.HERO_RED_DARK,
      B: PALETTE.HERO_BLUE,
      S: PALETTE.HERO_SKIN,
      K: rgb(32, 24, 24),
      T: PALETTE.HERO_BOOT,
      G: PALETTE.HERO_GOLD,
    };
    if (!big) {
      let grid;
      if (jumping) {
        grid = [
          "...RRRRRR...",
          "..RRRRRRRR..",
          "..KKSSSK....",
          ".KSSKSSSK...",
          ".KSSSSSSS...",
          "..SSSSSS....",
          ".RRBRRRBRR..",
          "RRRBBBBBRRR.",
          "SSSBBBBBGSS.",
          "..BBBBBBBB..",
          ".TBB....BBT.",
          "TTT......TTT",
        ];
      } else if (step === 1) {
        grid = [
          "...RRRRRR...",
          "..RRRRRRRR..",
          "..KKSSSK....",
          ".KSSKSSSK...",
          ".KSSSSSSS...",
          "..SSSSSS....",
          "..RRBRRBR...",
          ".RRRBBBBRR..",
          ".SSBBBBBGSS.",
          "..BBBBBBBB..",
          "..TTT..TTT..",
          ".TTT....TTT.",
        ];
      } else {
        grid = [
          "...RRRRRR...",
          "..RRRRRRRR..",
          "..KKSSSK....",
          ".KSSKSSSK...",
          ".KSSSSSSS...",
          "..SSSSSS....",
          "..RRBRRBR...",
          "..RRBBBBRR..",
          "..SBBBBGGS..",
          "..BBBBBBBB..",
          "...TT..TT...",
          "..TTT..TTT..",
        ];
      }
      return renderPixelGrid(grid, pal, 2);
    }

    const legs = jumping
      ? ["..TT......TT..", ".TTT......TTT.", "TTTT......TTTT"]
      : step === 1
      ? ["...TTT..TTT...", "..TTTT..TTTT..", ".TTTT....TTTT."]
      : ["...TTT..TTT...", "...TTT..TTT...", "..TTTT..TTTT.."];

    const grid = [
      "....RRRRRR....",
      "...RRRRRRRR...",
      "..RRRRRRRRRR..",
      "...KKKSSSK....",
      "..KSSKSSSKK...",
      "..KSSSSSSSS...",
      "..KKSSSSSS....",
      "...SSSSSSS....",
      "..RRRBRRBRRR..",
      ".RRRRBBBBBRRR.",
      ".RRRRBBBBBRRR.",
      ".SSSBBBBBBSSS.",
      ".SSBBGBBGBBSS.",
      "..BBBBBBBBBB..",
      "..BBBBBBBBBB..",
      "..BBBB..BBBB..",
      "..BBB....BBB..",
      ...legs,
    ];
    return renderPixelGrid(grid, pal, 2);
  }

  _makeWalker(step) {
    const pal = {
      P: PALETTE.WALKER_PLUM,
      D: PALETTE.WALKER_PLUM_DARK,
      F: PALETTE.WALKER_FACE,
      K: PALETTE.WALKER_DARK,
      W: rgb(255, 255, 255),
    };
    const feet = step === 0 ? ["..KKK....KK...", ".KKKK....KKK.."] : ["...KK....KKK..", "..KKK....KKKK."];
    const grid = [
      "....PPPPPP....",
      "..PPPPPPPPPP..",
      ".PPDPPPPPDPPP.",
      ".PPPPPPPPPPPP.",
      "PPPWWPPPPWWPPP",
      "PPPWKPPPPKWPPP",
      "PPPPPPPPPPPPPP",
      ".DDDDDDDDDDDD.",
      "...FFFFFFFF...",
      "...FFFFFFFF...",
      "....FFFFFF....",
      ...feet,
    ];
    return renderPixelGrid(grid, pal, 2);
  }

  _makeWalkerSquashed() {
    const pal = {
      P: PALETTE.WALKER_PLUM,
      D: PALETTE.WALKER_PLUM_DARK,
      F: PALETTE.WALKER_FACE,
      K: PALETTE.WALKER_DARK,
    };
    const grid = [
      ".PPPPPPPPPPPP.",
      "PPPDPPPPPDPPPP",
      "DDDDDDDDDDDDDD",
      "..FFFFKKFFFF..",
    ];
    return renderPixelGrid(grid, pal, 2);
  }

  _makeShellEnemy(step) {
    const pal = {
      C: PALETTE.SHELL_CYAN,
      D: PALETTE.SHELL_CYAN_DARK,
      Y: PALETTE.SHELL_BELLY,
      K: rgb(26, 26, 36),
      W: rgb(255, 255, 255),
    };
    const feet = step === 0 ? ["..YY.....YY...", ".YYY.....YYY.."] : ["...YY...YY....", "..YYY...YYY..."];
    const grid = [
      "........YYY...",
      ".......YWWKY..",
      "....CCCYYYYY..",
      "..CCCCCCYYY...",
      ".CCCDCCCCY....",
      ".CCCCCCCCYY...",
      "CCCCDCCCCYY...",
      "CCCCCCCCYYY...",
      ".DDDDDDDDY....",
      "..YYYYYYYY....",
      ...feet,
    ];
    return renderPixelGrid(grid, pal, 2);
  }

  _makeShellTucked() {
    const pal = {
      C: PALETTE.SHELL_CYAN,
      D: PALETTE.SHELL_CYAN_DARK,
      Y: PALETTE.SHELL_BELLY,
    };
    const grid = [
      "...CCCCCC...",
      ".CCCCCCCCCC.",
      "CCCDCCCCDCCC",
      "CCCCCCCCCCCC",
      "CCCCCCCCCCCC",
      ".DDDDDDDDDD.",
      "..YYYYYYYY..",
    ];
    return renderPixelGrid(grid, pal, 2);
  }

  _makeMushroom() {
    const pal = {
      O: PALETTE.POWERUP_ORANGE,
      W: rgb(255, 255, 255),
      C: PALETTE.POWERUP_CREAM,
      K: rgb(72, 42, 22),
    };
    const grid = [
      "....OOOOOO....",
      "..OOOWWWOOOO..",
      ".OOWWWWWWOOOO.",
      "OOWWWWWWOOWWOO",
      "OOOWWWWOOOWWWO",
      "OOOOOOOOOOWWWO",
      "KKKKKKKKKKKKKK",
      "...CCCCCCCC...",
      "...CCKCCKCC...",
      "...CCCCCCCC...",
      "....CCCCCC....",
    ];
    return renderPixelGrid(grid, pal, 2);
  }

  _makeCoin(phase) {
    const [c, ctx] = makeCanvas(20, 24);
    const widths = [16, 12, 6, 12];
    const w = widths[phase % 4];
    const x = Math.floor((20 - w) / 2);
    ctx.fillStyle = PALETTE.COIN_SHADOW;
    ctx.beginPath();
    ctx.ellipse(x + w / 2, 12, w / 2, 10, 0, 0, Math.PI * 2);
    ctx.fill();
    if (w > 4) {
      ctx.fillStyle = PALETTE.COIN_GOLD;
      ctx.beginPath();
      ctx.ellipse(x + w / 2, 12, (w - 2) / 2, 9, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = PALETTE.COIN_SHINE;
      ctx.fillRect(x + Math.max(2, Math.floor(w / 3)), 6, Math.max(2, Math.floor(w / 4)), 11);
    }
    return c;
  }
}
