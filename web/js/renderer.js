// Dual-layer HTML5 Canvas renderer matching src/super_mario_jev/game/renderer.py
// Layer 1 (offscreen, willReadFrequently): Pure RGB game framebuffer for Vision [BOX] mode.
// Layer 2 (display canvas): Clean game + pop effects + Vision Box overlays + status banners.

import { GAME_VIEW_HEIGHT, GAME_VIEW_WIDTH, GROUND_ROW, TILE_SIZE } from "./config.js";
import { GameStatus } from "./engine.js";
import { TileType } from "./level1.js";
import { PALETTE, SpriteBank } from "./sprites.js";

export class GameRenderer {
  constructor(displayCanvas) {
    this.displayCanvas = displayCanvas;
    this.displayCanvas.width = GAME_VIEW_WIDTH;
    this.displayCanvas.height = GAME_VIEW_HEIGHT;
    this.displayCtx = displayCanvas.getContext("2d", { alpha: false });
    this.displayCtx.imageSmoothingEnabled = false;

    // Dedicated clean RGB offscreen surface (zero overlays, zero GPU stall on getImageData!)
    this.offscreenCanvas = document.createElement("canvas");
    this.offscreenCanvas.width = GAME_VIEW_WIDTH;
    this.offscreenCanvas.height = GAME_VIEW_HEIGHT;
    this.offscreenCtx = this.offscreenCanvas.getContext("2d", {
      willReadFrequently: true,
      alpha: false,
    });
    this.offscreenCtx.imageSmoothingEnabled = false;

    this.sprites = new SpriteBank();
  }

  /** Renders ONLY the clean RGB 800x480 game frame (sole visual input to Vision Mode!). */
  renderGameOnly(engine) {
    const ctx = this.offscreenCtx;
    const camX = engine.cameraX;

    ctx.fillStyle = PALETTE.SKY_COLOR;
    ctx.fillRect(0, 0, GAME_VIEW_WIDTH, GAME_VIEW_HEIGHT);

    this._drawParallaxBg(ctx, camX);
    this._drawTiles(ctx, engine, camX);
    this._drawFlagpoleAndCastle(ctx, engine, camX);
    this._drawCoins(ctx, engine, camX);
    this._drawPowerups(ctx, engine, camX);
    this._drawEnemies(ctx, engine, camX);
    this._drawPlayer(ctx, engine, camX);

    return this.offscreenCtx.getImageData(0, 0, GAME_VIEW_WIDTH, GAME_VIEW_HEIGHT);
  }

  /** Blits clean game canvas + overlays (pop effects, Vision Boxes, banners) onto visible canvas. */
  renderDisplay(engine, { overlayBoxes = [], showBoxes = true, paused = false, alreadyRenderedGame = false } = {}) {
    if (!alreadyRenderedGame) {
      this.renderGameOnly(engine);
    }

    const ctx = this.displayCtx;
    ctx.drawImage(this.offscreenCanvas, 0, 0);

    this._drawEffects(ctx, engine, engine.cameraX);

    if (showBoxes && overlayBoxes.length > 0) {
      this._drawVisionBoxes(ctx, overlayBoxes);
    }

    if (engine.status === GameStatus.WON) {
      this._drawOverlayBanner(
        ctx,
        "LEVEL 1-1 CLEAR!",
        `SCORE ${engine.score}  |  STOMPS ${engine.enemiesStomped}  |  PRESS [R] TO REPLAY`,
        "#30e080"
      );
    } else if (engine.status === GameStatus.GAME_OVER) {
      this._drawOverlayBanner(
        ctx,
        "TRY AGAIN",
        `CAUSE: ${engine.deathReason}  |  PRESS [R] TO RESTART`,
        "#f56060"
      );
    } else if (paused) {
      this._drawOverlayBanner(ctx, "PAUSED", "PRESS [P] TO RESUME", "#f8d448");
    }
  }

  _drawParallaxBg(ctx, camX) {
    const baseY = GROUND_ROW * TILE_SIZE;
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, GAME_VIEW_WIDTH, baseY);
    ctx.clip();

    for (let i = -1; i < 14; i++) {
      const hx = Math.trunc(i * 220 - ((camX * 0.35) % 220));
      const w = i % 2 === 0 ? 150 : 105;
      const h = i % 2 === 0 ? 68 : 44;
      ctx.fillStyle = PALETTE.HILL_LIGHT;
      ctx.beginPath();
      ctx.ellipse(hx + w / 2, baseY, w / 2, h, 0, Math.PI, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = PALETTE.HILL_DARK;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.ellipse(hx + w / 2, baseY, w / 2, h, 0, Math.PI + 0.08, Math.PI * 2 - 0.08);
      ctx.stroke();
    }
    ctx.restore();

    for (let i = -1; i < 10; i++) {
      const cx = Math.trunc(i * 250 + 40 - ((camX * 0.2) % 250));
      const cy = 48 + (((i % 3) + 3) % 3) * 34;
      ctx.fillStyle = PALETTE.CLOUD_SHADOW;
      ctx.beginPath();
      ctx.ellipse(cx + 37, cy + 23, 37, 11, 0, 0, Math.PI * 2);
      ctx.fill();

      ctx.fillStyle = PALETTE.CLOUD_WHITE;
      ctx.beginPath();
      ctx.ellipse(cx + 37, cy + 19, 35, 11, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.arc(cx + 24, cy + 12, 14, 0, Math.PI * 2);
      ctx.fill();
      ctx.beginPath();
      ctx.arc(cx + 44, cy + 9, 17, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  _drawTiles(ctx, engine, camX) {
    const startCol = Math.max(0, Math.floor(camX / TILE_SIZE) - 1);
    const endCol = Math.min(engine.level.widthTiles, startCol + Math.floor(GAME_VIEW_WIDTH / TILE_SIZE) + 3);
    const qIdx = Math.floor(engine.frameCount / 12) % this.sprites.qblockFrames.length;
    const s = this.sprites;

    for (let row = 0; row < engine.level.heightTiles; row++) {
      const y = row * TILE_SIZE;
      const rowTiles = engine.level.tiles[row];
      for (let col = startCol; col < endCol; col++) {
        const t = rowTiles[col];
        if (t === TileType.EMPTY) continue;
        const x = Math.trunc(col * TILE_SIZE - camX);
        if (t === TileType.GROUND) ctx.drawImage(s.ground, x, y);
        else if (t === TileType.BRICK) ctx.drawImage(s.brick, x, y);
        else if (t === TileType.QUESTION_COIN || t === TileType.QUESTION_MUSHROOM) {
          ctx.drawImage(s.qblockFrames[qIdx], x, y);
        } else if (t === TileType.USED_BLOCK) ctx.drawImage(s.usedBlock, x, y);
        else if (t === TileType.STAIR) ctx.drawImage(s.stair, x, y);
        else if (t === TileType.PIPE_TOP_LEFT) ctx.drawImage(s.pipeTL, x, y);
        else if (t === TileType.PIPE_TOP_RIGHT) ctx.drawImage(s.pipeTR, x, y);
        else if (t === TileType.PIPE_BODY_LEFT) ctx.drawImage(s.pipeBL, x, y);
        else if (t === TileType.PIPE_BODY_RIGHT) ctx.drawImage(s.pipeBR, x, y);
      }
    }
  }

  _drawFlagpoleAndCastle(ctx, engine, camX) {
    const px = Math.trunc(engine.level.flagpoleX - camX);
    const topY = (GROUND_ROW - 9) * TILE_SIZE;
    const botY = (GROUND_ROW - 1) * TILE_SIZE;

    if (px >= -40 && px <= GAME_VIEW_WIDTH + 40) {
      ctx.fillStyle = PALETTE.FLAG_POLE_SHADE;
      ctx.fillRect(px - 2, topY, 6, botY - topY);
      ctx.fillStyle = PALETTE.FLAG_POLE;
      ctx.fillRect(px - 1, topY, 4, botY - topY);

      ctx.fillStyle = PALETTE.FLAG_ORB;
      ctx.beginPath();
      ctx.arc(px + 1, topY, 8, 0, Math.PI * 2);
      ctx.fill();

      const fy = Math.trunc(engine.flagY);
      ctx.fillStyle = PALETTE.FLAG_GREEN;
      ctx.beginPath();
      ctx.moveTo(px + 2, fy);
      ctx.lineTo(px + 32, fy + 10);
      ctx.lineTo(px + 2, fy + 22);
      ctx.closePath();
      ctx.fill();
      ctx.strokeStyle = PALETTE.FLAG_GREEN_DARK;
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    const cx = Math.trunc(engine.level.castleCol * TILE_SIZE - camX);
    const baseY = GROUND_ROW * TILE_SIZE;
    if (cx >= -180 && cx <= GAME_VIEW_WIDTH + 40) {
      // Main keep
      ctx.fillStyle = PALETTE.CASTLE_STONE;
      ctx.fillRect(cx, baseY - 112, 128, 112);
      ctx.strokeStyle = PALETTE.CASTLE_DARK;
      ctx.lineWidth = 2;
      ctx.strokeRect(cx + 1, baseY - 111, 126, 110);

      // Upper tower
      ctx.fillStyle = PALETTE.CASTLE_STONE;
      ctx.fillRect(cx + 24, baseY - 154, 80, 44);
      ctx.strokeRect(cx + 25, baseY - 153, 78, 42);

      // Battlements
      for (let i = 0; i < 5; i++) {
        ctx.fillStyle = PALETTE.CASTLE_STONE;
        ctx.fillRect(cx + 4 + i * 26, baseY - 124, 16, 12);
        ctx.strokeRect(cx + 5 + i * 26, baseY - 123, 14, 10);
      }
      for (let i = 0; i < 3; i++) {
        ctx.fillStyle = PALETTE.CASTLE_STONE;
        ctx.fillRect(cx + 28 + i * 28, baseY - 166, 16, 12);
        ctx.strokeRect(cx + 29 + i * 28, baseY - 165, 14, 10);
      }

      // Arched doorway + windows
      ctx.fillStyle = PALETTE.CASTLE_DOOR;
      ctx.fillRect(cx + 48, baseY - 52, 32, 52);
      ctx.beginPath();
      ctx.arc(cx + 64, baseY - 52, 16, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillRect(cx + 38, baseY - 140, 14, 18);
      ctx.fillRect(cx + 76, baseY - 140, 14, 18);
    }
  }

  _drawCoins(ctx, engine, camX) {
    const frame = Math.floor(engine.frameCount / 8) % this.sprites.coinFrames.length;
    const spr = this.sprites.coinFrames[frame];
    for (const coin of engine.coins) {
      if (coin.collected) continue;
      const sx = Math.trunc(coin.x - camX);
      if (sx >= -32 && sx <= GAME_VIEW_WIDTH + 32) {
        ctx.drawImage(spr, sx, Math.trunc(coin.y));
      }
    }
  }

  _drawPowerups(ctx, engine, camX) {
    for (const item of engine.powerups) {
      if (item.collected) continue;
      const sx = Math.trunc(item.x - camX);
      if (sx >= -32 && sx <= GAME_VIEW_WIDTH + 32) {
        ctx.drawImage(this.sprites.mushroom, sx - 2, Math.trunc(item.y));
      }
    }
  }

  _drawEnemies(ctx, engine, camX) {
    const s = this.sprites;
    for (const e of engine.enemies) {
      const sx = Math.trunc(e.x - camX);
      if (sx < -48 || sx > GAME_VIEW_WIDTH + 48) continue;
      if (!e.alive) {
        if (e.squashedTimer > 0.0) {
          ctx.drawImage(s.walkerSquashed, sx, Math.trunc(e.y + 14));
        }
        continue;
      }
      const step = Math.floor(e.animTimer) % 2;
      if (e.kind === "walker") {
        ctx.drawImage(s.walkerFrames[step], sx - 1, Math.trunc(e.y));
      } else {
        if (e.shellState === "walking") {
          const spr = e.vx > 0 ? s.shellWalkR[step] : s.shellWalkL[step];
          ctx.drawImage(spr, sx - 1, Math.trunc(e.y));
        } else {
          ctx.drawImage(s.shellTucked, sx + 1, Math.trunc(e.y + 2));
        }
      }
    }
  }

  _drawPlayer(ctx, engine, camX) {
    const p = engine.player;
    if (!p.alive) return;
    if (p.invincibleTimer > 0.0 && Math.floor(engine.frameCount / 3) % 2 === 0) return;

    const sx = Math.trunc(p.x - camX);
    const sy = Math.trunc(p.y);
    const step = Math.floor(p.animTimer) % 2;
    const s = this.sprites;

    if (p.big) {
      const spr = !p.onGround
        ? p.facingRight
          ? s.heroBigJumpR
          : s.heroBigJumpL
        : p.facingRight
        ? s.heroBigRight[step]
        : s.heroBigLeft[step];
      ctx.drawImage(spr, sx - 1, sy - 4);
    } else {
      const spr = !p.onGround
        ? p.facingRight
          ? s.heroSmallJumpR
          : s.heroSmallJumpL
        : p.facingRight
        ? s.heroSmallRight[step]
        : s.heroSmallLeft[step];
      ctx.drawImage(spr, sx - 1, sy + 2);
    }
  }

  _drawEffects(ctx, engine, camX) {
    ctx.font = "bold 12px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
    ctx.textBaseline = "top";
    for (const eff of engine.effects) {
      const sx = Math.trunc(eff.x - camX);
      const sy = Math.trunc(eff.y);
      if (sx >= 0 && sx <= GAME_VIEW_WIDTH - 40) {
        ctx.fillStyle = "rgba(10,14,24,0.75)";
        ctx.fillText(eff.text, sx + 1, sy + 1);
        ctx.fillStyle = eff.color;
        ctx.fillText(eff.text, sx, sy);
      }
    }
  }

  _drawVisionBoxes(ctx, boxes) {
    ctx.font = "bold 10px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
    ctx.textBaseline = "top";
    for (const [label, box, color] of boxes) {
      const x1 = Math.trunc(box.left * GAME_VIEW_WIDTH);
      const y1 = Math.trunc(box.top * GAME_VIEW_HEIGHT);
      const x2 = Math.trunc(box.right * GAME_VIEW_WIDTH);
      const y2 = Math.trunc(box.bottom * GAME_VIEW_HEIGHT);
      const w = Math.max(4, x2 - x1);
      const h = Math.max(4, y2 - y1);

      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.strokeRect(x1 + 1, y1 + 1, Math.max(2, w - 2), Math.max(2, h - 2));

      const metrics = ctx.measureText(label);
      const tw = Math.ceil(metrics.width) + 8;
      const th = 14;
      const tagY = Math.max(0, y1 - th);
      ctx.fillStyle = color;
      ctx.fillRect(x1, tagY, tw, th);
      ctx.fillStyle = "#0c1018";
      ctx.fillText(label, x1 + 4, tagY + 2);
    }
  }

  _drawOverlayBanner(ctx, title, subtitle, accent) {
    const bh = 112;
    const by = Math.floor((GAME_VIEW_HEIGHT - bh) / 2);
    ctx.fillStyle = "rgba(11, 15, 26, 0.84)";
    ctx.fillRect(0, by, GAME_VIEW_WIDTH, bh);
    ctx.fillStyle = accent;
    ctx.fillRect(0, by, GAME_VIEW_WIDTH, 3);
    ctx.fillRect(0, by + bh - 3, GAME_VIEW_WIDTH, 3);

    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = accent;
    ctx.font = "bold 30px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
    ctx.fillText(title, GAME_VIEW_WIDTH / 2, by + 40);

    ctx.fillStyle = "#ecf2ff";
    ctx.font = "bold 13px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
    ctx.fillText(subtitle, GAME_VIEW_WIDTH / 2, by + 78);
    ctx.textAlign = "left";
  }
}
