// Deterministic 60Hz fixed-timestep physics engine matching src/super_mario_jev/game/engine.py

import {
  AIR_ACCEL,
  DT,
  ENEMY_SPEED,
  FRICTION,
  GAME_VIEW_WIDTH,
  GRAVITY,
  GRAVITY_HOLD_JUMP,
  GROUND_ROW,
  JUMP_VELOCITY,
  LEVEL_TIME_LIMIT,
  MAX_FALL_SPEED,
  MAX_RUN_SPEED,
  MAX_WALK_SPEED,
  POWERUP_SPEED,
  RUN_ACCEL,
  SHELL_SPEED,
  STOMP_BOUNCE_VELOCITY,
  TILE_SIZE,
  WALK_ACCEL,
} from "./config.js";
import { TileType, buildLevel1Map } from "./level1.js";

export const GameStatus = Object.freeze({
  PLAYING: "PLAYING",
  FLAG_SLIDE: "FLAG_SLIDE",
  WON: "WON",
  GAME_OVER: "GAME_OVER",
});

export function rectsOverlap(ax, ay, aw, ah, bx, by, bw, bh) {
  return ax < bx + bw && ax + aw > bx && ay < by + bh && ay + ah > by;
}

export class Player {
  constructor(x, y, onGround = false) {
    this.x = x;
    this.y = y;
    this.vx = 0.0;
    this.vy = 0.0;
    this.big = false;
    this.facingRight = true;
    this.onGround = onGround;
    this.alive = true;
    this.invincibleTimer = 0.0;
    this.animTimer = 0.0;
    this.jumpHeld = false;
    this.coyoteTimer = 0.0;
  }

  get width() {
    return this.big ? 26.0 : 22.0;
  }

  get height() {
    return this.big ? 42.0 : 28.0;
  }

  get centerX() {
    return this.x + this.width * 0.5;
  }

  get centerY() {
    return this.y + this.height * 0.5;
  }

  get bottom() {
    return this.y + this.height;
  }

  get right() {
    return this.x + this.width;
  }
}

export class Enemy {
  constructor({ kind, x, y, vx = -ENEMY_SPEED }) {
    this.kind = kind;
    this.x = x;
    this.y = y;
    this.vx = vx;
    this.vy = 0.0;
    this.width = 26.0;
    this.height = 24.0;
    this.alive = true;
    this.active = false;
    this.squashedTimer = 0.0;
    this.shellState = "walking"; // walking | tucked | sliding
    this.animTimer = 0.0;
  }

  get centerX() {
    return this.x + this.width * 0.5;
  }

  get bottom() {
    return this.y + this.height;
  }

  get right() {
    return this.x + this.width;
  }
}

export class Powerup {
  constructor({ x, y, emergeTargetY = 0.0, emerging = true }) {
    this.x = x;
    this.y = y;
    this.vx = POWERUP_SPEED;
    this.vy = 0.0;
    this.width = 24.0;
    this.height = 22.0;
    this.collected = false;
    this.emergeTargetY = emergeTargetY;
    this.emerging = emerging;
  }

  get right() {
    return this.x + this.width;
  }

  get bottom() {
    return this.y + this.height;
  }
}

export class FloatingCoin {
  constructor(x, y) {
    this.x = x;
    this.y = y;
    this.collected = false;
    this.size = 20.0;
  }
}

export class PopEffect {
  constructor(x, y, vy, text, color, timer = 0.75) {
    this.x = x;
    this.y = y;
    this.vy = vy;
    this.text = text;
    this.color = color;
    this.timer = timer;
  }
}

export class GameEngine {
  constructor() {
    this.level = buildLevel1Map();
    this.player = new Player(0, 0);
    this.enemies = [];
    this.powerups = [];
    this.coins = [];
    this.effects = [];
    this.cameraX = 0.0;
    this.score = 0;
    this.coinCount = 0;
    this.elapsedTime = 0.0;
    this.frameCount = 0;
    this.status = GameStatus.PLAYING;
    this.deathReason = "";
    this.flagY = 0.0;
    this.enemiesStomped = 0;
    this._jumpWasPressed = false;
    this.reset();
  }

  reset() {
    this.level = buildLevel1Map();
    const spawnX = this.level.spawnCol * TILE_SIZE;
    const spawnY = GROUND_ROW * TILE_SIZE - 28.0;
    this.player = new Player(spawnX, spawnY, true);
    this.enemies = this.level.enemySpawns.map(
      (sp) =>
        new Enemy({
          kind: sp.kind,
          x: sp.col * TILE_SIZE + 3.0,
          y: sp.row * TILE_SIZE + (TILE_SIZE - 24.0),
          vx: -ENEMY_SPEED,
        })
    );
    this.powerups = [];
    this.coins = this.level.coinSpawns.map(
      (cs) => new FloatingCoin(cs.col * TILE_SIZE + 6.0, cs.row * TILE_SIZE + 4.0)
    );
    this.effects = [];
    this.cameraX = 0.0;
    this.score = 0;
    this.coinCount = 0;
    this.elapsedTime = 0.0;
    this.frameCount = 0;
    this.status = GameStatus.PLAYING;
    this.deathReason = "";
    this.flagY = (GROUND_ROW - 9) * TILE_SIZE + 10.0;
    this.enemiesStomped = 0;
    this._jumpWasPressed = false;
  }

  get progress() {
    const start = this.level.spawnCol * TILE_SIZE;
    const end = this.level.flagpoleX;
    if (end <= start) return 1.0;
    return Math.max(0.0, Math.min(1.0, (this.player.x - start) / (end - start)));
  }

  get timeRemaining() {
    return Math.max(0.0, LEVEL_TIME_LIMIT - this.elapsedTime);
  }

  step(action, dt = DT) {
    this.frameCount += 1;

    if (this.status === GameStatus.WON || this.status === GameStatus.GAME_OVER) {
      this._updateEffects(dt);
      return;
    }

    if (this.status === GameStatus.FLAG_SLIDE) {
      this._stepFlagSlide(dt);
      this._updateEffects(dt);
      return;
    }

    this.elapsedTime += dt;
    if (this.elapsedTime >= LEVEL_TIME_LIMIT) {
      this._killPlayer("timeout");
      return;
    }

    this._stepPlayer(action, dt);
    this._stepPowerups(dt);
    this._stepEnemies(dt);
    this._checkCoins();
    this._checkFlagpole();
    this._updateCamera();
    this._updateEffects(dt);
  }

  _stepPlayer(action, dt) {
    const p = this.player;
    if (p.invincibleTimer > 0.0) {
      p.invincibleTimer = Math.max(0.0, p.invincibleTimer - dt);
    }

    const maxSpd = action.run ? MAX_RUN_SPEED : MAX_WALK_SPEED;
    const accel = p.onGround ? (action.run ? RUN_ACCEL : WALK_ACCEL) : AIR_ACCEL;

    if (action.right && !action.left) {
      p.vx = Math.min(maxSpd, p.vx + accel * dt);
      p.facingRight = true;
    } else if (action.left && !action.right) {
      p.vx = Math.max(-maxSpd, p.vx - accel * dt);
      p.facingRight = false;
    } else if (p.onGround) {
      if (Math.abs(p.vx) <= FRICTION * dt) {
        p.vx = 0.0;
      } else {
        p.vx -= FRICTION * dt * (p.vx > 0 ? 1.0 : -1.0);
      }
    } else {
      p.vx *= 0.985;
    }

    if (p.onGround) {
      p.coyoteTimer = 0.08;
    } else {
      p.coyoteTimer = Math.max(0.0, p.coyoteTimer - dt);
    }

    const jumpEdge = action.jump && !this._jumpWasPressed;
    if ((jumpEdge || (action.jump && p.onGround)) && (p.onGround || p.coyoteTimer > 0.0)) {
      p.vy = JUMP_VELOCITY;
      p.onGround = false;
      p.coyoteTimer = 0.0;
      p.jumpHeld = true;
    }

    if (!action.jump) {
      p.jumpHeld = false;
    }
    this._jumpWasPressed = Boolean(action.jump);

    const grav = p.jumpHeld && p.vy < 0.0 ? GRAVITY_HOLD_JUMP : GRAVITY;
    p.vy = Math.min(MAX_FALL_SPEED, p.vy + grav * dt);

    // Resolve X axis
    p.x += p.vx * dt;
    if (p.x < this.cameraX) {
      p.x = this.cameraX;
      if (p.vx < 0) p.vx = 0.0;
    }
    this._resolvePlayerX();

    // Resolve Y axis
    p.y += p.vy * dt;
    p.onGround = false;
    this._resolvePlayerY();

    if (Math.abs(p.vx) > 15.0 && p.onGround) {
      p.animTimer += dt * (Math.abs(p.vx) / 36.0);
    } else {
      p.animTimer = 0.0;
    }

    if (p.y > this.level.pixelHeight + 24.0) {
      this._killPlayer("fell_in_pit");
    }
  }

  _resolvePlayerX() {
    const p = this.player;
    const topRow = Math.max(0, Math.floor((p.y + 2.0) / TILE_SIZE));
    const botRow = Math.min(this.level.heightTiles - 1, Math.floor((p.bottom - 2.0) / TILE_SIZE));

    if (p.vx > 0.0) {
      const col = Math.floor((p.right - 0.5) / TILE_SIZE);
      for (let row = topRow; row <= botRow; row++) {
        if (this.level.isSolid(col, row)) {
          p.x = col * TILE_SIZE - p.width;
          p.vx = 0.0;
          return;
        }
      }
    } else if (p.vx < 0.0) {
      const col = Math.floor(p.x / TILE_SIZE);
      for (let row = topRow; row <= botRow; row++) {
        if (this.level.isSolid(col, row)) {
          p.x = (col + 1) * TILE_SIZE;
          p.vx = 0.0;
          return;
        }
      }
    }
  }

  _resolvePlayerY() {
    const p = this.player;
    const leftCol = Math.max(0, Math.floor((p.x + 3.0) / TILE_SIZE));
    const rightCol = Math.min(this.level.widthTiles - 1, Math.floor((p.right - 3.0) / TILE_SIZE));

    if (p.vy >= 0.0) {
      const row = Math.floor(p.bottom / TILE_SIZE);
      if (row >= 0 && row < this.level.heightTiles) {
        for (let col = leftCol; col <= rightCol; col++) {
          if (this.level.isSolid(col, row)) {
            p.y = row * TILE_SIZE - p.height;
            p.vy = 0.0;
            p.onGround = true;
            return;
          }
        }
      }
    } else if (p.vy < 0.0) {
      const row = Math.floor(p.y / TILE_SIZE);
      if (row >= 0 && row < this.level.heightTiles) {
        const hitCols = [];
        for (let col = leftCol; col <= rightCol; col++) {
          if (this.level.isSolid(col, row)) hitCols.push(col);
        }
        if (hitCols.length > 0) {
          p.y = (row + 1) * TILE_SIZE;
          p.vy = 20.0;
          p.jumpHeld = false;
          let centerCol = hitCols[0];
          let bestDist = Math.abs((centerCol + 0.5) * TILE_SIZE - p.centerX);
          for (let i = 1; i < hitCols.length; i++) {
            const c = hitCols[i];
            const d = Math.abs((c + 0.5) * TILE_SIZE - p.centerX);
            if (d < bestDist) {
              bestDist = d;
              centerCol = c;
            }
          }
          this._bumpBlock(centerCol, row);
        }
      }
    }
  }

  _bumpBlock(col, row) {
    const tile = this.level.getTile(col, row);
    const bx = col * TILE_SIZE + 8.0;
    const by = row * TILE_SIZE - 8.0;

    if (tile === TileType.QUESTION_COIN) {
      this.level.setTile(col, row, TileType.USED_BLOCK);
      this.coinCount += 1;
      this.score += 200;
      this.effects.push(new PopEffect(bx, by, -75.0, "+200", "#ffe048"));
    } else if (tile === TileType.QUESTION_MUSHROOM) {
      this.level.setTile(col, row, TileType.USED_BLOCK);
      this.score += 100;
      this.powerups.push(
        new Powerup({
          x: col * TILE_SIZE + 4.0,
          y: row * TILE_SIZE - 2.0,
          emergeTargetY: (row - 1) * TILE_SIZE + (TILE_SIZE - 22.0),
          emerging: true,
        })
      );
      this.effects.push(new PopEffect(bx, by, -60.0, "POWER!", "#ffa030"));
    } else if (tile === TileType.BRICK && this.player.big) {
      this.level.setTile(col, row, TileType.EMPTY);
      this.score += 50;
      this.effects.push(new PopEffect(bx, by, -65.0, "+50", "#ec985c"));
    }
  }

  _stepPowerups(dt) {
    const p = this.player;
    for (const item of this.powerups) {
      if (item.collected) continue;
      if (item.emerging) {
        item.y -= 48.0 * dt;
        if (item.y <= item.emergeTargetY) {
          item.y = item.emergeTargetY;
          item.emerging = false;
        }
      } else {
        item.vy = Math.min(MAX_FALL_SPEED, item.vy + GRAVITY * dt);
        item.x += item.vx * dt;
        const cCheck = Math.floor((item.vx > 0 ? item.right : item.x) / TILE_SIZE);
        const rMid = Math.floor((item.y + item.height * 0.5) / TILE_SIZE);
        if (this.level.isSolid(cCheck, rMid)) {
          item.vx = -item.vx;
          item.x += item.vx * dt;
        }

        item.y += item.vy * dt;
        const rBot = Math.floor(item.bottom / TILE_SIZE);
        const cLeft = Math.floor((item.x + 2) / TILE_SIZE);
        const cRight = Math.floor((item.right - 2) / TILE_SIZE);
        if (rBot >= 0 && rBot < this.level.heightTiles) {
          if (this.level.isSolid(cLeft, rBot) || this.level.isSolid(cRight, rBot)) {
            item.y = rBot * TILE_SIZE - item.height;
            item.vy = 0.0;
          }
        }
        if (item.y > this.level.pixelHeight + 40) {
          item.collected = true;
          continue;
        }
      }

      if (rectsOverlap(p.x, p.y, p.width, p.height, item.x, item.y, item.width, item.height)) {
        item.collected = true;
        this.score += 1000;
        if (!p.big) {
          const oldBottom = p.bottom;
          p.big = true;
          p.y = oldBottom - p.height;
        }
        this.effects.push(new PopEffect(p.x, p.y - 12, -55.0, "+1000", "#6eff82"));
      }
    }
  }

  _stepEnemies(dt) {
    const p = this.player;
    const activateHorizon = this.cameraX + GAME_VIEW_WIDTH + 96.0;

    for (const e of this.enemies) {
      if (!e.alive) {
        if (e.squashedTimer > 0.0) {
          e.squashedTimer = Math.max(0.0, e.squashedTimer - dt);
        }
        continue;
      }

      if (!e.active) {
        if (e.x <= activateHorizon) {
          e.active = true;
        } else {
          continue;
        }
      }

      e.animTimer += dt * 6.0;
      e.vy = Math.min(MAX_FALL_SPEED, e.vy + GRAVITY * dt);

      e.x += e.vx * dt;
      if (e.vx !== 0.0) {
        const checkCol = Math.floor((e.vx > 0 ? e.right : e.x) / TILE_SIZE);
        const topR = Math.max(0, Math.floor((e.y + 3) / TILE_SIZE));
        const botR = Math.min(this.level.heightTiles - 1, Math.floor((e.bottom - 3) / TILE_SIZE));
        let hitWall = false;
        for (let r = topR; r <= botR; r++) {
          if (this.level.isSolid(checkCol, r)) {
            hitWall = true;
            break;
          }
        }
        if (hitWall) {
          if (e.vx > 0) {
            e.x = checkCol * TILE_SIZE - e.width;
          } else {
            e.x = (checkCol + 1) * TILE_SIZE;
          }
          e.vx = -e.vx;
        }
      }

      e.y += e.vy * dt;
      const botR = Math.floor(e.bottom / TILE_SIZE);
      const cLeft = Math.max(0, Math.floor((e.x + 2) / TILE_SIZE));
      const cRight = Math.min(this.level.widthTiles - 1, Math.floor((e.right - 2) / TILE_SIZE));
      if (botR >= 0 && botR < this.level.heightTiles) {
        if (this.level.isSolid(cLeft, botR) || this.level.isSolid(cRight, botR)) {
          e.y = botR * TILE_SIZE - e.height;
          e.vy = 0.0;
        }
      }

      if (e.y > this.level.pixelHeight + 40 || e.x < this.cameraX - 160) {
        e.alive = false;
        continue;
      }

      if (e.kind === "shell" && e.shellState === "sliding") {
        for (const other of this.enemies) {
          if (other === e || !other.alive) continue;
          if (rectsOverlap(e.x, e.y, e.width, e.height, other.x, other.y, other.width, other.height)) {
            other.alive = false;
            other.squashedTimer = 0.35;
            this.score += 200;
            this.enemiesStomped += 1;
            this.effects.push(new PopEffect(other.x, other.y - 10, -60.0, "+200", "#78ecff"));
          }
        }
      }

      if (!rectsOverlap(p.x, p.y, p.width, p.height, e.x, e.y, e.width, e.height)) {
        continue;
      }

      const stomp = p.vy > 0.0 && p.bottom - p.vy * dt <= e.y + e.height * 0.58;
      if (stomp) {
        p.y = e.y - p.height;
        p.vy = STOMP_BOUNCE_VELOCITY;
        p.onGround = false;
        this.enemiesStomped += 1;
        if (e.kind === "walker") {
          e.alive = false;
          e.squashedTimer = 0.4;
          this.score += 100;
          this.effects.push(new PopEffect(e.x, e.y - 10, -65.0, "+100", "#ffffff"));
        } else {
          if (e.shellState === "walking") {
            e.shellState = "tucked";
            e.vx = 0.0;
            e.height = 18.0;
            e.y += 6.0;
            this.score += 100;
            this.effects.push(new PopEffect(e.x, e.y - 10, -65.0, "SHELL!", "#5af0ff"));
          } else if (e.shellState === "tucked") {
            e.shellState = "sliding";
            e.vx = p.centerX <= e.centerX ? SHELL_SPEED : -SHELL_SPEED;
            this.score += 150;
          } else {
            e.shellState = "tucked";
            e.vx = 0.0;
          }
        }
      } else if (e.kind === "shell" && e.shellState === "tucked") {
        e.shellState = "sliding";
        e.vx = p.centerX <= e.centerX ? SHELL_SPEED : -SHELL_SPEED;
        e.x += e.vx > 0 ? 12.0 : -12.0;
        this.score += 100;
      } else if (p.invincibleTimer <= 0.0) {
        if (p.big) {
          const oldBottom = p.bottom;
          p.big = false;
          p.y = oldBottom - p.height;
          p.invincibleTimer = 1.6;
          this.effects.push(new PopEffect(p.x, p.y - 10, -50.0, "SHIELD!", "#ffbe50"));
        } else {
          this._killPlayer(`hit_by_${e.kind}`);
          return;
        }
      }
    }
  }

  _checkCoins() {
    const p = this.player;
    for (const coin of this.coins) {
      if (coin.collected) continue;
      if (rectsOverlap(p.x, p.y, p.width, p.height, coin.x, coin.y, coin.size, coin.size)) {
        coin.collected = true;
        this.coinCount += 1;
        this.score += 100;
        this.effects.push(new PopEffect(coin.x, coin.y - 8, -60.0, "+100", "#ffe03c"));
      }
    }
  }

  _checkFlagpole() {
    const p = this.player;
    const poleX = this.level.flagpoleX;
    if (p.right >= poleX - 4.0) {
      this.status = GameStatus.FLAG_SLIDE;
      p.x = poleX - p.width * 0.5;
      p.vx = 0.0;
      p.vy = 0.0;
      const heightRatio = Math.max(
        0.0,
        Math.min(1.0, ((GROUND_ROW - 1) * TILE_SIZE - p.bottom) / (8 * TILE_SIZE))
      );
      const bonus = Math.trunc(500 + heightRatio * 4500);
      this.score += bonus;
      this.effects.push(new PopEffect(poleX - 24, p.y - 14, -45.0, `+${bonus} CLEAR!`, "#78ff8c", 1.4));
    }
  }

  _stepFlagSlide(dt) {
    const p = this.player;
    const targetY = (GROUND_ROW - 1) * TILE_SIZE - p.height;
    const flagBottom = (GROUND_ROW - 2) * TILE_SIZE;
    if (this.flagY < flagBottom) {
      this.flagY = Math.min(flagBottom, this.flagY + 220.0 * dt);
    }
    if (p.y < targetY) {
      p.y = Math.min(targetY, p.y + 200.0 * dt);
    } else {
      const castleDoorX = (this.level.castleCol + 1.5) * TILE_SIZE;
      p.facingRight = true;
      p.animTimer += dt * 8.0;
      p.y = GROUND_ROW * TILE_SIZE - p.height;
      p.x += 120.0 * dt;
      this._updateCamera();
      if (p.x >= castleDoorX) {
        this.status = GameStatus.WON;
      }
    }
  }

  _updateCamera() {
    const desired = this.player.x - GAME_VIEW_WIDTH * 0.34;
    const maxCam = this.level.pixelWidth - GAME_VIEW_WIDTH;
    if (desired > this.cameraX) {
      this.cameraX = Math.min(maxCam, desired);
    }
  }

  _updateEffects(dt) {
    const alive = [];
    for (const eff of this.effects) {
      eff.y += eff.vy * dt;
      eff.timer -= dt;
      if (eff.timer > 0.0) alive.push(eff);
    }
    this.effects = alive;
  }

  _killPlayer(reason) {
    this.player.alive = false;
    this.status = GameStatus.GAME_OVER;
    this.deathReason = reason;
  }
}
