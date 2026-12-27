// Structured perception extractor matching src/super_mario_jev/perception/structured.py

import {
  GAME_VIEW_HEIGHT,
  GAME_VIEW_WIDTH,
  GROUND_ROW,
  MAX_FALL_SPEED,
  MAX_RUN_SPEED,
  TILE_SIZE,
} from "../config.js";
import { Box } from "../jev/schema.js";

function worldRectToBox(x, y, w, h, camX) {
  const sx1 = x - camX;
  const sx2 = sx1 + w;
  if (sx2 < 0 || sx1 > GAME_VIEW_WIDTH) return null;
  return new Box(
    Math.max(0.0, Math.min(1.0, y / GAME_VIEW_HEIGHT)),
    Math.max(0.0, Math.min(1.0, (y + h) / GAME_VIEW_HEIGHT)),
    Math.max(0.0, Math.min(1.0, sx1 / GAME_VIEW_WIDTH)),
    Math.max(0.0, Math.min(1.0, sx2 / GAME_VIEW_WIDTH))
  );
}

export function buildSemanticState({
  mode,
  onGround,
  vxNorm,
  vyNorm,
  obsDistTiles,
  obsHTiles,
  pitDistTiles,
  pitWTiles,
  enemyDistTiles,
  enemyDyNorm,
  stuckWall,
  flagDistTiles,
}) {
  let obsTag = "NONE";
  if (obsHTiles >= 2.2 && obsDistTiles < 2.8) obsTag = "TALL_WALL_IMMEDIATE";
  else if (obsHTiles >= 0.5 && obsDistTiles < 2.2) obsTag = "LOW_STEP_IMMEDIATE";
  else if (obsHTiles >= 0.5 && obsDistTiles < 4.5) obsTag = "OBSTACLE_APPROACHING";

  let pitTag = "NONE";
  if (pitDistTiles < 2.2) pitTag = "PIT_EDGE_IMMEDIATE";
  else if (pitDistTiles < 4.0) pitTag = "PIT_APPROACHING";

  const enemySameBand = enemyDyNorm > -0.65 && enemyDyNorm < 0.75;
  let enemyTag = "NONE";
  if (enemySameBand && enemyDistTiles < 2.6) enemyTag = "ENEMY_IMMEDIATE";
  else if (enemySameBand && enemyDistTiles < 4.8) enemyTag = "ENEMY_APPROACHING";

  const posture = onGround ? "GROUNDED" : vyNorm < 0 ? "AIR_UP" : "AIR_DOWN";
  const stuckTag = stuckWall ? "STUCK_AT_WALL" : "MOVING";
  const flagTag = flagDistTiles < 2.5 ? "FLAG_CLOSE" : "FAR";

  const cacheKey = `${mode}|${posture}|${stuckTag}|${pitTag}|${obsTag}|${enemyTag}|${flagTag}`;

  const parts = [`SOURCE=${mode.toUpperCase()}`, `POSTURE=${posture}`];
  if (stuckWall && onGround && obsHTiles >= 2.2) {
    parts.push("BLOCKED_AGAINST_TALL_WALL (vx=0, need step left run-up)");
  } else if (pitTag === "PIT_EDGE_IMMEDIATE") {
    parts.push(
      `OPEN_PIT_GAP directly ahead (${pitDistTiles.toFixed(1)}t away, width=${pitWTiles.toFixed(1)}t): must leap across gap`
    );
  } else if (obsTag === "TALL_WALL_IMMEDIATE") {
    parts.push(
      `TALL_PIPE_OR_STAIR blocking directly ahead (${obsDistTiles.toFixed(1)}t away, height=${obsHTiles.toFixed(1)}t): must jump high`
    );
  } else if (enemyTag === "ENEMY_IMMEDIATE") {
    parts.push(`ENEMY approaching directly ahead (${enemyDistTiles.toFixed(1)}t away): jump to stomp or clear`);
  } else if (obsTag === "LOW_STEP_IMMEDIATE") {
    parts.push(
      `LOW_STEP directly ahead (${obsDistTiles.toFixed(1)}t away, height=${obsHTiles.toFixed(1)}t): hop over`
    );
  } else if (flagTag === "FLAG_CLOSE" && onGround) {
    parts.push("FINISH_FLAGPOLE right ahead: leap high to grab flagpole");
  } else if (!onGround) {
    if (vyNorm < 0 && (pitDistTiles < 3.5 || (obsHTiles >= 2.0 && obsDistTiles < 3.0))) {
      parts.push("AIRBORNE_RISING over pit or tall pipe: keep holding high jump right");
    } else {
      parts.push("AIRBORNE_GLIDING right toward safe ground");
    }
  } else {
    parts.push("CLEAR_PATH ahead: safe to sprint right");
  }

  const stateText = parts.join(". ") + ".";
  const vxSigned = (vxNorm >= 0 ? "+" : "") + vxNorm.toFixed(2);
  const summary =
    `obs=${obsDistTiles.toFixed(1)}t(h${obsHTiles.toFixed(1)}) ` +
    `pit=${pitDistTiles.toFixed(1)}t(w${pitWTiles.toFixed(1)}) ` +
    `enm=${enemyDistTiles.toFixed(1)}t ` +
    `${onGround ? "GND" : "AIR"} vx=${vxSigned}`;

  return { stateText, cacheKey, summary };
}

export function extractStructuredPerception(engine, stuckFrames = 0) {
  const p = engine.player;
  const lvl = engine.level;
  const camX = engine.cameraX;

  const footRow = Math.max(0, Math.min(lvl.heightTiles - 1, Math.floor((p.bottom - 1.0) / TILE_SIZE)));
  const frontX = p.right;
  const frontCol = Math.floor(frontX / TILE_SIZE);

  // 1. Scan solid obstacles ahead up to 10 tiles
  let obsDistTiles = 10.0;
  let obsHTiles = 0.0;
  let obsWorldRect = null;

  for (let dc = 0; dc <= 10; dc++) {
    const col = frontCol + dc;
    if (col >= lvl.widthTiles) break;
    const blockedAtBody =
      lvl.isSolid(col, footRow) || (p.big && lvl.isSolid(col, Math.max(0, footRow - 1)));
    if (blockedAtBody) {
      let h = 0;
      let r = footRow;
      while (r >= 0 && lvl.isSolid(col, r)) {
        h += 1;
        r -= 1;
      }
      const dxPx = Math.max(0.0, col * TILE_SIZE - frontX);
      obsDistTiles = Math.min(10.0, dxPx / TILE_SIZE);
      obsHTiles = Math.min(6.0, h);
      obsWorldRect = [col * TILE_SIZE, (footRow - h + 1) * TILE_SIZE, TILE_SIZE, h * TILE_SIZE];
      break;
    }
  }

  // 2. Scan for next pit ahead
  let pitDistTiles = 10.0;
  let pitWTiles = 0.0;
  let pitWorldRect = null;

  const startScanCol = Math.max(0, Math.floor(p.centerX / TILE_SIZE));
  for (let dc = 0; dc <= 10; dc++) {
    const col = startScanCol + dc;
    if (col >= lvl.widthTiles) break;
    if (!lvl.hasGroundAt(col)) {
      let hasBridge = false;
      for (let r = footRow; r < GROUND_ROW; r++) {
        if (lvl.isSolid(col, r)) {
          hasBridge = true;
          break;
        }
      }
      if (!hasBridge) {
        let w = 0;
        let c2 = col;
        while (c2 < lvl.widthTiles && !lvl.hasGroundAt(c2)) {
          w += 1;
          c2 += 1;
        }
        const dxPx = Math.max(0.0, col * TILE_SIZE - frontX);
        pitDistTiles = Math.min(10.0, dxPx / TILE_SIZE);
        pitWTiles = Math.min(5.0, w);
        pitWorldRect = [col * TILE_SIZE, GROUND_ROW * TILE_SIZE, w * TILE_SIZE, 2 * TILE_SIZE];
        break;
      }
    }
  }

  // 3. Nearest active threat enemy ahead
  let enemyDistTiles = 10.0;
  let enemyDyNorm = 0.0;
  let enemyApproach = 0.0;
  let nearestEnemyRect = null;

  for (const e of engine.enemies) {
    if (!e.alive) continue;
    const dxPx = e.x - frontX;
    if (dxPx < -TILE_SIZE * 0.4 || dxPx > 10.0 * TILE_SIZE) continue;
    const distT = Math.max(0.0, dxPx / TILE_SIZE);
    if (distT < enemyDistTiles) {
      enemyDistTiles = distT;
      enemyDyNorm = Math.max(-1.0, Math.min(1.0, (e.y - p.bottom) / (4.0 * TILE_SIZE)));
      enemyApproach = e.vx < -5.0 ? 1.0 : Math.abs(e.vx) <= 5.0 ? 0.3 : 0.1;
      nearestEnemyRect = [e.x, e.y, e.width, e.height];
    }
  }

  // 4. Overhead low block check
  let overheadLow = false;
  const headCol = Math.max(0, Math.min(lvl.widthTiles - 1, Math.floor(p.centerX / TILE_SIZE)));
  const headRow = Math.max(0, Math.floor(p.y / TILE_SIZE));
  for (const dr of [1, 2]) {
    if (headRow - dr >= 0 && lvl.isSolid(headCol, headRow - dr)) {
      overheadLow = true;
      break;
    }
  }

  // 5. Stuck against wall detection
  const stuckWall =
    (obsDistTiles < 0.25 && obsHTiles >= 2.2 && Math.abs(p.vx) < 18.0) ||
    (stuckFrames >= 16 && obsDistTiles < 0.6);

  // 6. Flagpole distance
  const flagDistTiles = Math.max(0.0, Math.min(12.0, (lvl.flagpoleX - p.right) / TILE_SIZE));

  const vxNorm = Math.max(-1.0, Math.min(1.0, p.vx / MAX_RUN_SPEED));
  const vyNorm = Math.max(-1.0, Math.min(1.0, p.vy / MAX_FALL_SPEED));

  const features = [
    p.onGround ? 1.0 : 0.0,
    vxNorm,
    vyNorm,
    obsDistTiles / 10.0,
    obsHTiles / 6.0,
    pitDistTiles / 10.0,
    pitWTiles / 5.0,
    enemyDistTiles / 10.0,
    enemyDyNorm,
    enemyApproach,
    stuckWall ? 1.0 : 0.0,
    overheadLow ? 1.0 : 0.0,
    flagDistTiles / 12.0,
    p.big ? 1.0 : 0.0,
  ];

  const { stateText, cacheKey, summary } = buildSemanticState({
    mode: "structured",
    onGround: p.onGround,
    vxNorm,
    vyNorm,
    obsDistTiles,
    obsHTiles,
    pitDistTiles,
    pitWTiles,
    enemyDistTiles,
    enemyDyNorm,
    stuckWall,
    flagDistTiles,
  });

  const detectedBoxes = {};
  const overlayBoxes = [];

  const pBox = worldRectToBox(p.x, p.y, p.width, p.height, camX);
  if (pBox) {
    detectedBoxes.player = pBox;
    overlayBoxes.push(["HERO", pBox, "#58e0ff"]);
  }

  const candidates = [];
  if (nearestEnemyRect && enemyDistTiles < 5.0) {
    candidates.push([enemyDistTiles, "ENEMY", nearestEnemyRect, "#ff568c"]);
  }
  if (pitWorldRect && pitDistTiles < 5.0) {
    candidates.push([pitDistTiles, "PIT", pitWorldRect, "#ffc638"]);
  }
  if (obsWorldRect && obsDistTiles < 5.0) {
    candidates.push([obsDistTiles, "OBSTACLE", obsWorldRect, "#5cf486"]);
  }

  candidates.sort((a, b) => a[0] - b[0]);
  candidates.forEach(([, label, rect, col], idx) => {
    const b = worldRectToBox(rect[0], rect[1], rect[2], rect[3], camX);
    if (b) {
      overlayBoxes.push([label, b, col]);
      if (idx === 0) detectedBoxes.primary_hazard = b;
    }
  });

  return {
    mode: "structured",
    features,
    stateText,
    cacheKey,
    summary,
    detectedBoxes,
    overlayBoxes,
  };
}
