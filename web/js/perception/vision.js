// Pure RGB Framebuffer Vision Detector matching src/super_mario_jev/perception/vision.py
// NEVER reads GameEngine memory (enemies/pipes/pits/level)! Strictly scans Canvas ImageData RGB pixels
// downsampled 2x to 400x240 and emits genuine Jev Box(top, bottom, left, right) coordinates.

import { GAME_VIEW_HEIGHT, GAME_VIEW_WIDTH, GROUND_ROW, TILE_SIZE } from "../config.js";
import { Box } from "../jev/schema.js";
import { buildSemanticState } from "./structured.js";

const W_IMG = GAME_VIEW_WIDTH >> 1; // 400
const H_IMG = GAME_VIEW_HEIGHT >> 1; // 240
const PIX_COUNT = W_IMG * H_IMG;
const TILE_PX = TILE_SIZE / 2.0; // 16.0

function find1dRuns(mask, len, minLen) {
  const runs = [];
  let inRun = false;
  let start = 0;
  for (let i = 0; i < len; i++) {
    if (mask[i]) {
      if (!inRun) {
        inRun = true;
        start = i;
      }
    } else if (inRun) {
      if (i - start >= minLen) runs.push([start, i]);
      inRun = false;
    }
  }
  if (inRun && len - start >= minLen) runs.push([start, len]);
  return runs;
}

function mergeRuns(rawRuns, gap) {
  if (rawRuns.length === 0) return [];
  const merged = [[rawRuns[0][0], rawRuns[0][1]]];
  for (let i = 1; i < rawRuns.length; i++) {
    const [s, e] = rawRuns[i];
    const last = merged[merged.length - 1];
    if (s - last[1] <= gap) {
      last[1] = e;
    } else {
      merged.push([s, e]);
    }
  }
  return merged;
}

function extract2dBoxes(mask, minW, minH, minPixels, mergeGap = 3, mergeYGap = 4, colBuf, rowBuf) {
  colBuf.fill(0);
  let anyPixel = false;
  for (let y = 0; y < H_IMG; y++) {
    const rowOff = y * W_IMG;
    for (let x = 0; x < W_IMG; x++) {
      if (mask[rowOff + x]) {
        colBuf[x] = 1;
        anyPixel = true;
      }
    }
  }
  if (!anyPixel) return [];

  const mergedX = mergeRuns(find1dRuns(colBuf, W_IMG, 1), mergeGap);
  const boxes = [];

  for (const [x1, x2] of mergedX) {
    if (x2 - x1 < minW) continue;
    rowBuf.fill(0);
    let hasY = false;
    for (let y = 0; y < H_IMG; y++) {
      const rowOff = y * W_IMG;
      for (let x = x1; x < x2; x++) {
        if (mask[rowOff + x]) {
          rowBuf[y] = 1;
          hasY = true;
          break;
        }
      }
    }
    if (!hasY) continue;

    const mergedY = mergeRuns(find1dRuns(rowBuf, H_IMG, 1), mergeYGap);
    for (const [y1, y2] of mergedY) {
      if (y2 - y1 < minH) continue;
      let area = 0;
      for (let y = y1; y < y2; y++) {
        const rowOff = y * W_IMG;
        for (let x = x1; x < x2; x++) {
          if (mask[rowOff + x]) area += 1;
        }
      }
      if (area < minPixels) continue;
      boxes.push(new Box(y1 / H_IMG, y2 / H_IMG, x1 / W_IMG, x2 / W_IMG));
    }
  }
  return boxes;
}

export class VisionPerception {
  constructor() {
    this._prevPlayerCx = null;
    this._prevPlayerCy = null;
    this._prevPlayerBox = null;
    this._stuckFrames = 0;

    // Reusable typed buffers -> zero GC churn at 60 FPS
    this._heroRed = new Uint8Array(PIX_COUNT);
    this._heroMask = new Uint8Array(PIX_COUNT);
    this._skyMask = new Uint8Array(PIX_COUNT);
    this._pipeMask = new Uint8Array(PIX_COUNT);
    this._stairMask = new Uint8Array(PIX_COUNT);
    this._walkerMask = new Uint8Array(PIX_COUNT);
    this._shellMask = new Uint8Array(PIX_COUNT);
    this._flagMask = new Uint8Array(PIX_COUNT);
    this._pitColMask = new Uint8Array(W_IMG);
    this._groundCounts = new Uint16Array(W_IMG);
    this._colBuf = new Uint8Array(W_IMG);
    this._rowBuf = new Uint8Array(H_IMG);
  }

  reset() {
    this._prevPlayerCx = null;
    this._prevPlayerCy = null;
    this._prevPlayerBox = null;
    this._stuckFrames = 0;
  }

  /** Analyzes raw 800x480 Canvas ImageData -> returns Jev Boxes + 14 normalized features. */
  analyzeImageData(imageData) {
    const data = imageData.data;
    const srcW = imageData.width; // 800

    const heroRed = this._heroRed;
    const heroMask = this._heroMask;
    const skyMask = this._skyMask;
    const pipeMask = this._pipeMask;
    const stairMask = this._stairMask;
    const walkerMask = this._walkerMask;
    const shellMask = this._shellMask;
    const flagMask = this._flagMask;
    const groundCounts = this._groundCounts;

    groundCounts.fill(0);

    const gndY1 = Math.trunc(GROUND_ROW * TILE_PX) + 2; // 210
    const gndY2 = Math.min(H_IMG, Math.trunc((GROUND_ROW + 1.5) * TILE_PX)); // 232
    const gndBandH = Math.max(1, gndY2 - gndY1);

    // Single vectorized-style pass over 2x-downsampled 400x240 RGB grid
    for (let y = 0; y < H_IMG; y++) {
      const srcRowBase = y * 2 * srcW * 4;
      const dstRowBase = y * W_IMG;
      const inGndBand = y >= gndY1 && y < gndY2;
      const aboveGnd = y < gndY1;

      for (let x = 0; x < W_IMG; x++) {
        const sIdx = srcRowBase + x * 8; // (x * 2) * 4
        const r = data[sIdx];
        const g = data[sIdx + 1];
        const b = data[sIdx + 2];
        const dIdx = dstRowBase + x;

        const isHeroRed = r > 200 && g < 68 && b < 68 ? 1 : 0;
        const isHeroBlue = r < 65 && g > 68 && g < 118 && b > 195 ? 1 : 0;
        heroRed[dIdx] = isHeroRed;
        heroMask[dIdx] = isHeroRed | isHeroBlue;

        skyMask[dIdx] =
          Math.abs(r - 107) < 22 && Math.abs(g - 148) < 22 && Math.abs(b - 252) < 22 ? 1 : 0;

        pipeMask[dIdx] = g > 150 && r < 72 && b < 82 ? 1 : 0;

        stairMask[dIdx] =
          aboveGnd &&
          Math.abs(r - 156) < 20 &&
          Math.abs(g - 136) < 20 &&
          Math.abs(b - 116) < 20 &&
          r - b > 25
            ? 1
            : 0;

        walkerMask[dIdx] = r > 128 && g < 65 && b > 108 ? 1 : 0;
        shellMask[dIdx] = r < 48 && g > 164 && b > 178 ? 1 : 0;
        flagMask[dIdx] =
          Math.abs(r - 42) < 22 && Math.abs(g - 216) < 25 && Math.abs(b - 110) < 25 ? 1 : 0;

        if (inGndBand && r > 150 && g > 70 && g < 165 && b < 90) {
          groundCounts[x] += 1;
        }
      }
    }

    // 1. Detect Hero
    const heroBoxes = extract2dBoxes(heroMask, 4, 5, 20, 5, 6, this._colBuf, this._rowBuf);
    let playerBox = null;
    if (heroBoxes.length > 0) {
      let best = heroBoxes[0];
      let bestScore = -1;
      for (const bx of heroBoxes) {
        const x1 = Math.max(0, Math.trunc(bx.left * W_IMG));
        const x2 = Math.min(W_IMG, Math.trunc(bx.right * W_IMG) + 1);
        const y1 = Math.max(0, Math.trunc(bx.top * H_IMG));
        const y2 = Math.min(H_IMG, Math.trunc(bx.bottom * H_IMG) + 1);
        let redCnt = 0;
        for (let yy = y1; yy < y2; yy++) {
          const rowOff = yy * W_IMG;
          for (let xx = x1; xx < x2; xx++) {
            if (heroRed[rowOff + xx]) redCnt += 1;
          }
        }
        const sc = redCnt * 4.0 + bx.width * bx.height * W_IMG * H_IMG;
        if (sc > bestScore) {
          bestScore = sc;
          best = bx;
        }
      }
      const x1 = Math.max(0, Math.trunc(best.left * W_IMG) - 1);
      const x2 = Math.min(W_IMG, Math.trunc(best.right * W_IMG) + 1);
      const y1 = Math.max(0, Math.trunc(best.top * H_IMG));
      const y2 = Math.min(H_IMG, Math.trunc(best.bottom * H_IMG) + 2);
      playerBox = new Box(y1 / H_IMG, y2 / H_IMG, x1 / W_IMG, x2 / W_IMG);
      this._prevPlayerBox = playerBox;
    } else if (this._prevPlayerBox !== null) {
      playerBox = this._prevPlayerBox;
    } else {
      playerBox = new Box(0.75, 0.87, 0.1, 0.14);
    }

    const pLeftPx = playerBox.left * W_IMG;
    const pRightPx = playerBox.right * W_IMG;
    const pTopPx = playerBox.top * H_IMG;
    const pBotPx = playerBox.bottom * H_IMG;
    const pCxPx = (pLeftPx + pRightPx) * 0.5;
    const pCyPx = (pTopPx + pBotPx) * 0.5;
    const isBig = pBotPx - pTopPx > TILE_PX * 1.15;

    let vxNorm = 0.0;
    let vyNorm = 0.0;
    if (this._prevPlayerCx !== null && this._prevPlayerCy !== null) {
      const dvxPx = pCxPx - this._prevPlayerCx;
      const dvyPx = pCyPx - this._prevPlayerCy;
      vxNorm =
        Math.abs(dvxPx) < 1.2 && pCxPx > W_IMG * 0.28
          ? 0.72
          : Math.max(-1.0, Math.min(1.0, dvxPx / 4.5));
      vyNorm = Math.max(-1.0, Math.min(1.0, dvyPx / 6.0));
    }
    this._prevPlayerCx = pCxPx;
    this._prevPlayerCy = pCyPx;

    // Grounded check directly from RGB pixels beneath hero's feet
    const footYLo = Math.min(H_IMG - 1, Math.trunc(pBotPx));
    const footYHi = Math.min(H_IMG, footYLo + 4);
    const fx1 = Math.max(0, Math.trunc(pLeftPx) + 1);
    const fx2 = Math.min(W_IMG, Math.trunc(pRightPx) - 1);
    let onGround = false;
    if (footYHi > footYLo && fx2 > fx1) {
      let skyCnt = 0;
      let totalCnt = 0;
      for (let yy = footYLo; yy < footYHi; yy++) {
        const rowOff = yy * W_IMG;
        for (let xx = fx1; xx < fx2; xx++) {
          skyCnt += skyMask[rowOff + xx];
          totalCnt += 1;
        }
      }
      const belowSkyRatio = totalCnt > 0 ? skyCnt / totalCnt : 1.0;
      onGround = belowSkyRatio < 0.45 && Math.abs(vyNorm) < 0.25;
    }

    // 2. Detect Pits via missing terracotta ground rows
    const pitColMask = this._pitColMask;
    for (let x = 0; x < W_IMG; x++) {
      pitColMask[x] = groundCounts[x] / gndBandH < 0.25 ? 1 : 0;
    }
    const pitRuns = find1dRuns(pitColMask, W_IMG, Math.trunc(TILE_PX * 0.8));
    const pitBoxes = pitRuns.map(
      ([x1, x2]) => new Box((GROUND_ROW * TILE_PX) / H_IMG, 1.0, x1 / W_IMG, x2 / W_IMG)
    );

    // 3. Detect Pipes
    const pipeBoxes = extract2dBoxes(pipeMask, 10, 12, 80, 4, 4, this._colBuf, this._rowBuf);

    // 4. Detect Enemies (Plum Walkers + Cyan Shellbacks)
    const walkerBoxes = extract2dBoxes(walkerMask, 5, 4, 18, 3, 4, this._colBuf, this._rowBuf);
    const shellBoxes = extract2dBoxes(shellMask, 5, 4, 18, 3, 4, this._colBuf, this._rowBuf);
    const enemyBoxes = walkerBoxes.concat(shellBoxes);

    // 5. Detect Flagpole pennant
    const flagBoxes = extract2dBoxes(flagMask, 5, 4, 16, 3, 4, this._colBuf, this._rowBuf);

    // --- Convert pure Vision Boxes into unified 14 tactical features ---
    let obsDistTiles = 10.0;
    let obsHTiles = 0.0;
    let primaryObsBox = null;

    for (const pb of pipeBoxes) {
      const dxPx = pb.left * W_IMG - pRightPx;
      if (dxPx >= -4.0 && dxPx <= 10.0 * TILE_PX) {
        if (pb.top * H_IMG < pBotPx - 4.0) {
          const distT = Math.max(0.0, dxPx / TILE_PX);
          const hT = Math.max(0.5, Math.min(6.0, (pBotPx - pb.top * H_IMG) / TILE_PX));
          if (distT < obsDistTiles) {
            obsDistTiles = distT;
            obsHTiles = hT;
            primaryObsBox = pb;
          }
        }
      }
    }

    // Scan granite stair mask ahead at hero body height
    const scanX1 = Math.max(0, Math.trunc(pRightPx));
    const scanX2 = Math.min(W_IMG, Math.trunc(pRightPx + 10.0 * TILE_PX));
    const bodyYLo = Math.max(0, Math.trunc(pBotPx - TILE_PX * 0.9));
    const bodyYHi = Math.min(H_IMG, Math.trunc(pBotPx - 2));
    if (scanX2 > scanX1 && bodyYHi > bodyYLo) {
      let firstCol = -1;
      for (let x = scanX1; x < scanX2; x++) {
        for (let y = bodyYLo; y < bodyYHi; y++) {
          if (stairMask[y * W_IMG + x]) {
            firstCol = x;
            break;
          }
        }
        if (firstCol >= 0) break;
      }
      if (firstCol >= 0) {
        const dxPx = Math.max(0.0, firstCol - pRightPx);
        const distT = dxPx / TILE_PX;
        let topY = bodyYLo;
        for (let y = 0; y < H_IMG; y++) {
          if (stairMask[y * W_IMG + firstCol]) {
            topY = y;
            break;
          }
        }
        const hT = Math.max(0.8, Math.min(6.0, (pBotPx - topY) / TILE_PX));
        if (distT < obsDistTiles) {
          obsDistTiles = distT;
          obsHTiles = hT;
          primaryObsBox = new Box(
            topY / H_IMG,
            Math.min(1.0, pBotPx / H_IMG),
            firstCol / W_IMG,
            Math.min(1.0, (firstCol + TILE_PX) / W_IMG)
          );
        }
      }
    }

    // Nearest pit ahead
    let pitDistTiles = 10.0;
    let pitWTiles = 0.0;
    let primaryPitBox = null;
    for (const pit of pitBoxes) {
      const dxPx = pit.left * W_IMG - pRightPx;
      if (dxPx >= -TILE_PX * 0.5 && dxPx <= 10.0 * TILE_PX) {
        const distT = Math.max(0.0, dxPx / TILE_PX);
        if (distT < pitDistTiles) {
          pitDistTiles = distT;
          pitWTiles = Math.min(5.0, (pit.width * W_IMG) / TILE_PX);
          primaryPitBox = pit;
        }
      }
    }

    // Nearest enemy ahead
    let enemyDistTiles = 10.0;
    let enemyDyNorm = 0.0;
    let enemyApproach = 0.0;
    let primaryEnemyBox = null;
    for (const eb of enemyBoxes) {
      const dxPx = eb.left * W_IMG - pRightPx;
      if (dxPx >= -TILE_PX * 0.3 && dxPx <= 10.0 * TILE_PX) {
        const distT = Math.max(0.0, dxPx / TILE_PX);
        if (distT < enemyDistTiles) {
          enemyDistTiles = distT;
          enemyDyNorm = Math.max(-1.0, Math.min(1.0, (eb.top * H_IMG - pBotPx) / (4.0 * TILE_PX)));
          enemyApproach = 1.0;
          primaryEnemyBox = eb;
        }
      }
    }

    // Flagpole distance
    let flagDistTiles = 12.0;
    let primaryFlagBox = null;
    for (const fb of flagBoxes) {
      const dxPx = fb.left * W_IMG - pRightPx;
      if (dxPx >= -TILE_PX) {
        flagDistTiles = Math.max(0.0, Math.min(12.0, dxPx / TILE_PX));
        primaryFlagBox = fb;
        break;
      }
    }

    // Stuck detection
    if (obsDistTiles < 0.35 && obsHTiles >= 2.2 && onGround) {
      this._stuckFrames += 1;
    } else {
      this._stuckFrames = 0;
    }
    const stuckWall = this._stuckFrames >= 10;

    // Overhead block detection directly from non-sky pixels above hero
    const ovY1 = Math.max(0, Math.trunc(pTopPx - TILE_PX * 2.2));
    const ovY2 = Math.max(0, Math.trunc(pTopPx - 4));
    const ovX1 = Math.max(0, Math.trunc(pLeftPx));
    const ovX2 = Math.min(W_IMG, Math.trunc(pRightPx));
    let overheadLow = false;
    if (ovY2 > ovY1 && ovX2 > ovX1) {
      let nonSky = 0;
      let total = 0;
      for (let yy = ovY1; yy < ovY2; yy++) {
        const rowOff = yy * W_IMG;
        for (let xx = ovX1; xx < ovX2; xx++) {
          if (!skyMask[rowOff + xx]) nonSky += 1;
          total += 1;
        }
      }
      overheadLow = total > 0 && nonSky / total > 0.35;
    }

    const features = [
      onGround ? 1.0 : 0.0,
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
      isBig ? 1.0 : 0.0,
    ];

    const { stateText, cacheKey, summary } = buildSemanticState({
      mode: "vision",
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
    });

    const detectedBoxes = { player: playerBox };
    const overlayBoxes = [["HERO", playerBox, "#58e0ff"]];
    const hazards = [];

    for (const eb of enemyBoxes) overlayBoxes.push(["ENEMY", eb, "#ff568c"]);
    if (primaryEnemyBox && enemyDistTiles < 5.0) {
      hazards.push([enemyDistTiles, "ENEMY", primaryEnemyBox]);
    }

    for (const pb of pipeBoxes) overlayBoxes.push(["PIPE", pb, "#5cf486"]);
    if (primaryObsBox && obsDistTiles < 5.0) {
      hazards.push([obsDistTiles, "OBSTACLE", primaryObsBox]);
    }

    for (const pit of pitBoxes) overlayBoxes.push(["PIT", pit, "#ffc638"]);
    if (primaryPitBox && pitDistTiles < 5.0) {
      hazards.push([pitDistTiles, "PIT", primaryPitBox]);
    }

    if (primaryFlagBox) {
      overlayBoxes.push(["FLAG", primaryFlagBox, "#8cffa0"]);
      detectedBoxes.flagpole = primaryFlagBox;
    }

    hazards.sort((a, b) => a[0] - b[0]);
    if (hazards.length > 0) {
      detectedBoxes.primary_hazard = hazards[0][2];
    }

    return {
      mode: "vision",
      features,
      stateText,
      cacheKey,
      summary: `[RGB] ${summary}`,
      detectedBoxes,
      overlayBoxes,
    };
  }
}
