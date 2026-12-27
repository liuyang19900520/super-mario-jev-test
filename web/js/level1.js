// Clean-room Level 1-1 tilemap matching src/super_mario_jev/game/level1.py

import { GROUND_ROW, LEVEL_HEIGHT_TILES, TILE_SIZE } from "./config.js";

export const TileType = Object.freeze({
  EMPTY: 0,
  GROUND: 1,
  BRICK: 2,
  QUESTION_COIN: 3,
  QUESTION_MUSHROOM: 4,
  USED_BLOCK: 5,
  PIPE_TOP_LEFT: 6,
  PIPE_TOP_RIGHT: 7,
  PIPE_BODY_LEFT: 8,
  PIPE_BODY_RIGHT: 9,
  STAIR: 10,
});

export const SOLID_TILES = new Set([
  TileType.GROUND,
  TileType.BRICK,
  TileType.QUESTION_COIN,
  TileType.QUESTION_MUSHROOM,
  TileType.USED_BLOCK,
  TileType.PIPE_TOP_LEFT,
  TileType.PIPE_TOP_RIGHT,
  TileType.PIPE_BODY_LEFT,
  TileType.PIPE_BODY_RIGHT,
  TileType.STAIR,
]);

export class Level1Map {
  constructor({
    widthTiles,
    heightTiles,
    tiles,
    enemySpawns,
    coinSpawns,
    pits,
    pipes,
    flagpoleCol = 193,
    castleCol = 199,
    spawnCol = 3.0,
  }) {
    this.widthTiles = widthTiles;
    this.heightTiles = heightTiles;
    this.tiles = tiles;
    this.enemySpawns = enemySpawns;
    this.coinSpawns = coinSpawns;
    this.pits = pits;
    this.pipes = pipes;
    this.flagpoleCol = flagpoleCol;
    this.castleCol = castleCol;
    this.spawnCol = spawnCol;
  }

  get pixelWidth() {
    return this.widthTiles * TILE_SIZE;
  }

  get pixelHeight() {
    return this.heightTiles * TILE_SIZE;
  }

  get flagpoleX() {
    return this.flagpoleCol * TILE_SIZE + TILE_SIZE * 0.5;
  }

  getTile(col, row) {
    if (col < 0 || col >= this.widthTiles || row < 0 || row >= this.heightTiles) {
      return TileType.EMPTY;
    }
    return this.tiles[row][col];
  }

  setTile(col, row, tile) {
    if (col >= 0 && col < this.widthTiles && row >= 0 && row < this.heightTiles) {
      this.tiles[row][col] = tile;
    }
  }

  isSolid(col, row) {
    if (col < 0) return true;
    if (col >= this.widthTiles) return true;
    if (row < 0) return false;
    if (row >= this.heightTiles) return false;
    return SOLID_TILES.has(this.tiles[row][col]);
  }

  hasGroundAt(col) {
    if (col < 0 || col >= this.widthTiles) return false;
    return this.tiles[GROUND_ROW][col] === TileType.GROUND;
  }
}

function placePipe(tiles, leftCol, height) {
  const topRow = GROUND_ROW - height;
  tiles[topRow][leftCol] = TileType.PIPE_TOP_LEFT;
  tiles[topRow][leftCol + 1] = TileType.PIPE_TOP_RIGHT;
  for (let r = topRow + 1; r < GROUND_ROW; r++) {
    tiles[r][leftCol] = TileType.PIPE_BODY_LEFT;
    tiles[r][leftCol + 1] = TileType.PIPE_BODY_RIGHT;
  }
}

function placeStairs(tiles, startCol, steps, ascending = true, peakExtraCol = false) {
  for (let i = 0; i < steps; i++) {
    const col = startCol + i;
    const h = ascending ? i + 1 : steps - i;
    for (let dy = 0; dy < h; dy++) {
      tiles[GROUND_ROW - 1 - dy][col] = TileType.STAIR;
    }
  }
  if (peakExtraCol && ascending) {
    const col = startCol + steps;
    for (let dy = 0; dy < steps; dy++) {
      tiles[GROUND_ROW - 1 - dy][col] = TileType.STAIR;
    }
  }
}

export function buildLevel1Map() {
  const width = 206;
  const height = LEVEL_HEIGHT_TILES;
  const tiles = Array.from({ length: height }, () => new Uint8Array(width));

  // 1. Ground rows (13 and 14) with 3 classic pits
  const pits = [
    [67, 68],
    [85, 87],
    [153, 154],
  ];
  const pitCols = new Set();
  for (const [s, e] of pits) {
    for (let c = s; c <= e; c++) pitCols.add(c);
  }
  for (let c = 0; c < width; c++) {
    if (!pitCols.has(c)) {
      tiles[GROUND_ROW][c] = TileType.GROUND;
      tiles[GROUND_ROW + 1][c] = TileType.GROUND;
    }
  }

  // 2. Opening & Power-up blocks (Cols 15..24)
  tiles[9][15] = TileType.QUESTION_COIN;
  tiles[9][19] = TileType.BRICK;
  tiles[9][20] = TileType.QUESTION_MUSHROOM;
  tiles[9][21] = TileType.BRICK;
  tiles[9][22] = TileType.QUESTION_COIN;
  tiles[9][23] = TileType.BRICK;
  tiles[5][21] = TileType.QUESTION_COIN;

  // 3. Progressive Green Pipes
  const pipes = [
    [28, 2],
    [37, 3],
    [46, 4],
    [56, 4],
    [163, 2],
  ];
  for (const [pCol, pH] of pipes) {
    placePipe(tiles, pCol, pH);
  }

  // 4. Mid-level brick formations & platforms (Cols 74..130)
  tiles[9][74] = TileType.BRICK;
  tiles[9][75] = TileType.QUESTION_MUSHROOM;
  tiles[9][76] = TileType.BRICK;
  for (let c = 77; c < 83; c++) tiles[5][c] = TileType.BRICK;

  for (let c = 90; c < 94; c++) tiles[5][c] = TileType.BRICK;
  tiles[9][93] = TileType.QUESTION_COIN;

  tiles[9][99] = TileType.BRICK;
  tiles[9][100] = TileType.BRICK;

  tiles[9][105] = TileType.QUESTION_COIN;
  tiles[9][108] = TileType.QUESTION_COIN;
  tiles[9][111] = TileType.QUESTION_COIN;
  tiles[5][108] = TileType.QUESTION_MUSHROOM;

  tiles[9][118] = TileType.BRICK;
  for (let c = 121; c < 124; c++) tiles[5][c] = TileType.BRICK;

  tiles[5][127] = TileType.BRICK;
  tiles[5][128] = TileType.QUESTION_COIN;
  tiles[5][129] = TileType.QUESTION_COIN;
  tiles[5][130] = TileType.BRICK;
  tiles[9][128] = TileType.BRICK;
  tiles[9][129] = TileType.BRICK;

  // 5. Twin Pyramid Staircases & Staircase Pit (Cols 135..160)
  placeStairs(tiles, 135, 4, true, false);
  placeStairs(tiles, 141, 4, false, false);

  placeStairs(tiles, 148, 4, true, true);
  placeStairs(tiles, 155, 4, false, false);

  // 6. Pre-finale Brick Strip (Cols 168..171)
  tiles[9][168] = TileType.BRICK;
  tiles[9][169] = TileType.BRICK;
  tiles[9][170] = TileType.QUESTION_COIN;
  tiles[9][171] = TileType.BRICK;

  // 7. Grand Finale Ascending Staircase -> leap to Flagpole (Col 193)
  placeStairs(tiles, 177, 6, true, true);
  tiles[GROUND_ROW - 1][193] = TileType.STAIR;

  // 8. Patrolling Enemies
  const enemySpawns = [
    { kind: "walker", col: 21, row: GROUND_ROW - 1 },
    { kind: "walker", col: 34, row: GROUND_ROW - 1 },
    { kind: "walker", col: 43, row: GROUND_ROW - 1 },
    { kind: "walker", col: 51, row: GROUND_ROW - 1 },
    { kind: "walker", col: 53, row: GROUND_ROW - 1 },
    { kind: "walker", col: 79, row: GROUND_ROW - 1 },
    { kind: "walker", col: 81, row: GROUND_ROW - 1 },
    { kind: "walker", col: 96, row: GROUND_ROW - 1 },
    { kind: "walker", col: 98, row: GROUND_ROW - 1 },
    { kind: "shell", col: 107, row: GROUND_ROW - 1 },
    { kind: "walker", col: 115, row: GROUND_ROW - 1 },
    { kind: "walker", col: 117, row: GROUND_ROW - 1 },
    { kind: "walker", col: 125, row: GROUND_ROW - 1 },
    { kind: "walker", col: 127, row: GROUND_ROW - 1 },
    { kind: "walker", col: 170, row: GROUND_ROW - 1 },
    { kind: "walker", col: 173, row: GROUND_ROW - 1 },
  ];

  // 9. Floating Arcade Bonus Coins
  const coinSpawns = [
    { col: 32, row: 10 },
    { col: 41, row: 9 },
    { col: 50, row: 8 },
    { col: 67, row: 10 },
    { col: 68, row: 10 },
    { col: 85, row: 9 },
    { col: 86, row: 9 },
    { col: 87, row: 9 },
    { col: 139, row: 8 },
    { col: 153, row: 7 },
    { col: 154, row: 7 },
    { col: 186, row: 6 },
    { col: 188, row: 7 },
  ];

  return new Level1Map({
    widthTiles: width,
    heightTiles: height,
    tiles,
    enemySpawns,
    coinSpawns,
    pits,
    pipes,
    flagpoleCol: 193,
    castleCol: 199,
    spawnCol: 3.0,
  });
}
