// Global constants matching src/super_mario_jev/config.py (100% identical 60Hz physics)

export const TILE_SIZE = 32;
export const LEVEL_HEIGHT_TILES = 15;
export const GROUND_ROW = 13;

export const GAME_VIEW_WIDTH = 800;
export const GAME_VIEW_HEIGHT = LEVEL_HEIGHT_TILES * TILE_SIZE; // 480 px

export const FPS = 60;
export const DT = 1.0 / FPS;

export const GRAVITY = 1850.0;
export const GRAVITY_HOLD_JUMP = 980.0;
export const MAX_FALL_SPEED = 680.0;
export const WALK_ACCEL = 1350.0;
export const RUN_ACCEL = 1750.0;
export const FRICTION = 1400.0;
export const AIR_ACCEL = 1100.0;
export const MAX_WALK_SPEED = 215.0;
export const MAX_RUN_SPEED = 295.0;
export const JUMP_VELOCITY = -590.0;
export const STOMP_BOUNCE_VELOCITY = -380.0;

export const ENEMY_SPEED = 68.0;
export const SHELL_SPEED = 310.0;
export const POWERUP_SPEED = 95.0;

export const LEVEL_TIME_LIMIT = 300.0;
