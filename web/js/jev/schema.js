// Typed Jev / System One schema matching src/super_mario_jev/jev/schema.py and agent/questions.py

export const ACTION_CHOICES = Object.freeze([
  "RUN_RIGHT",
  "JUMP_SHORT",
  "JUMP_HIGH",
  "WAIT_HOLD",
  "BACK_OFF",
]);

export const DANGER_LEVELS = Object.freeze([
  "Safe open path",
  "Obstacle approaching",
  "Immediate hazard jump now",
  "Critical imminent collision or pit",
]);

export const DANGER_SHORT_LABELS = Object.freeze(["SAFE", "APPROACH", "HAZARD", "CRITICAL"]);

export const FEATURE_NAMES = Object.freeze([
  "on_ground",
  "vx_norm",
  "vy_norm",
  "obs_dist",
  "obs_height",
  "pit_dist",
  "pit_width",
  "enemy_dist",
  "enemy_dy",
  "enemy_approach",
  "stuck_wall",
  "overhead_low",
  "flag_dist",
  "is_big",
]);

export const SYSTEM_ONE_QUESTIONS = Object.freeze({
  action: {
    type: "choice",
    instructions: "Pick the best immediate platformer control action matching the state.",
    criteria: {
      RUN_RIGHT:
        "CLEAR_PATH ahead on ground: sprint right safely with no immediate obstacle, pit, or enemy.",
      JUMP_SHORT:
        "ENEMY or LOW_STEP directly ahead: short hop to stomp/clear enemy or climb 1-tile step.",
      JUMP_HIGH:
        "OPEN_PIT_GAP, TALL_PIPE_OR_STAIR, FINISH_FLAGPOLE, or AIRBORNE_RISING over hazard: full high jump right now.",
      WAIT_HOLD:
        "AIRBORNE_GLIDING with clear landing ahead: hold current jump arc without starting a new maneuver.",
      BACK_OFF:
        "BLOCKED_AGAINST_TALL_WALL with zero speed: step left briefly to gain run-up distance.",
    },
  },
  must_jump: {
    type: "noul",
    instructions:
      "Must the hero jump immediately due to OPEN_PIT_GAP, TALL_PIPE_OR_STAIR, LOW_STEP, or ENEMY directly ahead?",
  },
  danger_level: {
    type: "score",
    instructions: "Rate immediate collision or pit-fall danger.",
    criteria: [...DANGER_LEVELS],
  },
});

export class Box {
  constructor(top, bottom, left, right) {
    this.top = top;
    this.bottom = bottom;
    this.left = left;
    this.right = right;
  }

  get width() {
    return Math.max(0.0, this.right - this.left);
  }

  get height() {
    return Math.max(0.0, this.bottom - this.top);
  }

  get centerX() {
    return (this.left + this.right) * 0.5;
  }

  get centerY() {
    return (this.top + this.bottom) * 0.5;
  }

  toDict() {
    return {
      top: Number(this.top.toFixed(4)),
      bottom: Number(this.bottom.toFixed(4)),
      left: Number(this.left.toFixed(4)),
      right: Number(this.right.toFixed(4)),
    };
  }
}

export function buildSystemOneRequest(snapshot) {
  return {
    state: snapshot.stateText,
    questions: SYSTEM_ONE_QUESTIONS,
    features: snapshot.features,
    cacheKey: snapshot.cacheKey,
    detectedBoxes: snapshot.detectedBoxes,
    mode: snapshot.mode,
  };
}
