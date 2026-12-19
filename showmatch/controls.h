/* Causal movement primitives for *proposing* both players' pads. The engine
   logs the exact pads and verifies selected lines by replay without this file.
 */
enum {
  STAND,
  RUN_IN,
  PIVOT,
  CROSS,
  HOP,
  FULL,
  WAVE,
  JC,
  MOON,
  REVERSE,
  DROP,
  TURN,
  JUMP_AGAIN,
  PARRY,
  DIVE,
  LEDGE,
  N_STYLES
};
enum {
  GENERIC,
  WALL,
  TRADE,
  CHASE,
  RECOVER,
  FINISH,
  CLASH,
  COUNTER,
  AGGRESSION,
  TRANSIT,
  FIXED_SDI,
  BREAKWATER,
  SURF,
  RETURN,
  COAST,
  BACKSTEP,
  HARRY,
  PURSUE,
  RESCUE,
  CUT_OFF,
  WAVELAND,
  LINK,
  SIGNATURE,
  HOMING
};

typedef struct {
  uint32_t seed;
  int16_t style, attack, objective, delay;
} Script;

static uint32_t draw(uint32_t *s);
static int between(int x, int lo, int hi) { return lo <= x && x <= hi; }
static int sign(float x) { return x >= 0 ? 1 : -1; }
static int pick(uint32_t *s, int n) { return (int)(draw(s) % n); }
static int magnitude(uint32_t *s) {
  static const int options[] = {-80, -80, -80, -62, -40, -26, 0,  0,  0,  0,
                                23,  38,  47,  63,  80,  80,  80, 80, 80, 80};
  return options[pick(s, 20)];
}
static Pad stick(int x, int y) { return (Pad){.main_x = x, .main_y = y}; }
static Pad angle(int degrees) {
  float a = degrees * .01745329252f;
  return stick((int)roundf(79.6f * cosf(a)), (int)roundf(79.6f * sinf(a)));
}
static int caught(int a) { return between(a, 223, 228) || a == 275; }
static int blink(int a) { return between(a, 12, 13); }
static int free_air(int a) { return between(a, 25, 34) || a == 38 || a == 244; }
static int free_floor(int a) {
  return between(a, 14, 23) || between(a, 39, 41) || a == 245 || a == 246;
}
static int is_attack(int a) {
  return between(a, 44, 69) || between(a, 212, 222) || a >= 341;
}
static int launch_lag(const Fighter *p) {
  return p->hitstun || between(p->action_id, 75, 91) ||
         between(p->action_id, 239, 243);
}

typedef struct {
  uint32_t r;
  int style, attack, mode, wait, dir, attempt, phase, air, drift, ff, move_x,
      jump_x, delay, reverse;
  int hitlag, sdi_count, sdi_style, tech, window, throws, linger, respawn,
      ledge;
  int action, timer, ground, dash, invul, landcancel, pursuit, meteor, combo;
  int release, rise, swivel, coast;
  float range, edge;
  const Sample *world;
  int launch_di;
  Pad di, sdi, asdi, prev;
} Pilot;
static void prepare_rescue(Pilot *b, const Fighter *p);

static void prepare(Pilot *b, Script s, const Fighter *p, const Fighter *v,
                    const Sample *world, float edge) {
  *b = (Pilot){.r = s.seed | 1u,
               .world = world,
               .mode = s.objective,
               .edge = edge,
               .action = p->action_id,
               .hitlag = p->hitlag};
  const int dir = sign(v->pos_x - p->pos_x);
  const int home = -sign(p->pos_x);
  uint32_t *r = &b->r;
  b->style = s.style < 0 ? pick(r, N_STYLES) : s.style;
  b->attack = s.attack < 0 ? pick(r, 13) : s.attack;
  b->wait = s.delay < 0 ? (pick(r, 3) ? 0 : pick(r, 7)) : s.delay;
  b->dir = dir;
  b->range = pick(r, 21) + 2;
  b->dash = 1 + pick(r, 6);
  b->delay = pick(r, 2) ? 0 : pick(r, 12);
  b->reverse = pick(r, 3) == 0;
  b->jump_x = magnitude(r) * dir;
  b->move_x = magnitude(r) * dir;
  b->drift = pick(r, 9);
  b->ff = pick(r, 4) == 0 ? -1 : pick(r, 9);
  b->throws = pick(r, 4);
  b->linger = pick(r, 5);
  b->combo = pick(r, 4);
  b->sdi_count = pick(r, 5);
  b->sdi_style = pick(r, 6);
  b->tech = pick(r, 4) ? pick(r, 4) : pick(r, 22);
  b->window = pick(r, 4);
  b->meteor = 7 + pick(r, 4);
  b->pursuit = pick(r, 4);
  b->di = angle(pick(r, 360));
  if (!pick(r, 4))
    b->di = stick(0, 0);
  b->sdi = pick(r, 2) ? angle(pick(r, 360))
                      : stick((pick(r, 2) ? home : dir) * 80, 0);
  b->asdi = pick(r, 2) ? stick(0, -80) : angle(pick(r, 360));
  if (b->mode == WALL || (fabsf(p->pos_x) > edge - 15.35f && pick(r, 2))) {
    b->sdi = angle((home > 0 ? 0 : 180) + pick(r, 95) - 47);
    if (pick(r, 3) == 0)
      b->sdi = stick(home * 80, 0);
    b->asdi = pick(r, 2) ? b->sdi : stick(home * 80, 0);
    b->sdi_style = 2 + pick(r, 4);
    b->sdi_count = 2 + pick(r, 9);
    b->tech = pick(r, 2) ? 0 : pick(r, p->hitlag + 10);
    if (pick(r, 3))
      b->di = angle((home > 0 ? 0 : 180) + pick(r, 140) - 70);
  }
  if (b->mode == RECOVER || b->mode == FIXED_SDI) {
    b->di =
        pick(r, 3) ? angle((home > 0 ? 0 : 180) + pick(r, 130) - 65) : b->di;
    b->sdi = stick(80 * home, 0);
    b->sdi_count = pick(r, 7);
  }
  if (b->mode == TRADE || b->mode == CLASH) {
    b->range = (float)(7 + pick(r, 15));
    b->delay = pick(r, 6);
  }
  if (b->mode >= BREAKWATER) {
    /* Do not burn a 40-frame tech lockout high above a surface. */
    if (b->mode == BREAKWATER && p->pos_y > 12 && p->speed_y_attack > 0)
      b->tech = 64;
    b->release = pick(r, 4);
    b->rise = pick(r, 10);
    b->swivel = pick(r, 3);
    b->coast = pick(r, 4);
    if (b->mode == SURF) {
      /* Approach a wall with DI, ASDI or one or more discrete SDIs.
         Reaching the face too high can bounce us off the floor. */
      b->tech = pick(r, p->hitlag + 7);
      b->sdi_count = pick(r, 3) ? 0 : pick(r, 4);
      b->sdi = angle((home > 0 ? 0 : 180) + pick(r, 181) - 90);
      b->asdi = pick(r, 3) ? b->sdi : angle(pick(r, 360));
      if (pick(r, 2))
        b->di = stick(0, 0);
    }
    if (b->mode==RESCUE || b->mode==CUT_OFF)
      prepare_rescue(b,p);
  }
}

/* Separating SDI, ASDI, final DI and tech timing lets the same attack
   resolve into a launch, slide-off, wall tech or immediate reversal. */
static Pad defense(Pilot *b, const Fighter *p, int tick) {
  Pad pad = b->di;
  int i = b->hitlag - p->hitlag;
  if (i >= 0 && p->hitlag >= 2 && i < 2 * b->sdi_count - 1) {
    if (i % 2 == 0)
      pad = b->sdi;
    else if (b->sdi_style < 3)
      pad = stick(0, 0);
    else {
      int x = b->sdi.main_x, y = b->sdi.main_y;
      int f = b->sdi_style == 3 ? -1 : 1;
      pad = stick((x - f * y) * 7 / 10, (f * x + y) * 7 / 10);
    }
  }
  /* The controller sample observed with two ticks of hitlag left
     determines the outgoing velocity. Keep some branches with a final
     SDI pulse here as well as independent DI and C-stick choices. */
  if (b->launch_di && p->hitlag == 2 && b->window != 3)
    pad = b->di;
  if (p->hitlag == (b->launch_di ? 2 : 1)) {
    pad.c_x = b->asdi.main_x;
    pad.c_y = b->asdi.main_y;
  }
  if (!p->hitlag && !between(p->action_id, 239, 243)) {
    pad.main_x = b->window == 1 ? 0 : b->window == 2 ? b->move_x : b->di.main_x;
    pad.main_y = 0;
  }
  if (tick == b->tech || tick == b->tech + 40) {
    pad.buttons = 32;
    pad.r = 255;
  }
  if (!p->hitlag && p->speed_y_attack < -.3f && tick == b->hitlag + b->meteor &&
      b->pursuit != 1) {
    pad.main_x = 80 * (-sign(p->pos_x));
    if (p->jumps_left)
      pad.buttons |= 1024;
    else {
      pad.main_y = 80;
      pad.main_x = 0;
      pad.buttons |= 512;
    }
  }
  return pad;
}

static Pad strike(int move, int air, int face, int dir, int drift) {
  Pad a = stick(air ? drift : 0, 0);
  if (move >= 9) {
    a.buttons = 512;
    a.main_x = move == 10 ? 80 * dir : 0;
    a.main_y = move == 11 ? 80 : move == 12 ? -80 : 0;
  } else if (air) {
    switch (move) {
    case 0:
      a.buttons = 256;
      break;
    case 1:
    case 2:
      a.c_x = 80 * face * (move == 1 ? 1 : -1);
      break;
    case 3:
      a.c_y = 80;
      break;
    case 4:
      a.c_y = -80;
      break;
    case 5:
    case 6:
      a.c_x = 80 * dir * (move == 5 ? 1 : -1);
      break;
    case 7:
      a.c_y = 80;
      break;
    case 8:
      a.c_y = -80;
      break;
    }
  } else {
    switch (move) {
    case 0:
      a.buttons = 256;
      break;
    case 1:
      a.main_x = 39 * dir;
      a.buttons = 256;
      break;
    case 2:
    case 3:
      a.main_y = move == 2 ? 40 : -40;
      a.buttons = 256;
      break;
    case 4:
      a.c_x = 80 * dir;
      break;
    case 5:
      a.c_y = 80;
      break;
    case 6:
      a.c_y = -80;
      break;
    case 7:
      a.buttons = 16;
      break;
    case 8:
      a.buttons = 256;
      a.main_x = 80 * dir;
      break;
    }
  }
  return a;
}

static Pad air_dodge(int x, int y) {
  Pad a = stick(x, y);
  a.buttons = 32;
  a.r = 255;
  return a;
}

#include "landing.h"
#include "footwork.h"
#include "meet.h"
#include "shore.h"
#include "matchup.h"
#include "pursue.h"
#include "rescue.h"
#include "waveland.h"
#include "links.h"
#include "roster.h"

static Pad pilot(Pilot *b, const Fighter *p, const Fighter *v, int tick) {
  const int a = p->action_id, face = p->facing ? 1 : -1;
  const float x = p->pos_x, y = p->pos_y, dx = v->pos_x - x, dy = v->pos_y - y;
  const int toward = sign(dx), home = -sign(x);
  const float outside = b->edge + 14.65f;
  const int side = fabsf(x) > b->edge - 1.35f || y < -3;
  const int chase = fabsf(v->pos_x) > b->edge + .65f || v->pos_y < -5;
  const int danger =
      y < -20 || (side && x * (x + 4 * p->speed_air_x_self) > outside * outside);
  const int just = a != b->action;
  if (just) {
    b->action = a;
    b->timer = 0;
    if (a == 24 || a == 27 || a == 28)
      b->air = 0;
    if (a == 43 || a == 42 || a == 245 || a == 29 || between(a, 70, 74))
      b->attempt = 0;
    if (is_attack(a))
      b->ground = 0;
    if (a == 14 || a == 245 || between(a, 199, 204))
      b->ground = 0;
  } else
    b->timer++;
  if (a <= 11)
    return stick(0, 0);
  if (blink(a))
    return stick(toward * 54, -57);
  if (b->mode==SIGNATURE || b->mode==HOMING) {
    Pad out;
    if (roster_move(b,p,v,tick,&out))
      return out;
  } else if (b->mode==LINK) {
    Pad out;
    if (link_move(b,p,v,tick,&out))
      return out;
  } else if (b->mode==WAVELAND) {
    Pad out;
    if (waveland(b,p,v,tick,&out))
      return out;
  } else if (b->mode == RESCUE || b->mode==CUT_OFF) {
    Pad out;
    if (rescue(b,p,v,tick,&out))
      return out;
  } else if (b->mode == PURSUE) {
    Pad out;
    if (pursue(b, p, v, tick, &out))
      return out;
  } else if (b->mode >= BREAKWATER) {
    Pad out;
    if (shore(b, p, v, tick, &out))
      return out;
  } else if (p->char_id == 14 || p->char_id == 25) {
    Pad out;
    if (matchup(b,p,v,tick,&out))
      return out;
  }
  if (b->mode == TRANSIT && !p->hitstun &&
      (!side || b->ledge || a == 252 || a == 253))
    return footwork(b, p);
  if (caught(a)) {
    Pad q = stick((tick & 1) ? 80 : -80, 0);
    q.buttons = (tick & 1) ? 256 : 512;
    return q;
  }
  if (between(a, 213, 217) && a != 214) {
    Pad q = stick(0, 0);
    if (b->timer % 2 == 0) {
      if (b->throws <= 1)
        q.c_x = (b->throws ? 1 : -1) * 80 * face;
      else
        q.c_y = b->throws == 2 ? 80 : -80;
    }
    return q;
  }
  if (p->hitstun || (p->hitlag && launch_lag(p)) || between(a, 239, 243))
    return defense(b, p, tick);
  if (a == 203 || a == 204) {
    int drift = (b->pursuit == 1 ? b->move_x : home * 80);
    if (p->hitlag || p->action_frame < 3 || b->timer < b->wait)
      return stick(drift, 0);
    if ((b->timer + b->window) % 2)
      return stick(drift, 0);
    if ((b->style == JUMP_AGAIN || y < -42) && p->jumps_left && !b->attempt++)
      return (Pad){.buttons = 1024, .main_x = drift};
    return strike(b->attack, 1, face, toward, drift);
  }
  if (a == 202) {
    Pad q = stick((b->pursuit ? home : toward) * 80, 0);
    if ((b->timer & 1) == 0 && b->pursuit != 1)
      q.buttons = 1024;
    else if (b->pursuit == 1 && b->timer > 5 && !(b->timer & 1))
      q = strike(b->attack, 1, face, toward, 80 * home);
    return q;
  }
  if (a == 252 || a == 253) {
    b->ledge = 1;
    if (a == 252)
      return stick(0, 0);
    b->air = 0;
    return stick(-home * 80, 0);
  }
  if (a == 183 || a == 191 || a == 184 || a == 192)
    return stick(toward * 80, 0);
  if (a == 181 || a == 179 || a == 178 || a == 182) {
    Pad q = stick(0, 0);
    if (p->hitlag && b->sdi_style >= 2) {
      if (tick % 2 == 0)
        q.main_x = 80 * b->dir;
      q.buttons = 32;
      q.r = 255;
    } else if (!p->hitlag && tick % 2 == 0)
      q.buttons = b->attack == 7 ? 16 : 1024;
    b->style = b->style == PARRY ? HOP : b->style;
    return q;
  }
  if (p->hitlag)
    return stick(0, 0);
  if (b->mode == TRADE)
    return meet(b, p, v, tick);
  if (a == 24) {
    Pad q = stick(b->jump_x, 0);
    if (b->style == JC && !(b->prev.buttons & 16))
      q.buttons = 16;
    else if (b->style == FULL || b->style == JUMP_AGAIN)
      q.buttons = 1024;
    if (b->mode == CLASH)
      q.main_x = toward * 80;
    return q;
  }
  if (a == 236)
    return stick(0, 0);
  if (a == 245 && b->style == DROP)
    return stick(-home * 80, 0);
  if (between(a, 349, 366) && p->char_id == 18) {
    Pad q = stick(0, 0);
    if (p->action_frame >= 8 && (b->timer & 1) == 0 && b->combo) {
      q.buttons = 512;
      q.main_y = b->combo == 1 ? 80 : b->combo == 2 ? -80 : 0;
    }
    return q;
  }
  if ((p->char_id == 1 || p->char_id == 22) && between(a, 360, 369) && b->timer % 2 == 0)
    return (Pad){.buttons = 1024, .main_x = (int8_t)b->jump_x};
  // On split floors some approaches need a running jump before either
  // player is in reach. Try crossing early, jumping at the lip or dropping
  // through an upper platform. Keep the other pilots for defensive routes.
  if (stage_targets[b->world->stage_id].live_floors &&
      (b->mode == GENERIC || b->mode == CHASE) && b->drift < 5 &&
      v->action_id > 13 && (fabsf(dx) > 25 || fabsf(dy) > 19)) {
    int lip = b->edge - x * toward < 4 + b->dash;
    int climb = dy > 16 && (fabsf(dx) < 60 || b->drift == 0);
    if (p->on_ground && free_floor(a)) {
      if (dy < -16 && fabsf(dx) < 38 && b->drift == 1 && tick % 7 == 0)
        return stick(0, -80);
      Pad run = stick(toward * 80, 0);
      if (tick >= b->wait && (climb || (lip && dy > -18) ||
          (b->drift == 2 && tick % 30 == b->dash)))
        run.buttons = 1024;
      return run;
    }
    if (a == 24)
      return (Pad){.buttons = 1024, .main_x = toward * 80};
    if (free_air(a) && y >= -8 && (x * toward < b->edge + 8 || dy < -10)) {
      Pad air = stick(toward * 80, 0);
      if (p->jumps_left && climb && p->speed_y_self < 0.4f &&
          !(b->prev.buttons & 1024))
        air.buttons = 1024;
      if (dy < -21 && p->speed_y_self < 0 && !side && b->drift < 2)
        air = stick(0, -80);
      return air;
    }
  }
  if (p->on_ground) {
    b->ledge = 0;
    int free = free_floor(a);
    int t = b->ground;
    if (free)
      b->ground++;
    if (!free) {
      /* Retry an attack across interruptible recovery frames, including
         the last few frames of aerial landing. No jab mashing. */
      if (a == 44 || a == 45 || a == 46) {
        if (b->combo && b->timer >= 2 && b->timer % 2 == 0 &&
            ((a == 44 && p->char_id != 1) || (a == 45 && p->char_id == 2)))
          return (Pad){.buttons = 256};
      }
      if (a == 221 || a == 222 || a == 219 || a == 220 || a == 212 ||
          a == 214 || (between(a, 44, 64) && p->action_frame < 10) ||
          between(a, 199, 201) || a >= 341)
        return stick(0, 0);
      if ((tick + b->window) % 2)
        return stick(0, 0);
      if (b->style == STAND && b->attack != 0 && b->attack != 8 && a != 44 &&
          a != 45)
        return strike(b->attack, 0, face, toward, 0);
      if (b->style == HOP || b->style == FULL || b->style == WAVE ||
          b->style == JC)
        return (Pad){.buttons = 1024, .main_x = (int8_t)b->jump_x};
      return stick(0, 0);
    }
    if (v->action_id <= 13 && !chase) {
      int local = tick % 23;
      return local == 0   ? stick(80 * home, 0)
             : local < 10 ? stick(-60 * home, 0)
                          : stick(80 * home, 0);
    }
    if (t < b->wait)
      return stick(t > 1 ? b->move_x / 2 : 0, 0);
    t -= b->wait;
    if (b->style == PARRY && fabsf(dx) < 28 && dy < 28 && dy > -20 &&
        is_attack(v->action_id)) {
      if (b->linger-- <= 0)
        return (Pad){.buttons = 32, .r = 255};
      return stick(0, 0);
    }
    if (b->style == DROP && y > 5 && (dy < 0 || t == 0)) {
      if (t < 2)
        return stick(0, -80);
    }
    if (b->style == MOON) {
      if (t == 0)
        return stick(-toward * 80, 0);
      if (t < b->dash + 6)
        return stick(-60 * face, 0);
    }
    if (b->style == REVERSE && t == 0)
      return stick(-face * 80, 0);
    int run = (b->style == RUN_IN || b->style == CROSS || b->style == JC ||
               b->style == DIVE || b->style == PARRY);
    if (b->style == PIVOT) {
      if (t < b->dash)
        return stick(-b->dir * 80, 0);
      if (t == b->dash)
        return stick(80 * b->dir, 0);
      if (t == b->dash + 1)
        return strike(b->attack, 0, face, b->dir, 0);
    }
    if (b->style == CROSS && t > 0 && a == 20 && fabsf(dx) < b->range &&
        t <= 10) {
      b->style = TURN;
      return stick(-face * 80, 0);
    }
    if (b->style == TURN && a == 18)
      return strike(b->attack, 0, face, toward, 0);
    if (a != 18 &&
        (fabsf(dx) > (run ? b->range : b->range + 20) ||
         (run && t < b->dash && fabsf(dx) > 5)) &&
        dy < 29 && (fabsf(x) < b->edge - 1.35f || toward == home || b->pursuit == 0))
      return stick(toward * 80, 0);
    if (b->style == HOP || b->style == FULL || b->style == JC ||
        b->style == WAVE || b->style == JUMP_AGAIN || b->style == DIVE ||
        (dy > 15 && !chase && b->style != STAND && b->style != TURN)) {
      return (Pad){.buttons = 1024, .main_x = b->jump_x};
    }
    if (b->prev.c_x || b->prev.c_y || b->prev.buttons)
      return stick(0, 0);
    return strike(b->attack, 0, face, toward, 0);
  }

  int drift = b->drift < 3    ? toward * 80
              : b->drift < 6  ? b->move_x
              : b->drift == 6 ? 0
              : b->drift == 7 ? b->jump_x
                              : (b->air > 5 ? -b->move_x : b->move_x);
  if (side && (!chase || danger) && b->pursuit != 0)
    drift = home * 80;
  if (!free_air(a)) {
    Pad q = stick(drift, 0);
    if (p->speed_y_self < 0 && !danger && b->ff >= 0 && b->timer >= b->ff)
      q.main_y = -80;
    if (a >= 341 || between(a, 35, 37)) {
      if (side)
        q.main_x = 80 * home;
      if (side && y < 0)
        q.main_y = 0;
      return q;
    }
    if ((p->action_frame > 12 || between(a, 75, 91)) &&
        (tick + b->window) % 2 == 0) {
      if ((b->style == JUMP_AGAIN || b->style == FULL || danger) &&
          p->jumps_left && a != 65)
        q.buttons = 1024;
      else if (a >= 75 && a <= 91 && b->style != JUMP_AGAIN && !danger)
        q = strike(b->attack, 1, face, toward, drift);
    }
    return q;
  }
  int at = b->air++;
  if (b->ledge) {
    if (a != 27 && a != 28 && p->jumps_left && !(b->prev.buttons & 1024))
      return (Pad){.buttons = 1024, .main_x = home * 80};
    if (y > -1 && fabsf(x) > b->edge - 6.35f && b->linger != 0) {
      b->ledge = 0;
      b->style = STAND;
      return air_dodge(home * 60, -51);
    }
    if (y < -1)
      return stick(home * 80, 0);
  }
  if ((danger || (side && (b->mode == RECOVER || fabsf(dx) > 26 || dy > 24))) &&
      (b->mode != CHASE || at > b->delay) && (b->pursuit || y < -50)) {
    if (p->jumps_left && (p->speed_y_self < 0 || y < -18) &&
        !(b->prev.buttons & 1024))
      return (Pad){.buttons = 1024, .main_x = 80 * home};
    if ((!p->jumps_left || y < -16) && p->speed_y_self < .7f &&
        !(b->prev.buttons & 512))
      return (Pad){.buttons = 512, .main_x = 34 * home, .main_y = 72};
    return stick(80 * home, 0);
  }
  if (b->style == WAVE && (p->speed_y_self > 0 || p->pos_y > 2)) {
    b->style = STAND;
    int x = b->move_x ? sign(b->move_x) : toward;
    return air_dodge(66 * x, -44);
  }
  if ((b->style == JUMP_AGAIN || (dy > 22 && b->style == FULL)) &&
      p->jumps_left && at >= b->wait && !(b->prev.buttons & 1024)) {
    b->style = HOP;
    b->air = 0;
    return (Pad){.buttons = 1024, .main_x = b->jump_x};
  }
  if (at < b->wait + b->delay || (fabsf(dx) > 32 && !chase && b->attack != 9)) {
    Pad q = stick(drift, 0);
    if (p->speed_y_self < 0 && b->ff >= 0 && at >= b->ff && !side)
      q.main_y = -80;
    return q;
  }
  if (b->prev.c_x || b->prev.c_y || b->prev.buttons)
    return stick(drift, 0);
  return strike(b->attack, 1, face, toward, drift);
}

/* See arena.portable for the raw UCF 1.0 cardinal case. */
static void canonical(int8_t *x, int8_t *y) {
  if (abs(*x) == 80 && *y && abs(*y) <= 6) {
    *x = sign(*x) * 79;
    *y = 0;
  }
  if (abs(*y) == 80 && *x && abs(*x) <= 6) {
    *y = sign(*y) * 79;
    *x = 0;
  }
}

static Pad react(Pilot *b, const Fighter *p, const Fighter *v, int tick) {
  Pad q = pilot(b, p, v, tick);
  /* A fresh aerial can land before its first observable frame, even
     during ordinary descent. A simultaneous hit can hide the landing too.
     Use a light press with the attack, then refresh for longer aerials. */
  int falling = between(p->action_id, 25, 34) && p->speed_y_self <= 0;
  int immediate = (falling || between(p->action_id, 75, 91)) &&
                  !p->hitstun && !p->hitlag && !p->on_ground &&
                  (q.c_x || q.c_y || (q.buttons & 256));
  int normal = between(p->action_id, 65, 69) &&
               (p->action_frame == 1 || tick % 3 == b->window % 3);
  if ((immediate || normal) && !q.r && !b->prev.l)
    q.l = 78;
  if (q.main_x * q.main_x + q.main_y * q.main_y > 6480) {
    float scale = 79.6f / hypotf(q.main_x, q.main_y);
    q.main_x = (int8_t)roundf(q.main_x * scale);
    q.main_y = (int8_t)roundf(q.main_y * scale);
  }
  canonical(&q.main_x, &q.main_y);
  canonical(&q.c_x, &q.c_y);
  b->prev = q;
  return q;
}
