#include "timings.h"
/* Target a shared contact frame. Delays represent CONTACT, not when to press
   attack. Startup estimates are intentionally rough. The simulation decides
   when the two actual hitboxes are live and which hitbox connected. */
static Pad meet(Pilot *b, const Fighter *p, const Fighter *v, int tick) {
  int move = b->attack % 10;
  const int ground = move >= 5 && move <= 8;
  const int shine = (p->char_id==1 || p->char_id==22) && move==9;
  const unsigned char *timing=contact_age[p->char_id < 27 ? p->char_id : 0];
  const int delay = shine ? 1 : timing[move == 9 ? 1 : move + 1];
  const int button = b->wait - delay + 1 - b->combo / 2;
  const int a = p->action_id, face = p->facing ? 1 : -1;
  const int until = button - tick;
  const float vel =
      p->speed_ground_x_self + p->speed_air_x_self + p->speed_x_attack;
  const float dx = v->pos_x - p->pos_x;
  const float dy = v->pos_y - p->pos_y;
  const int sign_dx = sign(dx), home = -sign(p->pos_x);
  const float dist = b->range;
  const int toward = fabsf(dx) > dist - 4 ? sign_dx : b->dir;
  const int reverse = move == 2;
  int chase = (fabsf(dx) > dist || b->style == CROSS);
  int steer =
      chase ? 80 * toward : (b->drift > 5 ? b->move_x : -80 * sign(vel));
  int m = ground      ? (move == 5   ? 4
                         : move == 6 ? 1
                         : move == 7 ? 2
                                     : 3)
          : move == 9 ? (shine ? 12 : 0)
                      : move;
  if (a == 24)
    return (Pad){.main_x = chase ? 80 * toward : b->jump_x,
                 .buttons = b->style == FULL ? 1024 : 0};
  if (a == 236)
    return stick(0, 0);
  if (p->on_ground) {
    int squat = timing[0];
    int jump = until <= squat + b->delay || dy > 24;
    if (!free_floor(a)) {
      if (ground && until <= 0 && ((until & 1) == 0))
        return strike(m, 0, face, toward, 0);
      if (!ground && jump && !(b->prev.buttons & 1024))
        return (Pad){.buttons = 1024, .main_x = steer};
      return stick(0, 0);
    }
    if (!ground && jump) {
      if (face != (reverse ? -toward : toward) && b->reverse && a != 18 &&
          until > 4)
        return stick(-80 * face, 0);
      return (Pad){.buttons = 1024, .main_x = chase ? 80 * toward : b->jump_x};
    }
    if (ground && until <= 0) {
      if (until % 2 == 0)
        return strike(m, 0, face, toward, 0);
      return stick(0, 0);
    }
    if (ground && until == 1 && a == 20)
      return stick(-80 * face, 0);
    if (p->pos_y > 8 && dy < -12 && (b->style == DROP || b->style == DIVE))
      return stick(0, -80);
    if (chase || until > 16) {
      if (fabsf(p->pos_x) > b->edge - 4 && toward != home && dy > -14)
        return stick(0, 0);
      if (fabsf(dx) < 6 && until > 7 && a == 20)
        return stick(-80 * face, 0);
      return stick(80 * toward, 0);
    }
    if (a == 20 && until >= 2 && (b->style == PIVOT || b->style == CROSS))
      return stick(-80 * face, 0);
    return stick(0, 0);
  }
  if (b->pursuit && p->pos_y < -18 && dx * home > 0)
    steer = 80 * home;
  if (!ground && until <= 0 && (until & 1) == 0) {
    if (m == 1 && face != sign_dx && b->reverse && p->char_id == 18)
      m = 2;
    return strike(m, 1, face, sign_dx, steer);
  }
  if (((dy > 14 && until <= 10 && until >= 1) || p->pos_y < -26 ||
       b->style == JUMP_AGAIN) &&
      !b->attempt && p->jumps_left && !p->hitlag && !(b->prev.buttons & 1024) &&
      (free_air(a) || a == 203 || between(a, 75, 91))) {
    b->attempt = 1;
    return (Pad){.buttons = 1024, .main_x = steer};
  }
  if (p->speed_y_self < 0 && p->pos_y > 0 && dy < -3 && b->ff >= 0 &&
      until > b->ff)
    return stick(55 * sign(steer), -57);
  return stick(steer, 0);
}
