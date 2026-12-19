/* Pressure at short range. Attack as the current aerial lands and
   try to keep contact through an interruptible landing or platform lip.
   Raw inputs compete with normal movement, tech and escape proposals. */
static int link_move(Pilot *b, const Fighter *p, const Fighter *v, int tick, Pad *out) {
  const int a = p->action_id;
  const int face = p->facing ? 1 : -1;
  const int yoshi = p->char_id == 14;
  const float dx = v->pos_x - p->pos_x, dy = v->pos_y - p->pos_y;
  const float lead = (v->hitlag > 1  ? 0
                      : v->on_ground ? v->speed_ground_x_self
                                     : v->speed_air_x_self + v->speed_x_attack);
  const float gap = fabsf(dx);
  const int toward = sign(dx);
  const int ahead = sign(dx + (b->window + 1) * lead);
  const int side = fabsf(p->pos_x) > b->edge - 1.2f;
  const int close = gap < 8 + b->range * .42f;
  const int run = (b->pursuit ? ahead : toward) * 80;
  const int drift = close ? b->combo == 0   ? run
                            : b->combo == 1 ? b->dir * 80
                            : b->combo == 2 ? b->jump_x
                                            : -80 * face
                          : run;
  const int ready = !(b->prev.buttons & 1792) && !b->prev.c_x && !b->prev.c_y;
  if (p->hitstun || launch_lag(p) || caught(a) || between(a, 341, 345) || a == 252 ||
      a == 253 || a == 364 || a == 365) {
    if (p->hitstun || p->hitlag || !between(a, 75, 91))
      return matchup(b, p, v, tick, out);
  }
  if (p->hitlag > 1) {
    *out = stick(0, 0);
    return 1;
  }
  if (side && p->pos_y < -8)
    return 0;
  if (a == 24) {
    *out = stick(b->reverse ? -drift : drift, 0);
    if (b->style == FULL && dy > 7)
      out->buttons = 1024;
    if (b->style == JC && close && dy < 11)
      out->buttons = 16;
    return 1;
  }
  if (p->on_ground) {
    if (between(a, 213, 222) || a == 181 || a >= 341)
      return 0;
    const int free = free_floor(a);
    if (free)
      b->ground++;
    int floor = b->style == STAND || b->style == PIVOT || b->style == CROSS;
    /* Allow a pivot or one step if an escaping tech crosses our back.
       Release the attack to retry on the first interruptible frame. */
    *out = stick(run, 0);
    if (b->style == DROP && p->pos_y > 9 && dy < -6 && b->ground < 4) {
      *out = stick(0, -80);
      return 1;
    }
    if (b->style == PIVOT && a == 20 && close) {
      *out = stick(-face * 80, 0);
      return 1;
    }
    if (a != 18 && free && b->ground <= b->wait)
      return 1;
    if (gap > 23 && dy < 14 && !side)
      return 1;
    if (floor && gap < 16 + b->window && dy < 17 && dy > -13) {
      if (a != 18 && toward != face && b->style == PIVOT)
        *out = stick(-face * 80, 0);
      else if (ready)
        *out = strike(b->attack, 0, face, toward, 0);
      else
        *out = stick(0, 0);
      return 1;
    }
    if (b->reverse && close)
      out->main_x = -run;
    if (ready)
      out->buttons = 1024;
    else if (!free)
      *out = stick(0, 0);
    return 1;
  }
  if (between(a, 65, 69)) {
    const int chase = b->linger == 0 ? ahead * 80 : drift;
    *out = stick(chase, 0);
    if (p->speed_y_self < 0 && b->prev.main_y > -54 && p->pos_y > 0 &&
        (!side || p->pos_y > 12) && b->ff >= 0) {
      *out = stick(sign(chase) * 55, -57);
    }
    return 1;
  }
  if (!free_air(a) && !between(a, 75, 91))
    return 0;
  int at = b->air++;
  *out = stick(drift, 0);
  if (p->jumps_left && !(b->prev.buttons & 1024) &&
      ((yoshi && (b->style == JUMP_AGAIN || b->style == JC) && !side && at >= b->wait &&
        dy < 14) ||
       (dy > 19 && b->style == FULL))) {
    out->buttons = 2048;
    if (b->reverse)
      out->main_x = -80 * face;
    return 1;
  }
  if ((a == 27 || a == 28) && yoshi) {
    /* At most a couple of animation frames before canceling the jump. */
    if (p->action_frame < b->window / 2)
      return 1;
  } else if (at < b->wait || (gap > 18 + b->window && dy < 22 && !side)) {
    if (p->speed_y_self < 0 && dy < 1 && p->pos_y > 3)
      *out = stick(sign(drift) * 55, -57);
    return 1;
  }
  if (ready || (b->prev.buttons & 2048)) {
    int move = b->attack;
    if (move == 2 && b->reverse && face == toward && dy < 8)
      move = 0;
    *out = strike(move, 1, face, toward, move ? drift : 0);
  }
  return 1;
}
