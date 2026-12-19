/* Short movement phrases for the free player while a stock is being replaced.
   Each phrase is scored by its actual transitions and final position. */
static Pad footwork(Pilot *b, const Fighter *p) {
  const int a = p->action_id;
  const int face = p->facing ? 1 : -1;
  const int inward = p->pos_x > 0 ? -1 : 1;
  if (a == 252 || a == 253) {
    b->ledge = 1;
    return stick(a == 252 ? 0 : -80 * inward, 0);
  }
  if (b->ledge && !p->on_ground) {
    if (a == 29 && p->jumps_left)
      return (Pad){.buttons = 1024, .main_x = inward * 80};
    if ((p->char_id==25 || p->char_id==14) && (a==27 || a==28) &&
        p->pos_y>(p->char_id==14?-6.5f:-4.5f) &&
        fabsf(p->pos_x)<b->edge+.5f) {
      b->ledge=0;
      return air_dodge(80*inward,0);
    }
    if (p->pos_y > -.65f && a != 236) {
      b->ledge = 0;
      return air_dodge(73 * inward, -32);
    }
    return stick(80 * inward, 0);
  }
  if (p->hitlag)
    return stick(0, 0);
  if (p->on_ground && a != 24) {
    if (a == 43 || a == 42 || between(a, 70, 74)) {
      b->phase = 0;
      return stick(b->reverse ? inward * 80 : 0, 0);
    }
    if (!free_floor(a))
      return stick(0, 0);
    b->ledge = 0;
    if (b->phase == 0) {
      b->phase = 1;
      b->ground = 0;
      b->air = 0;
      b->dir = (fabsf(p->pos_x) > 27 || pick(&b->r, 3)) ? inward : -inward;
      b->jump_x = b->dir * 80;
      b->move_x = pick(&b->r, 3) ? b->jump_x : -b->jump_x;
      b->dash = 2 + pick(&b->r, 7);
      b->delay = pick(&b->r, 9);
      b->wait = pick(&b->r, 3);
      b->reverse = pick(&b->r, 2);
      b->combo = 0;
      b->style = pick(&b->r, 8);
      if ((p->char_id==25 || p->char_id==14) && pick(&b->r,3)) {
        b->style=6+pick(&b->r,2);
        b->delay=pick(&b->r,4)+(p->char_id==14?3:0);
        if (p->pos_y<5 && fabsf(p->pos_x)<28 && pick(&b->r,2)) {
          b->dir=-inward;
          b->jump_x=b->dir*80;
        }
      }
      if (b->style == 0 && p->pos_y > 4)
        b->style = 1;
    }
    int u = b->ground++;
    int d = b->dir;
    if (b->style == 0) {
      /* Start forward, moonwalk backward, reverse the run for one frame
         and cancel it into a boost. Chain if there's still room. */
      if (u < b->dash)
        return stick(80 * d, 0);
      if (u == b->dash)
        return stick(-80 * d, 0);
      if (u == b->dash + 1)
        return stick(-64 * d, 0);
      if (u <= b->dash + 5)
        return stick(62 * d, 0);
      if (a == 20 && face != d && p->speed_ground_x_self * d > .09f &&
          p->action_frame >= (p->char_id == 18 ? 22 : 15))
        return stick(-52 * d, -60);
      if (a == 19 && p->action_frame >= (p->char_id == 18 ? 28 : 20)) {
        /* The new input is sampled before the old turnaround animates
           its last frame. It produces TURN then DASH with no RUN in between. */
        if (++b->combo < 2 && p->pos_x * d < 12) {
          b->ground = b->dash;
          return stick(-80 * d, 0);
        }
        b->phase = 0;
      }
      if (u > 73 || p->pos_x * d > 56)
        b->phase = 0;
      return stick(80 * d, 0);
    }
    if (b->style == 1) {
      if (u > b->dash + 4)
        b->phase = 0;
      if (a == 20 && b->timer >= b->wait)
        return stick(-face * 80, 0);
      if (a == 18)
        return stick(-face * 80, 0);
      return stick(80 * d, 0);
    }
    if (b->style == 2) {
      if (u == 0)
        return stick(-80 * d, 0);
      if (u <= 1)
        return stick(-64 * d, 0);
      if (u < 5)
        return stick(62 * d, 0);
      if (u <= b->dash + 7)
        return stick(80 * d, 0);
    }
    if ((p->char_id==25 || p->char_id==14) && b->style>=6 && p->pos_y>15 && u<2)
      return stick(0,-80);
    if (b->style == 3 && p->pos_y > 5 && u < 2)
      return stick(0, -80);
    if (u < b->dash && fabsf(p->pos_x + 3 * p->speed_ground_x_self) < b->edge - 1.35f)
      return stick(80 * d, 0);
    return (Pad){.buttons = 1024, .main_x = b->jump_x};
  }
  if (a == 24) {
    b->air = 0;
    return (Pad){.main_x = b->jump_x, .buttons = b->style == 7 ? 1024 : 0};
  }
  if (a == 236)
    return stick(0, 0);
  if (free_air(a)) {
    int at = b->air++;
    if ((p->char_id==25 || p->char_id==14) && b->style>=6) {
      int dx = fabsf(p->pos_x)>56 ? 80*inward : b->jump_x;
      if (p->jumps_left && at>=b->delay && p->pos_y < 16 && !(b->prev.buttons&1024))
        return (Pad){.buttons=1024,.main_x=dx};
      float level = landing_target(b->world, p->pos_x, p->pos_y, 3.25f);
      float height = p->pos_y - level;
      if ((a==27 || a==28) && level != 0 &&
          height>(p->char_id==14 ? -6.5f : -4.3f)+b->window*.6f && height<.9f) {
        int slide=fabsf(p->pos_x)>50 ? inward*80 : b->move_x;
        return air_dodge(slide,0);
      }
      return stick(dx,0);
    }
    if (fabsf(p->pos_x) > 52)
      b->move_x = inward * 80;
    if ((b->style == 6 || b->style == 7) && p->jumps_left && at == b->delay + 3)
      return (Pad){.buttons = 1024, .main_x = b->move_x};
    if (b->style == 4 ||
        (at >= b->delay && b->style != 6 && (b->style != 7 || at > 16))) {
      int h = pick(&b->r, 27) + 48;
      return air_dodge(sign(b->move_x) * h, -(int)sqrtf(6370 - h * h));
    }
    if (p->speed_y_self < 0 && b->reverse)
      return stick(54 * sign(b->move_x), -58);
    return stick(b->move_x, 0);
  }
  return stick(80 * inward, 0);
}
