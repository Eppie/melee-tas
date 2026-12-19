/* Optional routes through a ledge contest. Return 0 to use the ordinary
   combat pilot. All conditions are observations before this pad is read.
   SURF is the threatened port, RETURN chases the ledge. */
static int shore(Pilot *b, const Fighter *p, const Fighter *v, int tick,
                 Pad *out) {
  int a = p->action_id, f = p->facing ? 1 : -1;
  int home = -sign(p->pos_x), in = home * 80, across = 80 * b->dir;
  int toward = 80 * sign(v->pos_x - p->pos_x);
  int release = b->release, yoshi = p->char_id == 14;
  float outside = fabsf(p->pos_x) - b->edge;
  float y = p->pos_y;
  if (b->mode == BACKSTEP || b->mode == HARRY) {
    int evade = b->mode == BACKSTEP;
    float gap = fabsf(v->pos_x - p->pos_x);
    int x = (gap > 10 ? toward : b->dir*80);
    if (p->hitstun || (p->hitlag && launch_lag(p))) {
      *out = defense(b,p,tick);
      if (p->hitlag < 2 && p->hitstun > 2 && (b->pursuit & 1))
        out->main_x = x;
      return 1;
    }
    if (p->hitlag)
      return 0;
    if (a == 24) {
      *out = stick(evade ? b->jump_x : x,0);
      if (b->style == FULL)
        out->buttons = 1024;
      return 1;
    }
    if (a == 43 || a == 236) {
      *out = stick(0,0);
      return 1;
    }
    if (p->on_ground) {
      *out = stick(0,0);
      if (!free_floor(a))
        return 1;
      int at = b->ground++;
      if (a == 20 && b->reverse && at == b->wait && at > 0) {
        out->main_x = -80*f;
      } else if ((!evade && gap > b->range + 12) || at < b->wait) {
        out->main_x = x;
        if (y > 12 && v->pos_y < y-6 && b->style == DROP && at < 2)
          *out = stick(0,-80);
      } else {
        out->buttons = 1024;
        out->main_x = evade ? b->jump_x : x;
      }
      return 1;
    }
    if (free_air(a) || between(a,75,91)) {
      int at = b->air++;
      *out = stick(evade ? (b->swivel ? -80*f : b->move_x) :
                   (gap < 10 && b->coast ? -sign(p->speed_air_x_self)*80 : x),0);
      if (evade) {
        float level = landing_target(b->world, p->pos_x, y, 2.0f);
        float height = y - (level <= y + 5 ? level : 0);
        if (p->jumps_left && b->style == JUMP_AGAIN && at >= b->release &&
            !(b->prev.buttons & 1024) && a!=27 && a!=28) {
          out->buttons = 1024;
        } else if ((a==27 || a==28) && level != 0 && height > -1 && height < 4) {
          *out = air_dodge(-80*f,0);
        } else if ((height < .3f + b->delay*.52f && p->speed_y_self < 0) ||
                   (a == 25 || a == 26)) {
          int slope = (a == 25 || a == 26 ? 18 : 5)+b->rise*2;
          if (p->speed_y_attack > .25f)
            slope = 27 + b->rise * 4;
          *out = air_dodge(-f*(int)sqrtf(6400-slope*slope),-slope);
        }
      } else if (p->jumps_left && at >= b->rise && b->style == JUMP_AGAIN &&
                 !(b->prev.buttons & 1024)) {
        out->buttons = 1024;
      } else if (p->speed_y_self < 0 && b->reverse && y > v->pos_y + 8) {
        *out = stick(sign(x)*55,-57);
      }
      return 1;
    }
    return 0;
  }
  if (b->mode == BREAKWATER) {
    /* Dispute a recovery. Jump, swing or drift on the first actionable
       frame out of damage. Chase past a one-frame landing when possible. */
    if (p->hitlag || p->hitstun > 1)
      return 0;
    int x = b->swivel == 0 ? 0 : b->swivel == 1 ? b->move_x : in;
    if (between(a, 75, 91) && outside > -14 && p->jumps_left &&
        b->style != STAND && b->air++ >= b->wait) {
      *out = stick(x, 0);
      if (!(b->prev.buttons & 1024))
        out->buttons = 1024;
      return 1;
    }
    if (!p->on_ground && !p->hitstun &&
        (between(a, 65, 69) || free_air(a))) {
      int dx = outside < -1 ? across : x;
      *out = stick(dx, 0);
      if (free_air(a) && b->air++ >= b->wait && !b->prev.buttons &&
          !b->prev.c_x && !b->prev.c_y)
        *out = strike(b->attack, 1, f, sign(toward), dx);
      return 1;
    }
    if (between(a, 70, 74)) {
      *out = stick(across, 0);
      return 1;
    }
    return 0;
  }
  if (b->mode == SURF && (p->hitstun || (p->hitlag && launch_lag(p)))) {
    /* Observation includes the launch tick. Feed ASDI before it, then
       steer into the face for the tech instead of carrying the DI. */
    *out = defense(b, p, tick);
    if (p->hitlag == 2) {
      out->main_x = b->di.main_x;
      out->main_y = b->di.main_y;
      out->c_x = b->asdi.main_x;
      out->c_y = b->asdi.main_y;
    } else if (p->hitlag < 2) {
      out->main_x = in;
      out->main_y = out->c_x = out->c_y = 0;
      out->buttons &= 32;
    }
    return 1;
  }
  if (p->hitstun || (p->hitlag && launch_lag(p)))
    return 0;
  if (b->mode == COAST) {
    /* Aerial challenge from a ledge or a platform. Time the move with
       respect to the jump, so different release frames remain compatible. */
    if (a == 252 || a == 253) {
      *out = (a == 252 || b->timer < release / 2) ? stick(0, 0) : stick(-in, 0);
      return 1;
    }
    if (p->hitlag)
      return 0;
    int x = b->drift < 4 ? 0 : b->drift < 6 ? b->move_x : across;
    if (a == 27 || a == 28 || a == 25 || a == 26) {
      int next = p->action_frame >= b->wait;
      *out = stick(b->swivel && !next ? across : x, 0);
      if (next && !(b->prev.buttons & 256) && !b->prev.c_x && !b->prev.c_y)
        *out = strike(b->attack, 1, f, sign(across), b->attack ? x : 0);
      return 1;
    }
    if (between(a, 65, 69)) {
      if (b->coast == 0 && p->action_frame > b->rise)
        x = toward;
      *out = stick(x, (p->speed_y_self < 0 && b->ff > 3 && y > 1) ? -80 : 0);
      return 1;
    }
    if (a == 24 || (p->on_ground && (free_floor(a) || a == 43))) {
      *out = stick(across, 0);
      if (a != 24 || b->style == FULL)
        out->buttons = 1024;
      return 1;
    }
    if (free_air(a)) {
      *out = stick(b->swivel ? across : x, 0);
      if (p->jumps_left && !(b->prev.buttons & 1024) && b->air++ >= release) {
        out->buttons = 1024;
        out->main_x = b->pursuit ? across : b->jump_x;
      } else if (!p->jumps_left && b->air++ >= b->wait)
        *out = strike(b->attack, 1, f, sign(across), b->attack ? x : 0);
      return 1;
    }
    return 0;
  }
  if (b->mode == SURF) {
    if (a == 203 || a == 204 || a == 202) {
      *out = stick(in, 0);
      if (a == 202 || (a == 203 && p->action_frame == 0 &&
                       b->timer == b->release))
        out->buttons = 1024;
      int near_floor = y >= -3.8f && y < .5f;
      if (a != 202 && (b->coast ? near_floor :
                       (p->action_frame >= 2 + b->rise && y > -9)) &&
          !(b->prev.buttons & 32))
        *out = air_dodge(in, 0);
      return 1;
    }
    if (a == 236 || a == 43) {
      *out = stick(0, 0);
      return 1;
    }
    if (a == 252 || a == 253 || free_air(a)) {
      *out = stick(in, 0);
      if (a == 252)
        *out = stick(0, 0);
      else if (a == 253)
        *out = stick(-in, 0);
      else if (p->jumps_left && !(b->prev.buttons & 1024))
        out->buttons = 1024;
      else if (y > -4 && p->action_frame >= b->rise)
        *out = air_dodge(in, 0);
      return 1;
    }
    return 0;
  }
  if (b->mode == RETURN) {
    if (p->hitlag || between(a, 65, 74) || a == 42 || a == 43 ||
        (p->on_ground && outside > -15)) {
      *out = stick(b->coast ? -in : toward, 0);
      return 1;
    }
    if (a == 252 || a == 253) {
      *out = a == 252 ? stick(0, 0) : stick(-in, 0);
      b->ledge = 1;
      b->air = 0;
      return 1;
    }
    if (free_air(a)) {
      int at = b->air++;
      int x = yoshi && b->ledge && b->swivel == 2 ? b->move_x : in;
      *out = stick(x, 0);
      if (p->jumps_left && !(b->prev.buttons & 1024) &&
          (b->ledge ? at >= release : outside > 0 && at >= b->rise)) {
        out->buttons = 1024;
      } else if (b->ledge && (a == 27 || a == 28) &&
                 p->action_frame >= b->wait && !b->prev.buttons) {
        *out = strike(b->attack, 1, f, home, b->coast ? in : 0);
      }
      return 1;
    }
    return 0;
  }
  return 0;
}
