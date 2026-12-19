/* Optional singles primitives. Use observed character IDs rather than a
   fixed assignment of ports. Keep the ordinary pilot as a fallback. */
static int yoshi_block(const Fighter *p, const Fighter *old, const Fighter *q,
                       const Fighter *other) {
  return p->char_id == 14 && (p->action_id == 345 || p->action_id == 344) &&
         p->action_id != old->action_id && q->hitlag > other->hitlag;
}

static int matchup(Pilot *b, const Fighter *p, const Fighter *v, int tick,
                   Pad *out) {
  int a = p->action_id, yoshi = p->char_id == 14, face = p->facing ? 1 : -1;
  float y = p->pos_y, dx = v->pos_x - p->pos_x;
  float outside = fabsf(p->pos_x) - b->edge;
  int home = -80 * sign(p->pos_x), toward = 80 * sign(dx);
  int busy = (p->hitstun || (p->hitlag && launch_lag(p)));
  if (busy && b->mode != FIXED_SDI && b->hitlag && b->window != 3) {
    *out = defense(b, p, tick);
    if (p->hitlag == 2) {
      out->main_x = b->di.main_x;
      out->main_y = b->di.main_y;
      out->c_x = b->asdi.main_x;
      out->c_y = b->asdi.main_y;
    }
    if (p->hitlag < 2 && b->mode == WALL) {
      out->main_x = home;
      out->main_y = out->c_x = out->c_y = 0;
    }
    if (p->hitstun == 1 && !p->hitlag && !p->on_ground && p->jumps_left &&
        (y < -8 || b->style == JUMP_AGAIN) && !(b->prev.buttons & 1024)) {
      out->buttons = 1024;
      out->main_x = outside > -2 ? home : b->jump_x;
    }
    return 1;
  }
  if (p->hitlag || busy || caught(a) || b->mode == TRANSIT)
    return 0;
  if (yoshi) {
    if (between(a,341,345)) {
      /* Release the egg, jump or grab on parry. */
      *out = stick(b->pursuit ? toward : b->jump_x, 0);
      if ((a == 345 || !(tick & 1)) && !(b->prev.buttons & 1024))
        out->buttons = b->attack == 7 ? 16 : 1024;
      if (b->style == PARRY)
        b->style = b->combo ? JUMP_AGAIN : HOP;
      return 1;
    }
    if (a == 364 || a == 365) {
      *out = stick(b->move_x, 0);
      if (p->action_frame < b->range)
        out->buttons = 512;
      if (outside > -3 && p->action_frame > 12)
        out->main_x = home;
      return 1;
    }
    int recover = outside > 1 || y < -5;
    if (!p->on_ground && free_air(a) && recover && b->mode != TRADE &&
        (b->mode == RECOVER || p->pos_y < -15 || b->pursuit)) {
      *out = stick(home, 0);
      if (p->jumps_left && !(b->prev.buttons & 1024) &&
          (p->speed_y_self < -.15f || y < -15 || b->style == JUMP_AGAIN)) {
        out->buttons = 1024;
      } else if (!p->jumps_left && y > -6 && (a == 27 || a == 28) &&
                 fabsf(dx) < b->range+4 && p->action_frame >= b->delay+6 &&
                 b->attack < 9 && v->pos_y-y < 20 && y >= 0) {
        *out = strike(b->attack,1,face,sign(dx),home);
      } else if (!p->jumps_left && p->speed_y_self < 0 && outside > -3 &&
                 (b->style == WAVE || y < -4) && !(b->prev.buttons & 32)) {
        /* Egg Throw has no recovery lift. Angle an air dodge at the lip. */
        int angle = y < -12 ? 68 : y < 2 ? 54 : 0;
        *out = air_dodge(sign(home) * (angle > 60 ? 41 : angle ? 59 : 80), angle);
      }
      return 1;
    }
    if ((a == 27 || a == 28) && p->pos_y > 0 && b->style == JUMP_AGAIN &&
        b->mode != TRADE && b->attack < 9) {
      *out = stick(b->pursuit ? toward : b->move_x, 0);
      if (p->action_frame >= b->delay && !b->prev.c_x && !b->prev.c_y)
        *out = strike(b->attack,1,face,sign(dx),b->attack ? out->main_x : 0);
      return 1;
    }
    if (p->on_ground && free_floor(a) && b->style == PARRY &&
        fabsf(dx) < 24 && v->pos_y-y < 22 && v->pos_y-y > -20 &&
        (between(v->action_id,44,69) || v->action_id >= 347)) {
      if (b->linger-- <= 0) {
        *out = (Pad){.buttons = 32, .r = 140};
        return 1;
      }
      *out = stick(b->reverse ? -toward : 0, 0);
      return 1;
    }
  } else {
    if ((a == 203 || a == 204) && y > -4 && y < .6f &&
        b->style == WAVE && !(b->prev.buttons & 32)) {
      *out = air_dodge(home,0);
      return 1;
    }
    /* Double-jump horizontal wavelands and backward slide into walk. */
    if ((a == 27 || a == 28) && (b->ledge || b->style == WAVE)) {
      float platform = b->ledge ? 0 : landing_target(b->world, p->pos_x, y, 3.0f);
      if (y < 1 && platform > 0)
        platform = 0;
      int x = b->ledge || outside > -2 ? home : (b->reverse ? -80*face : toward);
      *out = stick(x,0);
      if (y-platform > -4.5f + b->window*.65f && y-platform < 1.3f) {
        *out = air_dodge(x,0);
        b->ledge = 0;
        b->style = HOP;
      } else if (p->speed_y_self < 0 && y < 0)
        return 0;
      return 1;
    }
    if (a == 43 && p->speed_ground_x_self*face < -.10f && b->combo) {
      *out = stick(face*(22 + b->window),0);
      return 1;
    }
    if (between(a,15,17) && p->speed_ground_x_self*face < -.04f &&
        b->prev.main_x*face > 0 && b->prev.main_x*face < 32 &&
        b->ground++ < b->delay) {
      *out = stick(b->prev.main_x,0);
      return 1;
    }
    if (p->on_ground && a == 24 && b->style == WAVE && b->pursuit &&
        v->pos_y > 9) {
      *out = stick(toward,0);
      return 1;
    }
    if ((a == 25 || a == 26) && p->jumps_left && b->style == WAVE &&
        b->pursuit && v->pos_y > 9) {
      *out = (Pad){.main_x=toward, .buttons=1024};
      return 1;
    }
  }
  return 0;
}
