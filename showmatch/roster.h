/* Options sampled from observed animation and resources. A return of zero
   hands the tick back to the common movement and defense pilot. */
static int roster_move(Pilot *b, const Fighter *p, const Fighter *v, int tick, Pad *out) {
  int a = p->action_id, c = p->char_id, face = p->facing ? 1 : -1;
  if (p->hitstun || p->hitlag || caught(a) || between(a, 213, 222) || between(a, 239, 243) ||
      a == 236 || between(a, 178, 184))
    return 0;
  int home = -sign(p->pos_x), ground = p->on_ground, t = p->action_frame;
  float dx = v->pos_x - p->pos_x, dy = v->pos_y - p->pos_y;
  int dir = sign(dx), toward = 80 * dir, in = 80 * home;
  float gap = fabsf(dx), side = fabsf(p->pos_x) - b->edge, y = p->pos_y;
  int off = side > 0 || y < -5;
  int land = ground && (free_floor(a) || a == 42 || between(a, 70, 74));
  int multi = (c == 4 || c == 15) && between(a, 341, 345);
  int air = !ground && (free_air(a) || multi || between(a, 75, 91));
  int jump = !(b->prev.buttons & 1024), special = !(b->prev.buttons & 512);
  int ready = !b->prev.c_x && !b->prev.c_y && !(b->prev.buttons & 256);
  int spacie = c == 1 || c == 22;
  /* Cancel the reflector on its first legal tick, keeping several
     directions and grounded or airborne follow-ups in competition. */
  if (spacie && between(a, 360, 369)) {
    *out = stick(b->swivel == 1 ? -toward : toward, 0);
    if ((ground || p->jumps_left) && jump)
      out->buttons = 1024;
    b->phase = 1;
    return 1;
  }
  if (spacie && (a == 353 || a == 354)) {
    float dx0 = (b->edge - 2) * sign(p->pos_x) - p->pos_x;
    float dy0 = (b->linger - 1) * 4 - y;
    int aim = (int)roundf(57.29578f * atan2f(dy0, dx0));
    *out = angle(aim + (b->rise - 4) * 2);
    return 1;
  }
  if ((c == 12 || c == 23 || c == 16 || c == 19 || c == 7) && !ground &&
      ((c == 16 && between(a, 356, 358)) || (c == 19 && between(a, 352, 354)) ||
       (c == 7 && between(a, 358, 360)) || ((c == 12 || c == 23) && between(a, 356, 358)))) {
    int second = (c == 12 || c == 23) && (a != 356 || t > 8);
    *out =
        second ? stick(in, b->swivel == 2 ? -14 : 0) : stick(home * (12 + 15 * b->swivel), 80);
    return 1;
  }
  if (c == 18 && between(a, 349, 366))
    return 0;
  if (c == 9 && between(a, 341, 348)) {
    /* Float, strike, then release jump in the portion of the attack
       that can convert directly into a grounded chase. */
    *out = stick(toward, 0);
    if (a < 344) {
      if (b->air++ >= b->wait && ready)
        *out = strike(b->attack % 5, 1, face, dir, toward);
      out->buttons |= 1024;
    } else if (t < contact_age[9][a - 343] + b->release)
      out->buttons = 1024;
    else if (tick % 2 == 0)
      out->l = 78;
    return 1;
  }
  if (c == 9 && (a == 24 || (!ground && air && y > -9 && b->phase < 2)) &&
      b->mode == SIGNATURE && b->swivel != 2) {
    *out = (Pad){.main_x = dir * 48, .main_y = -57, .buttons = 1024};
    return 1;
  }
  /* Aerial jump arcs on the multi-jump fighters have nonstandard action
     numbers. Do not classify them as a special that must run to completion. */
  if (air && (off || multi || c == 8 || c == 16 || c == 9)) {
    int drift = off ? in : toward;
    int badly = off && (y < -8 || side > 26);
    if ((c == 4 || c == 15) && p->jumps_left && jump && (p->speed_y_self < 0 || badly) &&
        (dy > 9 || badly) && (!multi || t > 6 + b->release)) {
      *out = (Pad){.main_x = drift, .buttons = 1024};
      return 1;
    }
    if (c == 15 && badly && special && (y < -16 || side > 20) &&
        (!p->jumps_left || (b->pursuit == 1 && side > 24))) {
      if (b->phase == 0) {
        *out = (Pad){.main_x = in, .buttons = 512};
        b->phase = 1;
      } else
        *out = stick(0, 80);
      return 1;
    }
    if (badly && b->mode == HOMING) {
      *out = stick(in, 0);
      if (p->jumps_left && jump && (p->speed_y_self < 0 || y < -15)) {
        out->buttons = 1024;
      } else if (!p->jumps_left && special && c != 15 && c != 14 && (y < -12 || side > 27) &&
                 p->speed_y_self < 1) {
        if ((spacie || c == 10 || c == 17) && b->pursuit == 1 && y > -10)
          *out = (Pad){.main_x = in, .buttons = 512};
        else if (c == 13 && b->reverse && y > -20 && face == home)
          *out = (Pad){.buttons = 16};
        else
          *out = (Pad){.main_x = home * 24, .main_y = 75, .buttons = 512};
      }
      return 1;
    }
    if ((c == 8 || c == 16 || c == 9) && !off && p->jumps_left && jump && b->phase == 0 &&
        dy < 18 && gap < 30) {
      *out = (Pad){.main_x = toward, .buttons = 1024};
      b->phase = 1;
      return 1;
    }
    if (multi || (b->phase == 1 && !off)) {
      *out = stick(drift, 0);
      if (ready && b->air++ >= b->wait)
        *out = strike(b->attack % 5, 1, face, dir, drift);
      return 1;
    }
  }
  if (c == 15 && (a == 363 || a == 364)) {
    *out = stick(0, 80);
    return 1;
  }
  if (c == 10 && between(a, 343, 346)) {
    *out = stick(off ? in : toward, 0);
    if (special && b->pursuit)
      out->buttons = 512;
    return 1;
  }
  if (off && !ground && between(a, 341, 589) && c != 4 && c != 15) {
    *out = stick(in, 0);
    return 1;
  }
  if (b->mode != SIGNATURE)
    return 0;
  if (a == 24) {
    if (b->phase == 1 && spacie && b->swivel == 1 && t >= contact_age[c][0] - 1) {
      *out = air_dodge(dir * 72, -34);
      b->phase = 2;
    } else if (b->phase == 1 && spacie && b->swivel == 2 && t > 0) {
      *out = (Pad){.buttons = 16};
      b->phase = 2;
    } else
      *out = stick(toward, 0);
    return 1;
  }
  if (!land && !air)
    return 0;
  if (!off && spacie && gap < 13 && fabsf(dy) < 12 && b->phase == 0 && special) {
    *out = strike(12, !ground, face, dir, 0);
    return 1;
  }
  if (!off && gap < 12 && fabsf(dy) < 10 && special &&
      (c == 15 || (c == 2 && b->reverse) || c == 0 || c == 17)) {
    *out = strike(c == 15 ? 12 : 11, !ground, face, dir, 0);
    return 1;
  }
  if (!off && gap < 26 && b->phase && ready) {
    *out = strike(b->attack % 5, !ground, face, dir, toward);
    return 1;
  }
  if (gap > 21 && gap < 78 && fabsf(dy) < 23 && special && !off && tick >= b->wait) {
    int projectile = spacie || c == 0 || c == 21 || c == 17 || c == 6 || c == 20 || c == 12 ||
                     c == 23 || c == 13 || c == 8 || c == 7 || c == 10 || c == 16 || c == 24;
    if (projectile && face == dir && b->phase == 0) {
      if (ground && spacie && b->linger) {
        *out = (Pad){.main_x = dir * 65, .buttons = 1024};
        return 1;
      }
      int move = (c == 6 || c == 20 || c == 13 || c == 8) ? 10 : 9;
      *out = strike(move, !ground, face, dir, 0);
      b->phase = 2;
      return 1;
    }
  }
  /* Pivot and immediate dash cancel into a close tilt, grab or smash. */
  if (land && gap < 26 && (a == 20 || a == 18) && dy < 15 && !off) {
    if (a == 20 && b->phase == 0) {
      *out = stick(-80 * face, 0);
      b->phase = 1;
    } else if (ready)
      *out = strike(1 + b->attack % 7, 0, face, dir, 0);
    else
      *out = stick(0, 0);
    return 1;
  }
  return 0;
}
