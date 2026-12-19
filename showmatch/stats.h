/* Joint events between two branch points. These describe physical changes,
   not requests from the controller proposal. */
enum {
  PIVOT_HIT = 1 << 0,
  MOON_HIT = 1 << 1,
  EDGE_CANCEL = 1 << 2,
  SLIDE = 1 << 3,
  WALL_TECH = 1 << 4,
  CEIL_TECH = 1 << 5,
  TECH_JUMP = 1 << 6,
  NOLAG = 1 << 7,
  WAVE_CANCEL = 1 << 8,
  TEETER = 1 << 9,
  LEDGE_DASH = 1 << 10,
  TECH = 1 << 11,
  POWERSHIELD = 1 << 12,
  SHIELD = 1 << 13,
  TRADE_STOP = 1 << 14,
  GRAB = 1 << 15,
  BREAK = 1 << 16,
  TRUE_HIT = 1 << 17,
  ATTACKED = 1 << 18,
  NEAR_LEDGE = 1 << 19,
  VULNERABLE = 1 << 20,
  PIVOT_TURN = 1 << 21,
  T_DROP = 1 << 22,
  CORNER = 1 << 23,
  SLIP = 1 << 24,
  LEDGE_GRAB = 1 << 25,
  HIT = 1 << 26,
  METEOR_CANCEL = 1 << 27,
  GROUND_TECH = 1 << 28,
  OUT_OF_STUN = 1 << 29,
  BOOST_RUN = 1 << 30
};

typedef struct {
  int32_t flags, move, box, whiff, idle, free, miss, clumsy, halo, attack_at,
      launch_at, tech_at, arrive_at, death_at, last_stun, earliest, boost_laps,
      lull;
  float dmg, distance, lowest, closest, travel;
  /* Split movement that can be directed by the player from launch knockback
     and SDI. An opponent flying off the top cannot masquerade as a chase. */
  float stride, slide_di, takeoff, steps, still, floor_move, jump_land;
} Stats;

int stats_bytes(void) { return sizeof(Stats); }

static int countable(int a) {
  return between(a, 44, 69) || a == 212 || a == 214 || a == 219 || a == 220 ||
         a == 221 || a == 222 || a >= 341;
}

static void measure(const Sample *root, const Sample *line, int n, Stats *z) {
  int prev[2] = {-1, -1}, age[2] = {1, 1};
  int idle[2] = {0}, shield[2] = {0}, broken[2] = {0}, behind[2] = {0},
      air[2] = {0};
  int dash_chain[2] = {0}, previous_boost[2] = {0};
  int drop[2] = {-60, -60}, ledge[2] = {0}, pivot[2] = {-60, -60},
      moon[2] = {-60, -60}, teeter[2] = {-60, -60};
  for (int j = 0; j < 2; j++) {
    z[j] =
        (Stats){.lowest = root->p[j].pos_y, .closest = 999, .earliest = n + 1};
  }
  const Sample *past = root;
  int unopposed = 0;
  for (int t = 0; t < n; t++) {
    const Sample *next = line + t;
    int active = 0;
    for (int j = 0; j < 2; j++) {
      Stats *v = z + j;
      const Fighter *p = &next->p[j], *q = &next->p[1 - j], *old = &past->p[j];
      int a = p->action_id, b = old->action_id;
      int begin = a != b;
      /* Hitlag can keep an outcome visible for several samples. Count
         only the first, even if the landing action never appeared. */
      if ((lcancel(next, j) == 2 && lcancel(past, j) != 2) ||
          (begin && between(a, 70, 74) && next->since_trigger[j] >= 7))
        v->miss++;
      if (a <= 13 || p->hitstun || p->hitlag || caught(a) ||
          between(a, 199, 204) || between(a, 239, 243) || countable(a) ||
          p->pos_y < -10 || p->hurtbox_state)
        active = 1;
      float x = p->pos_x, y = p->pos_y;
      if (y < v->lowest && a > 13)
        v->lowest = y;
      if (a > 13 && b > 13)
        v->travel += fabsf(x - old->pos_x);
      if (a > 13 && q->action_id > 13) {
        float dx = fabsf(x - q->pos_x), dy = fabsf(y - q->pos_y);
        v->distance = dx + dy * .85f;
        if (v->distance < v->closest)
          v->closest = v->distance;
        if (b > 13) {
          float h = fabsf(x - old->pos_x);
          if (old->hitlag > 1)
            v->slide_di += h;
          if (!old->hitlag && !old->hitstun && !caught(b) &&
              !between(b, 239, 243)) {
            v->stride += fminf(h, 4.0f);
            if (h < .22f && fabsf(y - old->pos_y) < .22f)
              v->still++;
            if (between(b, 44, 64))
              v->floor_move++;
            if (begin && (between(a, 15, 21) || a == 24 || a == 27 ||
                          a == 28 || between(a, 39, 41) || a == 43 ||
                          a == 236 || a == 244 || a == 245))
              v->steps++;
            if (begin && ((a >= 25 && a <= 28) || a == 29 || a == 203))
              v->takeoff++;
          }
        }
      }
      if (p->stocks < old->stocks && !v->death_at)
        v->death_at = t + 1;
      if (p->hitstun || caught(a) || between(a, 239, 243))
        v->last_stun = t + 1;
      if (!p->hitstun && !p->hitlag && a > 13 &&
          (free_air(a) || free_floor(a))) {
        v->free++;
        if (v->earliest > t)
          v->earliest = t;
      }
      if (a == 14 || a == 246 || a == 253 || a == 13) {
        if (++idle[j] > 2)
          v->idle++;
        if (a == 13)
          v->halo++;
      } else
        idle[j] = 0;
      if (a == 236 && ++air[j] >= 9)
        v->clumsy++;
      if (a == 20 && p->speed_ground_x_self * (p->facing ? 1 : -1) < -.3f) {
        if (++behind[j] >= 2)
          moon[j] = t;
      } else
        behind[j] = 0;
      if (a == 182 || a == 178 || a == 179)
        shield[j]++;
      if (begin) {
        if (a == 19 && b == 21 && age[j] == 1 && prev[j] == 20 &&
            old->speed_ground_x_self * (old->facing ? 1 : -1) < 0) {
          v->flags |= BOOST_RUN;
          previous_boost[j] = 1;
          int laps = dash_chain[j] ? 2 : 1;
          if (laps > v->boost_laps)
            v->boost_laps = laps;
          dash_chain[j] = 0;
        } else if (b == 19) {
          dash_chain[j] = (a == 18 && previous_boost[j]);
          previous_boost[j] = 0;
        } else if (!((a == 20 && b == 18 && age[j] == 1) ||
                     (a == 21 && b == 20))) {
          dash_chain[j] = 0;
        }
        if (a == 236)
          air[j] = 0;
        if (a == 178 || a == 182)
          shield[j] = 1;
        if (a == 181) {
          v->flags |= shield[j] <= 2 && p->shield_hp >= old->shield_hp - .4f
                          ? POWERSHIELD
                          : SHIELD;
          shield[j] = 20;
        }
        if (a == 205)
          v->flags |= BREAK;
        if (a == 237)
          v->flags |= TRADE_STOP;
        if (a == 223 || a == 226 || a == 275)
          v->flags |= GRAB;
        if (a == 183 || a == 191 || a == 247 || a == 248 || a == 47 || a == 48)
          v->miss++;
        if (a == 235 || a == 233 || a == 234)
          v->clumsy += 20;
        if (a == 245)
          teeter[j] = t;
        if (b == 245 && age[j] == 1)
          v->flags |= TEETER;
        if (a == 251 && b == 20 && prev[j] == 18 && t - teeter[j] <= 4)
          drop[j] = t;
        if (a == 252) {
          ledge[j] = t + 1;
          v->flags |= LEDGE_GRAB;
          if (t - drop[j] <= 21)
            v->flags |= T_DROP;
        }
        if (a == 14 && !old->on_ground && between(b, 25, 34))
          v->flags |= NOLAG;
        if (a==43 && (b==27 || b==28) && (p->char_id==25 || p->char_id==14))
          v->jump_land=fmaxf(v->jump_land,fabsf(p->speed_ground_x_self));
        if (a == 43 && (b == 236 || b==27 || b==28) && ledge[j] && t - ledge[j] <= 25)
          v->flags |= LEDGE_DASH;
        if (a == 29 && old->on_ground)
          v->flags |= SLIP;
        if (age[j] == 1 && a == 29) {
          if (between(b, 70, 74))
            v->flags |= EDGE_CANCEL;
          if (between(b, 199, 201))
            v->flags |= SLIDE;
        }
        if (age[j] == 1 && b == 43 && (a == 29 || a == 245))
          v->flags |= WAVE_CANCEL;
        if (b == 18 && age[j] == 1 && prev[j] == 20) {
          pivot[j] = t;
          v->flags |= PIVOT_TURN;
        }
        if (countable(a) && !(p->char_id == 14 && between(a, 341, 345))) {
          v->attack_at = t + 1;
          v->flags |= ATTACKED;
          if (t - pivot[j] <= 1)
            v->flags |= PIVOT_HIT;
          if (t - moon[j] <= 6)
            v->flags |= MOON_HIT;
          if (fabsf(x) > main_edge(next) - .65f &&
              fabsf(x) < main_edge(next) + .01f && p->on_ground)
            v->flags |= CORNER;
          if (broken[j] && !(p->hitlag || b == 44 || b == 45 || b >= 341))
            v->whiff++;
          broken[j] = 1;
        }
        if (between(a, 199, 204)) {
          v->tech_at = t + 1;
          v->flags |= TECH;
          if (a <= 201)
            v->flags |= GROUND_TECH;
          if (a == 202 || a == 203)
            v->flags |= WALL_TECH;
          if (a == 203)
            v->flags |= TECH_JUMP;
          if (a == 204)
            v->flags |= CEIL_TECH;
        }
        if (old->hitstun > 1 && (a == 27 || a == 28 || a >= 341))
          v->flags |= METEOR_CANCEL;
        if (a > 13 && b <= 13)
          v->arrive_at = t + 1;
        prev[j] = b;
        age[j] = 1;
      } else
        age[j]++;
      if (yoshi_block(p, old, q, &past->p[1-j]))
        v->flags |= a == 345 ? POWERSHIELD : SHIELD;
      if (a > 13 && p->pos_y < 0 && fabsf(x) > main_edge(next) - 2.35f)
        v->flags |= NEAR_LEDGE;
      if (!p->hitlag && old->hitlag && p->hitstun)
        v->launch_at = t + 1;
      if (p->percent > old->percent + .001f &&
          (next->h[j].kind ||
           (p->hitstun && (p->percent - old->percent > 1.01f ||
                           between(b, 239, 243) || b == 275)))) {
        v->dmg += p->percent - old->percent;
        v->flags |= HIT;
        if (old->hitstun || caught(b) || between(b, 239, 243))
          v->flags |= TRUE_HIT;
        if (old->hurtbox_state != 0 && p->hurtbox_state == 0)
          v->flags |= VULNERABLE;
        if (!old->hitstun && v->last_stun == t)
          v->flags |= OUT_OF_STUN;
        v->move =
            next->h[j].action ? next->h[j].action : past->p[1 - j].action_id;
        /* Both Fox's blaster and Illusion deal item damage. Only Illusion
           gives Marth hitlag. A laser can land after Fox changes action. */
        if (next->h[j].kind == 2 && (q->char_id == 1 || q->char_id == 22)) {
          if (p->hitlag && between(q->action_id, 347, 352))
            v->move = q->action_id;
          else
            v->move = 342;
        }
        int stars = next->status & STAR_MASK;
        if (next->h[j].kind == 2 &&
            (q->char_id == 14 || (p->char_id == 14 && stars)))
          v->move = stars==2 ? 369 : stars==1 ? 364 :
                     q->char_id==14 && between(q->action_id,366,368) ? 369 : 364;
        v->box = next->h[j].hitbox;
      }
    }
    unopposed = active ? 0 : unopposed + 1;
    if (unopposed > z[0].lull)
      z[0].lull = z[1].lull = unopposed;
    past = next;
  }
}

void summarize(int n, int length, const Sample *start, const Sample *out,
               const int *counts, Stats *stats, int threads) {
  // Independent trajectories. Keep short analyses on the caller thread.
#pragma omp parallel for num_threads(threads) schedule(static) \
    if (threads > 1 && (size_t)n * length >= 6000)
  for (int i = 0; i < n; i++)
    measure(start, out + (size_t)i * length, counts[i], stats + 2 * i);
}
