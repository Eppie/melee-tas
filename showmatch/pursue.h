/* Pursue the next interaction from the first actionable movement. This
   pilot only suggests controller inputs. The launch, slip, landing and
   contact are checked separately in the rollout. */
static int pursue(Pilot *b, const Fighter *p, const Fighter *v, int tick,
                  Pad *out) {
  int a = p->action_id, yoshi = p->char_id == 14;
  int face = p->facing ? 1 : -1, home = -80 * sign(p->pos_x);
  float dx = v->pos_x - p->pos_x, dy = v->pos_y - p->pos_y;
  float gap = fabsf(dx), y = p->pos_y;
  float outside = fabsf(p->pos_x) - b->edge;
  int dir = sign(dx);
  /* Lead a sliding tech or a launch. Keep independent crossing and braking
     alternatives while each fighter still has horizontal momentum. */
  float lead = dx + (2 + b->dash) * (v->on_ground ? v->speed_ground_x_self :
                                     v->speed_air_x_self + v->speed_x_attack);
  int run = 80 * sign((b->pursuit && gap > 7) ? lead : dx);
  int drift = gap > 11 ? run : b->combo == 1 ? 80*b->dir :
                  b->combo == 2 ? b->jump_x : run;
  if (p->hitstun || p->hitlag || caught(a) || between(a,239,243) ||
      between(a,341,345) || a == 364 || a==365 || a==252 || a==253)
    return matchup(b,p,v,tick,out);
  if (b->ledge)
    return matchup(b,p,v,tick,out);
  if (a == 24) {
    *out = stick(b->reverse ? b->jump_x : drift,0);
    if (b->style==FULL || (dy>17 && b->pursuit && b->style!=WAVE))
      out->buttons=1024;
    if (b->style==JC && gap<13)
      out->buttons=16;
    return 1;
  }
  if (a==236)
    return 0;
  if (p->on_ground) {
    int close = gap < b->range+7;
    int free = free_floor(a);
    int stage = b->ground;
    if (!free && (between(a, 213, 222) || a == 181 || a == 182 || a==179 ||
                  a==178 || a==202 || a==203 || a==204 || a>=341))
      return 0;
    if (free)
      b->ground++;
    *out = stick(run,0);
    if (a==245 && b->style==DIVE) {
      *out=stick(-home,0);
      return 1;
    }
    if (y>12 && dy < -8 && b->style==DROP && stage<3) {
      *out = stick(0,-80);
      return 1;
    }
    if (close && a==20 && (b->style==CROSS || b->style==PIVOT)) {
      *out=stick(-80*face,0);
      return 1;
    }
    if (a==18 && close && (b->style==PIVOT || b->style==CROSS)) {
      if (b->pursuit && dy<14 && dy>-16)
        *out=strike(b->attack,0,face,dir,0);
      else
        out->buttons=1024;
      return 1;
    }
    if (b->style==MOON && stage<b->dash+3 && outside < -9) {
      *out=stick(stage==0 ? -run : -face*60,0);
      return 1;
    }
    if (b->style==WAVE && a==43 && p->speed_ground_x_self*face<-.16f && b->pursuit) {
      *out=stick((22+b->window)*face,0);
      return 1;
    }
    int retreat = b->style==PIVOT && stage < b->dash && close && outside < -10;
    if (retreat) {
      *out=stick(-80*b->dir,0);
      return 1;
    }
    if (stage<b->wait && gap>8)
      return 1;
    if (b->style!=WAVE && gap>(b->range+10) && dy<22 && outside < -2)
      return 1;
    if (a==20 && b->style==DIVE && close && dy<3 && dy>-12 && b->pursuit==1) {
      *out=strike(8,0,face,dir,0);
      return 1;
    }
    if (!(b->prev.buttons&1024) && (free || !(tick%2))) {
      out->main_x = (b->reverse && close) ? b->jump_x : run;
      out->buttons = 1024;
    } else if (!free && tick%2) {
      *out = stick(0,0);
    }
    return 1;
  }
  if (a==203 || a==204)
    return 0;
  if (y < -12 || (outside > 2 && (dy>19 || gap>24 || !b->pursuit))) {
    if (yoshi)
      return matchup(b,p,v,tick,out);
    return 0;
  }
  if (outside > -1 && (v->pos_y>0 || y<0 || b->reverse))
    drift=home;
  *out=stick(drift,0);
  if (between(a,65,69)) {
    if (p->speed_y_self<0 && b->ff>=0 && b->timer>=b->ff/2 && y>0) {
      *out=stick(sign(drift)*55,-57);
    }
    return 1;
  }
  if (!free_air(a) && !between(a,75,91))
    return 0;
  int at=b->air++;
  if (b->style==WAVE && outside < -2) {
    if (!yoshi && y>9 && y<26 && dy>0 && p->jumps_left &&
        !(b->prev.buttons&1024)) {
      out->buttons=1024;
      return 1;
    }
    if (!yoshi && (a==27 || a==28) && y>12) {
      if (y>20.5f+b->window*.75f && y<26)
        *out = air_dodge(b->reverse ? -80*face : run,0);
      else if (y<25 && p->speed_y_self>0)
        return 1;
      else
        b->style=HOP;
      if (out->r)
        return 1;
    }
    if (a==25 || a==26 || (p->speed_y_self<0 && y<3)) {
      int drop=17+4*b->window;
      int x=(int)sqrtf(6400-drop*drop);
      *out = air_dodge(sign(run)*x,-drop);
      b->style=HOP;
      return 1;
    }
  }
  if (p->jumps_left && !(b->prev.buttons&1024) &&
      (b->style==JUMP_AGAIN || (yoshi && (b->style==JC || b->style==DIVE)) ||
       (dy>16 && b->style==FULL)) && at>=b->release) {
    out->buttons=1024;
    return 1;
  }
  if (at < b->wait || (gap>24 && gap>b->range+12 && dy<24)) {
    if (dy< -3 && y>4 && p->speed_y_self < 0)
      *out=stick(sign(drift)*55,-57);
    return 1;
  }
  if (!b->prev.c_x && !b->prev.c_y && !(b->prev.buttons&768)) {
    int attack=b->attack;
    if (yoshi && b->style==DIVE && dy<5)
      attack=4;
    *out=strike(attack,1,face,dir,attack?drift:0);
  }
  return 1;
}
