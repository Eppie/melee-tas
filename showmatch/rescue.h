/* Contest a live launch off Stadium. The target is the sloping underside or
   the outer lip. No collision, tech or hit time is forced. The simulator
   decides whether either fighter can still get a reversal or recover. */
static void prepare_rescue(Pilot *b, const Fighter *p) {
  uint32_t *r = &b->r;
  int home = -sign(p->pos_x), lag = p->hitlag;
  int inclination = -18 + pick(r, 30);
  if (pick(r,3) == 0)
    inclination = pick(r, 117)-58;
  if (p->pos_y < -24 && fabsf(p->pos_x) < b->edge-12 && pick(r,3))
    inclination = 5 + pick(r, 63);
  b->sdi = angle(home > 0 ? inclination : 180-inclination);
  b->asdi = pick(r,2) ? b->sdi : angle(pick(r,360));
  b->di = pick(r,3) ? angle((home > 0 ? 0 : 180)+pick(r,171)-85)
                     : b->sdi;
  b->sdi_count = pick(r,3) ? lag : pick(r,lag+1);
  b->sdi_style=pick(r,6);
  b->tech = pick(r,3) ? (lag ? lag-1 : 0) + pick(r,4) : pick(r,lag+13);
  b->meteor=6+pick(r,5);
  b->range=9+pick(r,16);
}

static Pad rescue_attack(Pilot *b, int face, int direction, int drift) {
  int move=b->attack;
  return strike(move,1,face,direction,move?drift:0);
}

/* The recovery target changes after rounding the bottom corner. Jumping
   too early into the underside often throws away the entire return. */
static int rescue(Pilot *b, const Fighter *p, const Fighter *q, int tick, Pad *out) {
  int a=p->action_id, yoshi=p->char_id==14, face=p->facing?1:-1;
  int home=-sign(p->pos_x), in=80*home, attack=b->mode==CUT_OFF;
  float y=p->pos_y, dx=q->pos_x-p->pos_x, dy=q->pos_y-y;
  float gap=fabsf(dx), outside=fabsf(p->pos_x)-b->edge;
  int toward=sign(dx)*80;
  int below = y < -15 && outside < -2;
  int drift=below ? -in : in;
  if (b->swivel==1 && below && outside > -16)
    drift=toward;
  int ready=!(b->prev.buttons & (512|256)) && !b->prev.c_x && !b->prev.c_y;
  int jump=!(b->prev.buttons&1024) && p->jumps_left;
  if (a==275 || between(a,223,228)) {
    *out=stick(b->reverse ? -in : in,0);
    /* Dark Dive's release can hit the ceiling on the next tick. */
    if (a==275 && p->action_frame>=14 && !p->hitlag &&
        (b->window<2 || p->action_frame==16)) {
      out->buttons=32;
      out->r=140;
    }
    return 1;
  }
  if (p->hitstun || (p->hitlag && launch_lag(p))) {
    int lag=p->hitlag;
    *out=stick(b->window==1? drift : in,0);
    if (lag>2) {
      *out=b->sdi;
      if (tick >= b->sdi_count)
        *out=stick(0,0);
      else if (tick&1) {
        if (b->sdi_style<2)
          *out=stick(0,0);
        else {
          int s=b->sdi_style==2 ? -1 : 1;
          int x=b->sdi.main_x, vertical=b->sdi.main_y;
          *out=stick((x-s*vertical)*7/10,(vertical+s*x)*7/10);
        }
      }
    } else if (lag==2) {
      *out=b->di;
      out->c_x=b->asdi.main_x;
      out->c_y=b->asdi.main_y;
    }
    if (tick==b->tech || (tick==b->tech+40 && y>-20)) {
      out->r=140;
      out->buttons=32;
      if (b->pursuit || b->style==JUMP_AGAIN)
        out->buttons|=1024;
    } else if ((lag==1 || (!lag && tick<b->hitlag+8)) &&
               tick>=b->tech && b->pursuit && !(b->prev.buttons&1024))
      out->buttons=1024;
    if (!lag && p->speed_y_attack<-.3f && tick>=b->hitlag+b->meteor &&
        tick<=b->hitlag+13 && !b->prev.buttons) {
      *out=stick(drift,0);
      if (jump && (yoshi || b->coast==1))
        out->buttons=1024;
      else if (!yoshi)
        *out=(Pad){.main_x=sign(drift)*(b->reverse?0:38),.main_y=70,.buttons=512};
    }
    return 1;
  }
  if (a==202 || a==203 || a==204) {
    int x=b->coast==0 ? toward : b->coast==2 ? b->move_x : drift;
    *out=stick(x,0);
    if (p->hitlag)
      return 1;
    if (a==202 && !b->prev.buttons && b->pursuit) {
      out->buttons=1024;
      return 1;
    }
    if (a==204 && below && b->pursuit && y>-52 && outside < -6) {
      out->main_x=-in;
      return 1;
    }
    if (p->action_frame >= b->wait) {
      if (jump && (b->style==JUMP_AGAIN || (yoshi && y<-47))) {
        out->buttons=1024;
        out->main_x=drift;
      } else if (ready && (attack || (gap<25 && fabsf(dy)<31)))
        *out=rescue_attack(b,face,sign(dx),x);
    }
    return 1;
  }
  if (p->hitlag)
    return 0;
  if (a==252 || a==253) {
    *out=stick(a==252 ? 0 : -in,0);
    b->ledge=1;
    b->air=0;
    return 1;
  }
  if (p->on_ground) {
    if (q->pos_y > -3 && fabsf(q->pos_x)<b->edge-1)
      return pursue(b,p,q,tick,out);
    /* Run off, fall through or jump back. Delay is relative to the lip. */
    *out=stick(-in,0);
    if (y>10 && dy < -8 && b->reverse)
      *out=stick(0,-80);
    if (a==24)
      return 1;
    if (free_floor(a) && outside > -b->dash-3) {
      int at=b->ground++;
      if (at<b->wait && b->style==PIVOT)
        *out=stick(in,0);
      else if (b->style==HOP || b->style==FULL)
        out->buttons=1024;
      else if (b->style==STAND || (yoshi && b->attack==12))
        *out=strike(b->attack,0,face,sign(dx),0);
    }
    return 1;
  }
  if (between(a,65,69) || a>=341 || between(a,35,37)) {
    int x=(b->coast && gap<23 && y>-33 && attack) ? toward : drift;
    if (a>=353 && a<=356 && !yoshi)
      x=outside < -6 && y<-18 ? -in : in;
    *out=stick(x,0);
    if (dy < -8 && y>-22 && p->speed_y_self<0 && b->ff>=0 && attack &&
        b->timer>=b->ff && between(a,65,69))
      *out=stick(sign(x)*54,-58);
    return 1;
  }
  if (!free_air(a) && !between(a,75,91))
    return 0;
  int at=b->air++;
  int x=attack && !b->reverse && gap>5 && y>-34 ? toward : drift;
  *out=stick(x,0);
  if (b->ledge && !yoshi && (a==27 || a==28) && b->style==WAVE) {
    if (y>-4.5f+b->window*.65f && y<1.3f)
      *out=air_dodge(in,0);
    else if (y>6)
      b->ledge=0;
    return 1;
  }
  if (b->ledge && jump) {
    if (at>=b->release)
      out->buttons=1024;
    return 1;
  }
  int close=gap<b->range && fabsf(dy)<26;
  if (jump && (y < -45 || (below && !attack && p->speed_y_self<0 &&
                            outside > -20) ||
        (b->style==JUMP_AGAIN && at>=b->release) ||
        (p->speed_y_self<0 && !attack && y<-b->rise))) {
    out->buttons=1024;
    out->main_x=below || y<-32 ? drift : b->coast==1? b->jump_x : x;
    return 1;
  }
  if (!yoshi && ready && y<0 && (y < -40 || (!p->jumps_left && !attack &&
      p->speed_y_self<.25f && at>=b->release) || (b->attack==11 && close))) {
    *out=(Pad){.main_x=sign(drift)*(b->coast ? 36 : 0),.main_y=71,.buttons=512};
    return 1;
  }
  if (yoshi && !p->jumps_left && outside > -3 && y<1 &&
      p->speed_y_self<0 && b->style==WAVE && !b->prev.r) {
    *out=air_dodge(home*(y < -15 ? 34 : 63), y < -15 ? 72 : 49);
    return 1;
  }
  if (ready && (close || (attack && gap<29 && fabsf(dy)<26)) && at>=b->wait &&
      (attack || (yoshi && y>-3) || b->ledge || (b->coast==2 && y>-30))) {
    *out=rescue_attack(b,face,sign(dx),x);
  } else if (attack && dy<-9 && p->speed_y_self<0 && y>-23 && b->ff>=0 &&
             at>=b->ff && !b->ledge)
    *out=stick(sign(x)*54,-58);
  return 1;
}
