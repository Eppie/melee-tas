/* Cancel the curled-up double jump with a horizontal air
   dodge. His expanded collision box can land with the origin several
   units *below* the floor. The simulator checks the actual platform. */
static int waveland(Pilot *b, const Fighter *p, const Fighter *v, int tick,
                    Pad *out) {
  int a=p->action_id, face=p->facing?1:-1, yoshi=p->char_id==14;
  int home=-sign(p->pos_x), in=home*80;
  float x=p->pos_x, y=p->pos_y;
  float dx=v->pos_x-x, dy=v->pos_y-y;
  int near=fabsf(dx)<22;
  int dir=sign(dx);
  int lane=80*(b->coast==1 ? b->dir : dir);
  if (p->hitlag || p->hitstun || caught(a) || between(a,213,222) ||
      between(a,239,243) || a==236)
    return 0;
  if (a==252 || a==253) {
    b->ledge=1;
    b->phase=0;
    b->air=0;
    *out=stick(a==252 ? 0 : -in,0);
    return 1;
  }
  if (a==43 || (b->phase==2 && between(a,15,17))) {
    b->phase=2;
    b->ledge=0;
    int backward=p->speed_ground_x_self*face<-.07f;
    int glide=b->style==MOON || b->pursuit;
    *out=stick(0,0);
    if (backward && glide && (a==43 || b->ground++<b->wait+b->rise)) {
      /* Minimum walk preserves more backward momentum than neutral. */
      *out=stick(23*face,0);
      return 1;
    }
    if (a==43 && p->action_frame<27)
      return 1;
  }
  if (b->phase==2) {
    if (a==24 || a==25 || a==26)
      return pursue(b,p,v,tick,out);
    if (!p->on_ground && free_air(a)) {
      int drift=near && b->reverse ? in : lane;
      *out=stick(drift,0);
      if ((b->air++>=b->release || b->coast==0) && !b->prev.c_x &&
          !b->prev.c_y && !(b->prev.buttons&768))
        *out=rescue_attack(b,face,dir,drift);
      return 1;
    }
    if (p->on_ground && (a==43 || free_floor(a))) {
      if (b->pursuit==1 && !near) {
        b->phase=0;
        b->air=0;
        b->ground=0;
      } else {
        *out=stick(lane,0);
        if (b->style==JC || (fabsf(dx)<14 && dy<10 && dy>-16 &&
                  b->style!=HOP && b->style!=FULL))
          *out=strike(b->attack,0,face,dir,0);
        else if (near || dy>8) {
          out->buttons=1024;
          b->mode=PURSUE;
        }
        return 1;
      }
    }
    if (between(a,65,69))
      return pursue(b,p,v,tick,out);
  }
  if (a==27 || a==28) {
    if (yoshi && p->action_frame<9 && p->speed_y_self<=0) {
      *out=stick(b->ledge ? in : lane,0);
      return 1;
    }
    float level = b->ledge ? 0.0f : landing_target(b->world, x, y, 3.25f);
    if (y < -1 && level > 0)
      level = 0;
    /* Try several heights when the platforms are still in motion. */
    if (b->world->stage_id == MSL_STAGE_POKEMON_STADIUM &&
        b->world->stadium_phase >= 4 && b->style == DIVE && !b->ledge &&
        y > 6 && fabsf(x) < 65)
      level=b->coast==0 ? 16 : b->coast==1 ? 35 : b->coast==2 ? 45 : 25;
    float threshold=level-(yoshi ? 6.5f : 4.6f)+b->window*.75f;
    int landing=b->ledge || fabsf(x)>b->edge-1 ? in :
                b->style==MOON ? -80*face : b->reverse ? -lane : lane;
    int drift=b->ledge ? in : b->swivel==0 ? b->jump_x : lane;
    if (fabsf(x)>b->edge)
      drift=in;
    *out=stick(drift,0);
    if (y>=threshold && y<level+1.25f &&
        (fabsf(x)<b->edge+1 || y>-3.3f)) {
      *out=air_dodge(landing,0);
      b->phase=2;
      b->air=0;
      b->ground=0;
    } else if (y>=level+1.25f || p->speed_y_self<0) {
      b->mode=PURSUE;
      return pursue(b,p,v,tick,out);
    }
    return 1;
  }
  if (a==24) {
    *out=stick(b->swivel==0 ? b->jump_x : lane,0);
    return 1;
  }
  if (p->on_ground) {
    if (between(a,199,201) || a>=341)
      return 0;
    if (y>2 && b->style==DROP && free_floor(a) && b->ground++<2) {
      *out=stick(0,-80);
      return 1;
    }
    int at=b->ground;
    if (free_floor(a))
      b->ground++;
    *out=stick(lane,0);
    if (y>2 && b->style!=DROP && near && b->style!=DIVE)
      return pursue(b,p,v,tick,out);
    if ((at >= b->wait || fabsf(x) > 65) && !(b->prev.buttons&1024)) {
      if (!b->reverse && fabsf(x)<12 && fabsf(dx)>12)
        return 1;
      out->buttons=1024;
    }
    return 1;
  }
  if ((free_air(a) || between(a,75,91)) && p->jumps_left) {
    int rising=between(a,25,26);
    int low=y<-1 || b->ledge;
    int at=b->air++;
    *out=stick(low?in:lane,0);
    if (!low && !rising && y>12+b->window && p->speed_y_self<0) {
      if (b->ff>0)
        *out=stick(54*sign(lane),-59);
      return 1;
    }
    if (!(b->prev.buttons&1024) && (low || at>=b->release+(yoshi?b->dash:0))) {
      out->buttons=1024;
      if (!low && b->style==MOON)
        out->main_x=-face*80;
      if (low && at<(yoshi ? 0 : b->release) && b->ledge)
        out->buttons=0;
    }
    return 1;
  }
  return 0;
}
