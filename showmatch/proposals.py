"""Joint search over attacks, movement, defense and recovery."""

import numpy as np
from arena import blank, SCRIPT

(
    STAND,
    RUN_IN,
    PIVOT,
    CROSS,
    HOP,
    FULL,
    WAVE,
    JC,
    MOON,
    REVERSE,
    DROP,
    TURN,
    JUMP_AGAIN,
    PARRY,
    DIVE,
    LEDGE,
) = range(16)
GENERIC, WALL, TRADE, CHASE, RECOVER, FINISH, CLASH, COUNTER, AGGRESSION, TRANSIT, FIXED_SDI = (
    range(11)
)


def propose(rng, n):
    s = np.zeros((n, 2), dtype=SCRIPT).view(np.recarray)
    s.seed[:] = rng.integers(1, 2**32, size=s.shape, dtype=np.uint32)
    s.style[:] = rng.choice(
        [
            STAND,
            STAND,
            PIVOT,
            CROSS,
            HOP,
            FULL,
            RUN_IN,
            WAVE,
            JC,
            MOON,
            REVERSE,
            DROP,
            JUMP_AGAIN,
            PARRY,
            DIVE,
        ],
        s.shape,
    )
    s.attack[:] = rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 0, 1, 3, 4, 7], s.shape)
    s.delay[:] = -1
    s.objective[:] = rng.choice([GENERIC, GENERIC, GENERIC, CHASE, WALL, RECOVER], s.shape)
    return s


def play(e, rng, n=1024, horizon=64, meeting=0, *, chase=False, contest=True,
         node=None,policy=None,partners=False):
    scripts = propose(rng, n)
    count = int(meeting * n)
    if count:
        converge(rng, e.now, scripts[:count], horizon)
    d = blank(n, horizon)
    if chase or set(e.match.chars) == {14,25}:
        aim_for_floor(e,rng,d,scripts,count)
        if chase:
            closing(e,rng,scripts,count)
            if contest:
                scramble(e,rng,scripts,count)
            landings(e,rng,scripts,count)
            links(e,rng,scripts,count)
            signatures(e,rng,scripts,count)
    if policy:
        policy.direct(node,scripts,rng,count)
    o, c, *extra = e.run(d, stop=1, scripts=scripts, partners=partners)
    return d, o, c, scripts, *extra


def converge(rng, root, scripts, horizon):
    """Time two attacks for a common contact, including first-frame interruptions."""
    n = len(scripts)
    scripts.objective[:] = TRADE
    f = root.p
    lag = int(max(f["hitlag"]))
    stun = int(max(f["hitstun"]))
    xgap = abs(float(f[0].pos_x - f[1].pos_x))
    # Attacks can meet either on release from stun, or after an early tech.
    minimum = lag + max(7, int((xgap - 30) / 4))
    low = max(minimum, min(horizon - 12, lag + stun - 12))
    contact = rng.integers(low, low + 36, n)
    independent = rng.random(n) < 0.31
    contact[independent] = rng.integers(minimum, max(minimum + 1, horizon), independent.sum())
    scripts.delay[:] = np.clip(contact, 1, horizon - 2)[:, None]
    scripts.attack[:, 0] = rng.choice([0, 1, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 9], n)
    scripts.attack[:, 1] = rng.choice([0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 9], n)
    both = np.all(f["on_ground"])
    ground = rng.random((n, 2)) < (0.37 if both else 0.18)
    scripts.attack[ground] = rng.choice([5, 5, 5, 6, 7, 8], ground.sum())
    scripts.style[:] = rng.choice(
        [FULL, RUN_IN, RUN_IN, HOP, CROSS, PIVOT, DROP, JUMP_AGAIN], scripts.shape
    )


# Optional edge and recovery routes, kept outside the legacy sampling mix.
BREAKWATER, SURF, RETURN, COAST, BACKSTEP, HARRY, PURSUE = range(11, 18)
RESCUE, CUT_OFF, WAVELAND, LINK = 18, 19, 20, 21
SIGNATURE, HOMING = 22, 23


def signatures(e,rng,s,first=0):
    """Sample signature actions alongside, never instead of, routine play."""
    from geometry import layout
    edge=layout(e.now).edge
    for j,p in enumerate(e.last.p[0]):
        if p.char_id in (14,25):
            continue
        outside=abs(p.pos_x)>edge-4 or p.pos_y<-5
        fraction=.45 if outside else .27 if p.char_id in (1,4,8,9,15,16,22) else .16
        ix=np.flatnonzero((np.arange(len(s))>=first)&(s.objective[:,j]!=FIXED_SDI)&
                          (rng.random(len(s))<fraction))
        if not len(ix):
            continue
        s.objective[ix,j]=np.where(rng.random(len(ix))<(.72 if outside else .06),HOMING,SIGNATURE)
        s.delay[ix,j]=rng.choice([0,0,0,1,2,3,4,6,9],len(ix))
        s.style[ix,j]=rng.choice([PIVOT,HOP,JC,WAVE,FULL,RUN_IN,CROSS,DROP],len(ix))
        s.attack[ix,j]=rng.choice([0,1,2,3,4,5,6,7,8],len(ix))
    # Sheik and Zelda must not turn a routine attack request into a
    # transformation while the opponent is already in reach.
    for j,c in enumerate(e.last.p.char_id[0]):
        if c in (7,19):
            s.attack[(s.attack[:,j]==12)&(np.arange(len(s))>=first),j]=3


def links(e,rng,s,first=0,fraction=None):
    """Early interruptions and late aerials. Retain the independent
    approaches and defender SDI proposals alongside this small bank."""
    p=e.last.p[0]
    if fraction is None:
        if min(p.pos_y)<-7 or max(abs(p.pos_x))>93 or max(p.pos_x)-min(p.pos_x)>38:
            return
        fraction=.32 if max(p.percent)<100 or max(p.hitstun)<26 else .18
    n=int((len(s)-first)*fraction)
    if not n:
        return
    for j in range(2):
        pool=np.flatnonzero((np.arange(len(s))>=first)&
              ~np.isin(s.objective[:,j],[FIXED_SDI,WAVELAND,RESCUE,CUT_OFF]))
        k=min(len(pool),n)
        ix=rng.choice(pool,k,replace=False)
        s.objective[ix,j]=LINK
        s.style[ix,j]=rng.choice([STAND,STAND,PIVOT,PIVOT,CROSS,HOP,FULL,
                        HOP,JC,JUMP_AGAIN,JUMP_AGAIN,DROP],k)
        s.attack[ix,j]=rng.choice([0,0,0,1,1,2,2,2,3,3,3,3,4,5,6],k)
        s.delay[ix,j]=rng.choice([0,0,0,0,1,1,2,3,4],k)


def landings(e,rng,s,first=0):
    for g in range(2):
        rapid(e,rng,s,g,first)


def rapid(e,rng,s,g,first):
    p=e.last.p[0,g]
    if p.pos_y< -40 or p.action_id==275:
        return
    fraction=.4 if p.action_id in (252,253) else .25 if abs(p.pos_x)<65 or p.pos_y>0 else .11
    if p.char_id==14 and p.action_id not in (252,253):
        fraction*=.53
    k=np.flatnonzero((np.arange(len(s))>=first)&(s.objective[:,g]!=FIXED_SDI)
                     &(rng.random(len(s))<fraction))
    if not len(k):
        return
    w=s[:,g]
    w.style[k]=rng.choice([MOON,MOON,FULL,HOP,STAND,JC,WAVE,DIVE,DROP,DROP],len(k))
    w.delay[k]=rng.choice([0,0,0,1,1,2,3,4,5,6,7,8,12],len(k))
    w.attack[k]=rng.choice([0,1,2,3,4,5,6,7,7,8,10,12],len(k))
    w.objective[k]=WAVELAND


def scramble(e, rng, plans, first=0, *, force=False):
    """Cover a wall-tech jump, a meteor cancel or a contest below the stage.
    Keep a sample of the original chases to avoid depending on either pilot.
    """
    root=e.last.p[0]
    outside=np.abs(root.pos_x)
    below=np.min(root.pos_y)
    if not force and (below>23 or (below>-4 and np.max(outside)<72)):
        return
    share=1. if force else .74 if below<0 else .39
    n=int((len(plans)-first)*share)
    if not n:
        return
    s=plans[-n:]
    s.style=rng.choice([DIVE,DIVE,FULL,JUMP_AGAIN,JUMP_AGAIN,HOP,WAVE,PIVOT,STAND,DROP],s.shape)
    s.delay=rng.choice([0,0,0,0,0,1,2,3,4,6,7,8,10,12,16],s.shape)
    left=rng.random(n)
    for j in range(2):
        victim=root.hitstun[j] or root.action_id[j]==275 or (
            root.pos_y[j]<-12 and root.pos_y[1-j]>root.pos_y[j]+8)
        if root.char_id[j]==14:
            s.attack[:,j]=rng.choice([0,0,0,1,1,1,2,2,3,3,4,4,5,6,12],n)
        else:
            s.attack[:,j]=rng.choice([0,0,1,2,2,3,3,3,4,4,4,5,6,11,11,11,12],n)
        attack=(left if not j else 1.-left)<(.48 if victim else .79)
        s.objective[:,j]=np.where(attack,CUT_OFF,RESCUE)


def closing(e, rng, plans, first=0):
    """Keep ordinary combat independent of the moving pursuit proposals."""
    for j,p in enumerate(e.last.p[0]):
        ix=np.arange(first,len(plans))
        # A shared subset samples a moving challenge from both players.
        common=ix<(first+.40*len(ix))
        ix=ix[(common|(rng.random(len(ix))<.39)) &
              (plans.objective[ix,j]!=FIXED_SDI)]
        n=len(ix)
        if not n:
            continue
        plans.objective[ix,j]=PURSUE
        plans.attack[ix,j]=rng.choice([0,0,1,1,2,2,3,3,4,4,5,6,7,8,11,12],n)
        plans.style[ix,j]=rng.choice([HOP,HOP,FULL,PIVOT,CROSS,JUMP_AGAIN,
                                      JUMP_AGAIN,MOON,WAVE,DIVE,DROP,JC],n)
        plans.delay[ix,j]=rng.choice([0,0,0,0,1,1,2,3,5,7,9],n)
        if p.hitlag and p.hitstun and abs(p.pos_x)>68 and p.pos_y<24:
            plans.objective[ix[:n//4],j]=SURF


def aim_for_floor(e, rng, data, plans, first=0, fraction=.31):
    """Reserve a sample for joint SDI to the closest floor or platform.
    Only replace hitlag inputs. Once the launch resolves the two pilots
    must play from the actual landing, roll, miss or slide-off.
    """
    root = e.last.p[0]
    n = min(len(plans)-first, int(len(plans)*fraction))
    if not n:
        return
    for j in range(2):
        p = root[j]
        lag = int(p.hitlag)
        if not p.hitstun or lag < 3 or lag >= data.shape[1]:
            continue
        dy = p.pos_y
        from geometry import below
        dy -= float(below(e.now,p.pos_x,dy,allow=1))
        if dy < -4 or dy > 3*lag+5:
            continue
        plans.objective[first:first+n,j] = FIXED_SDI
        q = data[first:first+n,:lag,j]
        width = rng.choice([-56,-48,-40,-31,0,0,0,0,31,40,48,56],n)
        x = np.clip(width[:,None]+rng.integers(-4,5,(n,(lag//2))),-60,60)
        x[np.abs(x)<20] = 0
        q.main_x[:,:lag-1:2] = x
        q.main_y[:,:lag-1:2] = -np.sqrt(6400-x*x).astype(int)
        if lag%2:
            # A final quadrant change is still a tap when there isn't a
            # whole neutral frame left before launch.
            q.main_x[:,lag-2] = np.where(x[:,-1]>0,-56,56)
            q.main_y[:,lag-2] = -56
        q.c_y[:,lag-2] = -80
        q.main_x[:,lag-1] = rng.choice([-80,0,80],n)
        q.buttons[:,lag-1] = 32
        q.r[:,lag-1] = 140
