"""Read-only contact, terrain, reach and phantom measurements."""
import ctypes as ct
import functools
import os
import subprocess
from pathlib import Path

import numpy as np

from arena import HERE


@functools.lru_cache(None)
def reader():
    output = Path(os.environ.get("TAS_ENGINE", HERE / "engine.so")).with_name("tas-probes.so")
    target = output.name if output.parent == HERE else str(output)
    subprocess.run(["make", "-s", "-C", HERE, target], check=True)
    library = ct.CDLL(str(output))
    for read in (library.tas_distances, library.tas_surfaces, library.tas_reach, library.tas_pending):
        read.argtypes = (ct.c_void_p, ct.c_int, ct.c_void_p)
        read.restype = ct.c_int
    library.tas_observe.argtypes = (ct.c_void_p, ct.c_void_p, ct.c_void_p)
    library.tas_observe.restype = ct.c_uint
    library.tas_blast_zones.argtypes = (ct.c_void_p, ct.c_void_p)
    library.tas_blast_zones.restype = ct.c_int
    library.tas_singles_kos.argtypes = (ct.c_void_p, ct.POINTER(ct.c_uint))
    library.tas_singles_kos.restype = ct.c_int
    return library


def singles_kos(game):
    """Read credited KOs in port order from a two-player game."""
    counts = (ct.c_uint * 2)()
    if reader().tas_singles_kos(game._handle, counts):
        raise RuntimeError("Could not read KO counts")
    return tuple(counts)


def blast_zones(e):
    """Return the left, right, upper and lower blast lines in world coordinates."""
    zones = np.empty(4, np.float32)
    if reader().tas_blast_zones(e.main._handle, zones.ctypes.data):
        raise RuntimeError("Could not read blast zones")
    return zones


def pending(e, victim):
    """Read the delayed phantom hit on a leader, including a partner's action."""
    if e.num_players != 2:
        raise ValueError("Use a singles checkpoint")
    data = np.empty(8, np.float32)
    found = reader().tas_pending(e.main._handle, int(victim), data.ctypes.data)
    if found < 0:
        raise RuntimeError("Could not read pending damage")
    if not found:
        return None
    owner = int(data[5])
    return {
        "frame": int(e.now.frame),
        "victim": int(victim),
        "ticks": int(data[0]),
        "damage": float(data[1]),
        "position": data[2:5].tolist(),
        "owner": owner if owner >= 0 else None,
        "partner": bool(data[6]) if owner >= 0 else None,
        "action": int(data[7]) if owner >= 0 else None,
    }


def surfaces(e):
    """Read live endpoints. Kind is floor, ceiling, right, left, dynamic."""
    rows=np.empty((2048,8),np.float32)
    n=reader().tas_surfaces(e.main._handle,len(rows),rows.ctypes.data)
    if n<0:
        raise RuntimeError("Could not read live collision joints")
    return rows[:n]


def nearest(e,defender):
    raw=np.empty((60,6),np.float32)
    n=reader().tas_distances(e.main._handle,int(defender),raw.ctypes.data)
    if n<0:
        raise RuntimeError("Could not read live collision capsules")
    rows=raw[:n]
    if not len(rows):
        return None
    best=rows[rows[:,3].argmax()]
    if best[3]<=-999 or rows[:,2].any():
        return None
    return dict(frame=int(e.now.frame),attack=int(best[0]),bone=int(best[1]),
        gap=float(-best[3]),flat_overlap=float(best[5]),depth=bool(best[4] and best[5]>0))


def distance(e,rows,k,victim):
    """Inputs up through k inclusive. Read only from a temporary fork."""
    origin=e.checkpoint()
    try:
        e.advance(rows[:k+1])
        return nearest(e,victim)
    finally:
        e.rollback(origin)


def reach(e,port):
    data=np.empty((4,4),np.float32)
    n=reader().tas_reach(e.main._handle,port,data.ctypes.data)
    if n<0:
        raise RuntimeError("Could not measure attack")
    return data[:n]
