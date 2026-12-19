/* Batched rollouts of controller inputs. All simulation, checkpointing and
   rollback go through the public simulator API. */
#include "api.h"
#include "support.h"
#include "shelves.h"
#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef MslObservationPlayer Fighter;
typedef MslInputPlayer Pad;
/* Keep the original two-player ABI for stats and existing tapes. */
#define SAMPLE_FIELDS(n)                         \
  Fighter p[n];                                  \
  MslDamageHit h[n];                             \
  union { struct { float left, right; };         \
          struct { float cloud_x, cloud_y; }; }; \
  int32_t frame, done;                           \
  uint8_t trigger[n], since_trigger[n];           \
  uint8_t stage_id, stadium_phase, stadium_type, status
typedef struct { SAMPLE_FIELDS(2); } Sample;
typedef struct { SAMPLE_FIELDS(MSL_MAX_PLAYERS); } MultiSample;
#undef SAMPLE_FIELDS

int sample_bytes(void) { return sizeof(Sample); }
int multi_bytes(void) { return sizeof(MultiSample); }
int item_bytes(void) { return sizeof(MslItem); }

/* Optional read-only projection. Choose the first matching spawn or pin a
   specific one. Never splice consecutive projectiles into a single flight. */
static MslItem track_item(const MslObservation *s, int type, int64_t *id) {
  for (int i = 0; i < MSL_MAX_ITEMS; i++) {
    const MslItem *v = &s->items[i];
    if (v->exists && (type < 0 || v->type == type) && (*id < 0 || v->spawn_id == *id)) {
      *id = v->spawn_id;
      return *v;
    }
  }
  return (MslItem){0};
}

static inline void triggers(int count, const MslInput *input,
                            const uint8_t *previous, const uint8_t *ages,
                            uint8_t *trigger, uint8_t *since) {
  /* Conservative seven-frame trigger check for the raw controllers.
     Preserve the age across every hit, fork, restore and prefix boundary.
     The Slippi recording is still the authority at native export. */
  for (int j = 0; j < count; j++) {
    const Pad *pad = &input->players[j];
    int down = pad->l >= 45 || pad->r >= 45 || (pad->buttons & (16 | 32 | 64));
    int fresh = down && !previous[j];
    int age = ages[j];
    trigger[j] = (uint8_t)down;
    since[j] = (uint8_t)(fresh ? 0 : age < 255 ? age + 1 : age);
  }
}

/* Two low bits identify star items. The next two bits per player
   preserve the recording hook's result at the end of this frame. */
enum { STAR_MASK = 3 };

static inline int lcancel(const Sample *s, int port) {
  return (s->status >> (2 + 2 * port)) & 3;
}

static unsigned observe(MslBatch *game, StageReader read, Sample *sample,
                        Support floors[2]) {
  if (!stage_targets[sample->stage_id].live_floors)
    return read(game, sample->p, NULL);
  unsigned result = read(game, sample->p, floors);
  // These stages have neither Fountain lifts nor Randall. Reuse the two
  // sample fields for the current support height under each fighter.
  sample->left = floors[0].height;
  sample->right = floors[1].height;
  return result;
}

void initial_floors(MslBatch *game, StageReader read, Sample *sample) {
  Support floors[2];
  if (stage_targets[sample->stage_id].live_floors)
    observe(game, read, sample, floors);
}

static void take(Sample *out, const MslObservation *s, MslTerminal end,
                 const MslDamageHit *hits, const Sample *prev,
                 const MslInput *input, MslBatch *game, StageReader read,
                 Support floors[2]) {
  triggers(2, input, prev->trigger, prev->since_trigger, out->trigger,
           out->since_trigger);
  memcpy(out->p, s->slots, sizeof(out->p));
  memcpy(out->h, hits, sizeof(out->h));
  out->left = s->stage.fod_platforms.left;
  out->right = s->stage.fod_platforms.right;
  if (s->stage_id == MSL_STAGE_YOSHIS_STORY && s->stage.randall.exists) {
    out->cloud_x = s->stage.randall.x;
    out->cloud_y = s->stage.randall.y;
  }
  out->frame = s->frame_id;
  out->done = end.done;
  out->stage_id = (uint8_t)s->stage_id;
  out->stadium_phase = s->stage.stadium_phase;
  out->stadium_type = s->stage.stadium_type;
  out->status = (uint8_t)(observe(game, read, out, floors) << 2);
  if (hits[0].kind==2 || hits[1].kind==2) {
    /* Distinguish Yoshi Bomb stars from the throw on hit. The hit record
       does not contain an item ID. Use the projection only when unambiguous. */
    for (int j=0; j<MSL_MAX_ITEMS; j++) {
      if (!s->items[j].exists)
        continue;
      if (s->items[j].type==86 || s->items[j].type==88)
        out->status |= s->items[j].type==86 ? 1 : 2;
    }
  }
}

static int impact(const Fighter *a, const Fighter *b, const MslDamageHit *h) {
  if (b->stocks != a->stocks)
    return 1;
  if (b->percent > a->percent + .001f &&
      (h->kind ||
       (b->hitstun &&
        (b->percent - a->percent > 1.01f ||
         (a->action_id >= 239 && a->action_id <= 243) || a->action_id == 275))))
    return 1;
  if (b->action_id != a->action_id) {
    int x = b->action_id;
    if (x == 181 || x == 205 || x == 237 || x == 275 || x == 223 || x == 226)
      return 1;
  }
  return 0;
}

/* The simulator groups allies in the observation, while inputs and damage
   use source ports. Store the trace in port order even after a stock loss. */
static int multi_line(MslBatch *game, int players, int length,
                      const MslInput *line, MultiSample *out,
                      MslDamageHit *hits, const MultiSample *start,
                      int stop, int skip, int pad) {
  MultiSample last = *start;
  MslObservation s;
  MslTerminal end;
  int k = 0;
  for (int t = 0; t < length; t++) {
    if (msl_batch_step(game, line + t, &s, &end) || s.num_players != players)
      return -1;
    int finish = end.done;
    for (int j = 0; j < players; j++) {
      const Fighter *p = s.slots + j;
      int port = p->source_player;
      if (port >= players)
        return -1;
      if (stop && t + 1 >= stop)
        finish |= impact(last.p + port, p, hits + port);
      last.p[port] = *p;
    }
    triggers(players, line + t, last.trigger, last.since_trigger,
             last.trigger, last.since_trigger);
    memcpy(last.h, hits, sizeof(last.h));
    last.left = s.stage.fod_platforms.left;
    last.right = s.stage.fod_platforms.right;
    if (s.stage_id == MSL_STAGE_YOSHIS_STORY && s.stage.randall.exists) {
      last.cloud_x = s.stage.randall.x;
      last.cloud_y = s.stage.randall.y;
    }
    last.frame = s.frame_id;
    last.done = end.done;
    last.stage_id = (uint8_t)s.stage_id;
    last.stadium_phase = s.stage.stadium_phase;
    last.stadium_type = s.stage.stadium_type;
    if (t >= skip)
      out[k++] = last;
    if (finish) {
      if (pad)
        while (k < length - skip)
          out[k++] = last;
      return t + 1;
    }
  }
  return length;
}

int advance(MslBatch *game, int length, const MslInput *tape, void *output,
            MslDamageHit *hits, const void *start, int players, StageReader read) {
  if (players != 2)
    return multi_line(game, players, length, tape, output, hits, start, 0, 0, 0);
  Support floors[2];
  Sample *out = output;
  const Sample *prev = start;
  MslObservation s;
  MslTerminal end;
  for (int t = 0; t < length; t++) {
    if (msl_batch_step(game, tape + t, &s, &end))
      return -1;
    take(out + t, &s, end, hits, prev, tape + t, game, read, floors);
    prev = out + t;
    if (end.done)
      return t + 1;
  }
  return length;
}

static float main_edge(const Sample *s) {
  float edge = stage_targets[s->stage_id].edge;
  return edge > 0 ? edge : stage_targets[MSL_STAGE_FOUNTAIN_OF_DREAMS].edge;
}

// Keep both fighters in the same coordinate system for each decision.
// Only the pilot sees this local origin. Recorded positions stay in world space.
static float local_pair(const Sample *s, int j, const Support *floor, Fighter pair[2]) {
  float center = (floor->left + floor->right) * 0.5f;
  for (int i = 0; i < 2; ++i) {
    pair[i] = s->p[j ^ i];
    pair[i].pos_x -= center;
    pair[i].pos_y -= floor->height;
  }
  return (floor->right - floor->left) * 0.5f;
}

#include "controls.h"
#include "stats.h"

/* Each worker imports the same read-only root once per batch. Keep
   first-write tracking across batches so new roots do not incur another
   round of page faults. Other platforms can use in-place checkpoints. */
typedef struct {
  MslBatch *batch;
  MslBrute *brute;
  StageReader read;
  void *checkpoint;
  size_t bytes;
} Worker;

void destroy_workers(Worker *workers, int threads) {
  if (!workers)
    return;
  for (int i = 0; i < threads; i++) {
    if (workers[i].brute)
      msl_brute_destroy(workers[i].brute);
    free(workers[i].checkpoint);
  }
  free(workers);
}

Worker *create_workers(MslBatch **batches, int threads, StageReader read) {
  Worker *workers = calloc((size_t)threads, sizeof(*workers));
  if (!workers)
    return NULL;
  for (int i = 0; i < threads; i++) {
    Worker *w = workers + i;
    w->batch = batches[i];
    w->read = read;
    MslResult status = msl_brute_create(w->batch, 0, 1, &w->brute);
    if (status == MSL_OK)
      continue;
    if (status == MSL_INVALID_STATE &&
        !msl_batch_checkpoint_size(w->batch, 0, &w->bytes)) {
      w->checkpoint = malloc(w->bytes);
      if (w->checkpoint)
        continue;
    }
    destroy_workers(workers, threads);
    return NULL;
  }
  return workers;
}

static int import_root(Worker *w, const MslBatch *root) {
  const uint32_t zero = 0;
  if (w->brute)
    return msl_brute_fork(w->brute, w->batch, 0, root, 0);
  return msl_batch_copy(w->batch, root, &zero, &zero, 1) ||
         msl_batch_checkpoint(w->batch, 0, w->checkpoint, w->bytes, NULL, 0);
}

static int rollback(Worker *w) {
  if (w->brute)
    return msl_brute_rollback(w->brute, 0);
  return msl_batch_rollback(w->batch, 0, w->checkpoint, w->bytes, NULL, 0);
}

/* Extend each output row with the last observation after early contact. */
int roll_observed(const MslBatch *root, Worker *workers, int threads, int n, int length,
         const void *start, MslInput *inputs, void *out, int *counts,
         int stop, int skip, int motion, const Script *scripts, int players,
         MslItem *flight, int item_type, int64_t spawn, Fighter *partners, int launch_di) {
  int failed = 0;
#pragma omp parallel num_threads(threads) reduction(| : failed)
  {
    Worker *w = workers + omp_get_thread_num();
    MslBatch *b = w->batch;
    int first = 1;
    MslDamageHit hits[MSL_MAX_PLAYERS] = {0};
    MslObservation s;
    MslTerminal end;
    failed |= msl_batch_record_damage_hits(b, hits);
    failed |= import_root(w, root);
    Support initial[2] = {0};
    const Sample *source = start;
    int local = players == 2 && stage_targets[source->stage_id].live_floors;
    if (!failed && scripts && local)
      w->read(b, source->p, initial);
#pragma omp for schedule(dynamic, 2)
    for (int i = 0; i < n; i++) {
      if (failed || (!first && rollback(w))) {
        failed = 1;
        continue;
      }
      first = 0;
      MslInput *line = inputs + (size_t)i * length;
      size_t offset = (size_t)i * (length - skip);
      if (players != 2) {
        counts[i] = multi_line(b, players, length, line, (MultiSample *)out + offset,
                               hits, start, stop, skip, 1);
        failed |= counts[i] < 0;
        continue;
      }
      Sample *dest = (Sample *)out + offset;
      Sample last = *(const Sample *)start;
      int64_t tracked = spawn;
      Pilot pilots[2];
      Support floors[2] = {initial[0], initial[1]};
      if (scripts)
        for (int j = 0; j < 2; j++) {
          Fighter pair[2];
          int supported = local && floors[j].right > floors[j].left;
          float edge = supported ? local_pair(&last, j, &floors[j], pair) : main_edge(&last);
          prepare(&pilots[j], scripts[2 * i + j], supported ? pair : &last.p[j],
                  supported ? pair + 1 : &last.p[1 - j], &last, edge);
          pilots[j].launch_di = launch_di;
        }
      int k = 0, frozen = 0;
      Pad drift[16];
      /* Keep motion=1 compatible with the original Marth port. */
      int pilot_port = motion == 2 ? 0 : 1;
      if (motion) {
        for (int j = 0; j < 16 && j < length; j++)
          drift[j] = line[j].players[pilot_port];
      }
      for (int t = 0; t < length; t++) {
        if (scripts)
          for (int j = 0; j < 2; j++) {
            if (scripts[2 * i + j].style == -2)
              continue;
            if (pilots[j].mode == FIXED_SDI && t < pilots[j].hitlag) {
              pilots[j].prev = line[t].players[j];
              continue;
            }
            if (local && floors[j].right > floors[j].left) {
              Fighter pair[2];
              pilots[j].edge = local_pair(&last, j, &floors[j], pair);
              line[t].players[j] = react(&pilots[j], pair, pair + 1, t);
            } else {
              pilots[j].edge = main_edge(&last);
              line[t].players[j] = react(&pilots[j], &last.p[j], &last.p[1 - j], t);
            }
          }
        /* PPC drift is indexed by aerial motion frames. A hit on shield
           also suspends movement. Materialize every real controller row. */
        if (motion) {
          const int index = t - frozen;
          if (last.p[pilot_port].hitlag > 1) {
            line[t].players[pilot_port] = (Pad){0};
            frozen++;
          } else if (index < 16) {
            line[t].players[pilot_port] = drift[index];
          } else
            line[t].players[pilot_port] = (Pad){0};
        }
        if (msl_batch_step(b, line + t, &s, &end)) {
          failed = 1;
          break;
        }
        int finish = end.done;
        if (stop && t + 1 >= stop) {
          finish |= impact(last.p, s.slots, hits) ||
                    impact(last.p + 1, s.slots + 1, hits + 1);
          for (int j = 0; j < 2; j++)
            finish |= yoshi_block(&s.slots[j], &last.p[j],
                                  &s.slots[1-j], &last.p[1-j]);
        }
        take(&last, &s, end, hits, &last, line + t, b, w->read, floors);
        if (flight) {
          MslItem item = track_item(&s,item_type,&tracked);
          if (t >= skip)
            flight[offset+k] = item;
        }
        if (t >= skip) {
          if (partners)
            memcpy(partners + (offset + k) * 2, s.followers, sizeof(Fighter) * 2);
          dest[k++] = last;
        }
        if (finish || t + 1 == length) {
          counts[i] = t + 1;
          break;
        }
      }
      while (k < length - skip) {
        if (flight)
          flight[offset+k] = (MslItem){0};
        if (partners)
          memset(partners + (offset + k) * 2, 0, sizeof(Fighter) * 2);
        dest[k++] = last;
      }
    }
    failed |= msl_batch_record_damage_hits(b, NULL);
  }
  return failed;
}

/* Cheap approximate inverse of Marth's short airborne drift. x and vx are
   expressed outward relative to the lip. This only *proposes* stick inputs.
   Every candidate must qualify in the real simulator, including collision,
   landing height, contact and whether it exits on the very next frame. */
static uint32_t draw(uint32_t *s) {
  uint32_t v = *s;
  v ^= v << 13;
  v ^= v >> 17;
  v ^= v << 5;
  return *s = v;
}

int drift_search(float x, float vx, int duration, uint32_t seed, int size,
                 int trials, int8_t *outputs) {
  int count = 0;
  uint32_t s = seed ? seed : 1;
  for (int t = 0; t < trials && count < size; t++) {
    float pos = x, v = vx;
    int8_t *row = outputs + count * duration;
    int tail = draw(&s) % 4;
    for (int j = 0; j < duration; j++) {
      uint32_t u = draw(&s);
      int q = j >= duration - tail ? 80
                                   : (u % 8 < 3 ? ((u & 8) ? 80 : -80)
                                                : (int)((u >> 8) % 161) - 80);
      if (abs(q) < 23)
        q = 0;
      row[j] = q;
      v += q ? (q < 0 ? -.02f : .02f) + q * .000375f
             : fminf(.005f, fmaxf(-.005f, -v));
      pos += v;
    }
    if (pos <= .004f && pos > -.095f && v > .060f && pos + v - .06f >= -.004f &&
        pos + v - .06f < .065f)
      count++;
  }
  return count;
}

/* Archived planners may still use the original worker interface. */
int roll(const MslBatch *root, Worker *workers, int threads, int n, int length,
         const void *start, MslInput *inputs, void *out, int *counts,
         int stop, int skip, int motion, const Script *scripts, int players,
         MslItem *flight, int item_type, int64_t spawn) {
  return roll_observed(root, workers, threads, n, length, start, inputs, out, counts,
                       stop, skip, motion, scripts, players, flight, item_type, spawn, NULL, 0);
}
