/* Proposal targets in world coordinates. Use the current sample every
   tick. No candidate is credited until a real collision in the rollout. */
#include "shelves.h"

static float nearest_shelf(const Shelf *shelves, int n, float x, float y,
                           float margin) {
  float best = 0.0f;
  for (int i = 0; i < n; i++) {
    const Shelf *s = &shelves[i];
    if (x < s->left - margin || x > s->right + margin)
      continue;
    if (best == 0.0f || fabsf(y - s->height) < fabsf(y - best))
      best = s->height;
  }
  return best;
}

#define AIM_FOR(name) nearest_shelf(shelves_##name, sizeof(shelves_##name) / sizeof(Shelf), x, y, margin)

static float landing_target(const Sample *s, float x, float y, float margin) {
  float ax = fabsf(x);
  switch (s->stage_id) {
  case MSL_STAGE_FOUNTAIN_OF_DREAMS:
    if (ax >= 21.0f - margin && ax <= 49.5f + margin) {
      float h = (x < 0 ? s->left : s->right) * 0.75f + 1.125f;
      if (h > 1.2f)
        return h;
    }
    return AIM_FOR(FOUNTAIN_OF_DREAMS);
  case MSL_STAGE_YOSHIS_STORY:
    if (s->cloud_y < 0.0f && (y < -2.0f || ax > 56.0f) &&
        y < s->cloud_y + 8.0f && fabsf(s->cloud_x - x) < RANDALL_HALF_WIDTH + margin)
      return s->cloud_y;
    return AIM_FOR(YOSHIS_STORY);
  case MSL_STAGE_DREAM_LAND_N64:
    return AIM_FOR(DREAM_LAND_N64);
  case MSL_STAGE_BATTLEFIELD:
    return AIM_FOR(BATTLEFIELD);
  case MSL_STAGE_POKEMON_STADIUM:
    /* The sign switches first. An outgoing set of platforms is still
       present during the announcement of the next transformation. */
    if (!s->stadium_type || (s->stadium_type == 5 && !s->stadium_phase) ||
        (s->stadium_type != 5 && (s->stadium_phase == 2 || s->stadium_phase == 3)))
      return AIM_FOR(POKEMON_STADIUM);
    if (!s->stadium_phase) {
      switch (s->stadium_type) {
      case 3: return AIM_FOR(STADIUM_3);
      case 4: return AIM_FOR(STADIUM_4);
      case 6: return AIM_FOR(STADIUM_6);
      case 9: return AIM_FOR(STADIUM_9);
      }
    }
    return 0;
  default: /* Final Destination has no platforms. */
    return 0;
  }
}

#undef AIM_FOR
