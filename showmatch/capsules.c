// Read the live capsule coordinates from one instance of the local simulator.
// Include the implementation for its two opaque handle definitions and static
// capsule test. The exported queries are read-only.
#define supported_stage api_supported_stage
#define supported_character api_supported_character
#include "api.c"
#undef supported_character
#undef supported_stage
#include "runtime/batch.c"
#include "lb/lbcollision.c"
#include "mp/types.h"

// The map callback can enter LandingAir and be interrupted by an incoming
// hit in the very same step. The action at the end of the step then says
// Damage, but the game's recording hook still contains the landing result.
// Read this lane directly without binding the worker's thread-local state.
__attribute__((visibility("default"))) unsigned
tas_landings(MslBatch *handle) {
  const MslCoreMatch *m = msl_core_batch_match(handle->runtime, 0);
  unsigned result = 0;
  for (int j = 0; j < 2; ++j) {
    if (!m->fighters[j])
      continue;
    const Fighter *fp = GET_FIGHTER(m->fighters[j]);
    const MslCoreSlippiFighterState *rows = m->slippi.fighters;
    for (size_t i = 0; i < sizeof(m->slippi.fighters) / sizeof(*rows); ++i)
      if (rows[i].fighter == fp) {
        result |= (unsigned)rows[i].lcancel << (2 * j);
        break;
      }
  }
  return result;
}

// The phantom branch in Fighter_ProcessHit_8006D1EC records a delayed damage
// amount and owner. A full body hit can cancel it before the timer runs
// out. Read these fields at the onset of hitlag, before the owner moves.
__attribute__((visibility("default"))) int
tas_pending(MslBatch *handle, int victim, float *out) {
  if (!handle || victim < 0 || victim > 1 || !out)
    return -1;
  const MslCoreMatch *m = msl_core_batch_match(handle->runtime, 0);
  if (!m || !m->fighters[victim])
    return -1;
  const Fighter *fp = GET_FIGHTER(m->fighters[victim]);
  if (!(fp->dmg.x189C_unk_num_frames > 0))
    return 0;
  out[0] = fp->dmg.x189C_unk_num_frames;
  out[1] = fp->dmg.x1898;
  out[2] = fp->dmg.x1880.x;
  out[3] = fp->dmg.x1880.y;
  out[4] = fp->dmg.x1880.z;
  out[5] = out[6] = out[7] = -1;
  // Compare to live fighters first. Never dereference an item pointer
  // here, since a projectile could have been removed on this tick.
  for (int p = 0; p < 2; ++p) {
    for (int partner = 0; partner < 2; ++partner) {
      const Fighter_GObj *src =
          partner ? m->follower_fighters[p] : m->fighters[p];
      if (src && src == fp->dmg.x1894) {
        out[5] = p;
        out[6] = partner;
        out[7] = GET_FIGHTER(src)->motion_id;
      }
    }
  }
  return 1;
}

__attribute__((visibility("default"))) int
tas_distances(MslBatch *handle, int victim, float *out) {
  if (!handle || victim < 0 || victim > 1 || !out)
    return -1;
  const MslCoreMatch *m = msl_core_batch_match(handle->runtime, 0);
  if (!m || !m->fighters[victim] || !m->fighters[1 - victim])
    return -1;
  const Fighter *attacker = GET_FIGHTER(m->fighters[1 - victim]);
  const Fighter *defender = GET_FIGHTER(m->fighters[victim]);
  int n = 0;
  if (defender->hurt_capsules_len > 15)
    return -1;
  for (int i = 0; i < 4; ++i) {
    const HitCapsule *hit = &attacker->x914[i];
    if (!hit->state)
      continue;
    float r = hit->scale * (hit->x43_b1 ? 1.0f : attacker->x34_scale.y);
    for (int j = 0; j < defender->hurt_capsules_len; ++j) {
      const HurtCapsule *hurt = &defender->hurt_capsules[j].capsule;
      if (hurt->state != HurtCapsule_Enabled || !hurt->skip_update_pos ||
          !hurt->bone)
        continue;
      float *row = out + 6 * n++;
      row[0] = i;
      row[1] = hurt->bone_idx;
      for (int flatten = 0; flatten < 2; ++flatten) {
        // Use copies. Leave the pose, bone matrix, radii, swept
        // attacking hitbox and both controllers untouched.
        Vec3 h0 = hit->x58, h1 = hit->x4C;
        Vec3 a = hurt->a_pos, b = hurt->b_pos, p, q, contact;
        Mtx pose;
        memcpy(pose, hurt->bone->mtx, sizeof(pose));
        if (flatten)
          a.z = b.z = 0.0f;
        float overlap = -999.0f;
        int touch = lbColl_80006E58(&h0, &h1, &a, &b, &p, &q, pose, &contact,
                                    &overlap, r, hurt->scale,
                                    lbColl_804D7A38 * defender->x34_scale.y);
        row[2 + 2 * flatten] = touch;
        row[3 + 2 * flatten] = overlap;
      }
    }
  }
  return n;
}
// Enumerate the live collision joints after a transform. The map may
// include inactive surfaces, so walk the current joints only.
__attribute__((visibility("default"))) int
tas_surfaces(MslBatch *handle, int limit, float *out) {
  if (!handle || limit < 1 || !out)
    return -1;
  const MslCoreMatch *m = msl_core_batch_match(handle->runtime, 0);
  if (!m)
    return -1;
  const MslMpLibState *st = &m->source.mp_lib;
  if (!st->data)
    return -1;
  int n = 0;
  for (const CollJoint *joint = st->joint_list_start; joint; joint = joint->next) {
    const MapJoint *j = joint->inner;
    const int starts[] = {j->floor_start,j->ceiling_start,j->right_wall_start,
                        j->left_wall_start,j->dynamic_start};
    const int counts[] = {j->floor_count,j->ceiling_count,j->right_wall_count,
                        j->left_wall_count,j->dynamic_count};
    for (int k=0;k<5;++k)
      for (int a=0;a<counts[k];++a) {
        const int i=starts[k]+a;
        if (i<0 || i>=st->data->line_count || n>=limit)
          return -1;
        const MapLine *line=st->lines[i].x0;
        const Vec2 v0=st->vertices[line->v0_idx].pos;
        const Vec2 v1=st->vertices[line->v1_idx].pos;
        float *row=out+8*n++;
        row[0]=k;
        row[1]=i;
        row[2]=line->lo_flags;
        row[3]=joint-st->joints;
        row[4]=v0.x;
        row[5]=v0.y;
        row[6]=v1.x;
        row[7]=v1.y;
      }
  }
  return n;
}

// First active frame and horizontal reach for the optional calibration tool.
// Read attacking capsules directly, including grabs. The opponent can be
// on the other end of the stage.
__attribute__((visibility("default"))) int
tas_reach(MslBatch *handle, int port, float *out) {
  if (!handle || port < 0 || port > 1 || !out)
    return -1;
  const MslCoreMatch *m = msl_core_batch_match(handle->runtime, 0);
  if (!m || !m->fighters[port])
    return -1;
  const Fighter *p = GET_FIGHTER(m->fighters[port]);
  int n = 0;
  for (int i = 0; i < 4; ++i) {
    const HitCapsule *hit = &p->x914[i];
    if (!hit->state)
      continue;
    float r = hit->scale * (hit->x43_b1 ? 1.0f : p->x34_scale.y);
    float *row = out + 4*n++;
    row[0] = hit->x4C.x;
    row[1] = hit->x4C.y;
    row[2] = hit->x4C.z;
    row[3] = r;
  }
  return n;
}
