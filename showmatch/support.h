/* The worker and the read-only probe share two steering targets. These
   coordinates never enter the simulator or the recorded controller tape. */
typedef struct {
  float left, right, height;
} Support;

typedef unsigned (*StageReader)(MslBatch *, const MslObservationPlayer *, Support *);
