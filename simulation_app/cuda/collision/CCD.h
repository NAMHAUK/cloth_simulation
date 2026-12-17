#pragma once

#include <vector_types.h>

struct CollisionCandidates;
struct EdgeVertexIndices;
struct TriangleVertexIndices;

double ccd(const CollisionCandidates& candidates,
           const float4* cloth_positions_t0,
           const float4* cloth_positions_t1,
           const float4* body_positions_t0,
           const float4* body_positions_t1,
           const TriangleVertexIndices* triangle_indices,
           const EdgeVertexIndices* cloth_edges,
           const EdgeVertexIndices* body_edges);
