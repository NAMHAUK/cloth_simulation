#pragma once

#include <vector_types.h>

struct TriangleBvhBuffers;
struct EdgeBvhBuffers;

void update_triangle_bvh_bounds(const TriangleBvhBuffers& bvh,
                                const float4* prev_positions,
                                const float4* cur_positions);

void update_edge_bvh_bounds(const EdgeBvhBuffers& bvh, const float4* prev_positions, const float4* cur_positions);
