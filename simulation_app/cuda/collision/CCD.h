#pragma once

#include <cstdint>

#include <vector_types.h>

struct TriangleVertexIndices;

double ccd(const uint2* candidates,
           std::uint32_t candidate_count,
           const float4* cloth_positions_t0,
           const float4* cloth_positions_t1,
           const float4* body_positions_t0,
           const float4* body_positions_t1,
           const TriangleVertexIndices* triangle_indices);
