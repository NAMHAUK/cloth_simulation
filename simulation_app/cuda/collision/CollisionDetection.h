#pragma once

#include <cstdint>

#include <vector_types.h>

class PdGpuState;

std::uint32_t collision_culling(const float4* previous_positions, const float4* positions, PdGpuState& state);
void detect_body_collisions(const float4* positions, const float4* body_positions, PdGpuState& state);
