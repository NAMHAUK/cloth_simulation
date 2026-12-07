#pragma once

#include <glm/vec3.hpp>
#include <vector_types.h>

class PdClothGpuState;
class PdConstraints;

void compute_constraint_rhs_matrices(PdConstraints& constraints);

void compute_inertia_rhs(glm::dvec3* rhs,
                         const float4* predicted_positions,
                         const PdClothGpuState& cloth_state,
                         double inv_dt_squared);

void accumulate_constraint_rhs(PdConstraints& constraints, glm::dvec3* rhs);
