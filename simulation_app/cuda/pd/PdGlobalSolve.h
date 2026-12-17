#pragma once

#include "utils/CudaUtils.h"

#include <glm/vec3.hpp>
#include <vector_types.h>

class PdGpuState;

struct JacobiBuffers
{
    glm::dvec3* positions = nullptr;
    double* residual_squared = nullptr;

    void release_buffers()
    {
        CUDA_CHECK(cudaFree(positions));
        CUDA_CHECK(cudaFree(residual_squared));

        *this = {};
    }
};

void solve_global(PdGpuState& state, float4* positions);
