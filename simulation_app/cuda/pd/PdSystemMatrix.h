#pragma once

#include "utils/CudaUtils.h"

#include <cstdint>

class PdGpuState;

struct PdSystemMatrix
{   
    // off-diagonal matrix
    std::int32_t* row_offsets_ptr = nullptr;
    std::int32_t* col_indices_ptr = nullptr;
    double* values_ptr = nullptr;

    // diagonal matrix
    double* base_D = nullptr;
    double* inverse_D = nullptr;

    void release_buffers()
    {
        CUDA_CHECK(cudaFree(row_offsets_ptr));
        CUDA_CHECK(cudaFree(col_indices_ptr));
        CUDA_CHECK(cudaFree(values_ptr));
        CUDA_CHECK(cudaFree(base_D));
        CUDA_CHECK(cudaFree(inverse_D));

        *this = {};
    }
};

void initialize_pd_system(PdGpuState& state);
void update_pd_system(PdGpuState& state);
