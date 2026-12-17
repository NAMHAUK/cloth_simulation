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

    // chebyshev acceleration
    double* eigenvector_squares = nullptr;
    double vBv = 0.0;
    double* vDv = nullptr;

    void release_buffers()
    {
        CUDA_CHECK(cudaFree(row_offsets_ptr));
        CUDA_CHECK(cudaFree(col_indices_ptr));
        CUDA_CHECK(cudaFree(values_ptr));
        CUDA_CHECK(cudaFree(base_D));
        CUDA_CHECK(cudaFree(inverse_D));
        CUDA_CHECK(cudaFree(eigenvector_squares));
        CUDA_CHECK(cudaFree(vDv));

        *this = {};
    }
};

void initialize_pd_system(PdGpuState& state);
void initialize_eigenvector(PdSystemMatrix& matrix, std::uint32_t vertex_count);
double compute_chebyshev_omega(std::uint32_t iteration, double rho_squared, double previous_omega);
void update_pd_system(PdGpuState& state);
