#pragma once

#include "pd/AJacobi.h"
#include "utils/CudaUtils.h"

#include <cstdint>

class PdConstraints;
class PdGpuState;

struct PdSystemMatrix
{   
    // off-diagonal matrix
    CSRMatrix B;
    AJacobiOperator a_jacobi_operator;

    // diagonal matrix
    double* base_D = nullptr;
    double* inverse_D = nullptr;

    // chebyshev acceleration
    double* eigenvector_squares = nullptr;
    double vBv = 0.0;
    double* vDv = nullptr;

    void apply_constraints(PdConstraints& pd_constraints, std::uint32_t vertex_count);

    void release_buffers()
    {
        B.release_buffers();
        a_jacobi_operator.release_buffers();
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
