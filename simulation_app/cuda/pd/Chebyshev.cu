#include "pd/PdSystemMatrix.h"
#include "utils/CudaUtils.h"

#include <cstdint>

#include <cuda/std/functional>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/functional.h>
#include <thrust/inner_product.h>
#include <thrust/transform.h>

namespace {
constexpr std::uint32_t block_size = 256;

__global__ void multiply_off_diagonal_kernel(PdSystemMatrix matrix,
                                             const double* v,
                                             double* Bv,
                                             std::uint32_t vertex_count)
{
    const std::uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    
    // Bv[row] = Σ B[row, column] × v[column]
    if (row < vertex_count) {
        double value = 0.0;
        for (auto index = matrix.row_offsets_ptr[row]; index < matrix.row_offsets_ptr[row + 1]; ++index) {
            const auto col = matrix.col_indices_ptr[index];
            value += matrix.values_ptr[index] * v[col];
        }

        Bv[row] = value;
    }
}
}

void initialize_eigenvector(PdSystemMatrix& matrix, std::uint32_t vertex_count)
{
    constexpr int power_iterations = 10;

    CUDA_CHECK(cudaMalloc(&matrix.eigenvector_squares, sizeof(double) * vertex_count));
    double* v = matrix.eigenvector_squares;
    thrust::fill(thrust::device, v, v + vertex_count, 1.0);

    // v = D⁻¹Bv를 반복해서 오차가 느리게 줄어드는 방향을 근사
    thrust::device_vector<double> Bv(vertex_count, thrust::no_init);
    for (int iteration = 0; iteration < power_iterations; ++iteration) {
        multiply_off_diagonal_kernel<<<block_count(vertex_count, block_size), block_size>>>(matrix,
                                                                                            v,
                                                                                            Bv.data().get(),
                                                                                            vertex_count);
        CUDA_CHECK(cudaGetLastError());
        
        // v = D⁻¹Bv
        thrust::transform(thrust::device, Bv.begin(), Bv.end(), matrix.base_D, v, cuda::std::divides<>());
    }

    multiply_off_diagonal_kernel<<<block_count(vertex_count, block_size), block_size>>>(matrix,
                                                                                        v,
                                                                                        Bv.data().get(),
                                                                                        vertex_count);
    CUDA_CHECK(cudaGetLastError());

    matrix.vBv = thrust::inner_product(thrust::device, v, v + vertex_count, Bv.begin(), 0.0);
    thrust::transform(thrust::device, v, v + vertex_count, v, thrust::square<>()); // v = v^2
}

double compute_chebyshev_omega(std::uint32_t iteration, double rho_squared, double previous_omega)
{
    if (iteration == 0) {
        return 1.0;
    }
    if (iteration == 1) {
        return 2.0 / (2.0 - rho_squared);
    }
    return 4.0 / (4.0 - rho_squared * previous_omega);
}
