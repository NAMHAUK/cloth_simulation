#include "gpu/pd/PdGpuState.h"
#include "pd/PdGlobalSolve.h"
#include "pd/PdSystemMatrix.h"
#include "utils/CudaUtils.h"

#include <utility>

#include <cooperative_groups.h>
#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>
#include <glm/geometric.hpp>

namespace {
constexpr std::uint32_t block_size = 256;
constexpr unsigned threads_per_row = 4;
constexpr std::uint32_t max_iterations = 1000;
constexpr double relative_tolerance_squared = 1.0e-10;

__global__ void prepare_jacobi_kernel(const double* inverse_diagonal,
                                      JacobiBuffers buffers,
                                      glm::dvec3* rhs,
                                      const float4* positions,
                                      std::uint32_t vertex_count)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    double squared_length = 0.0;

    if (index < vertex_count) {
        const glm::dvec3 position(positions[index].x, positions[index].y, positions[index].z);
        buffers.positions[index] = position;
        buffers.positions[index + vertex_count] = position;

        const auto b = rhs[index];
        squared_length = glm::dot(b, b);
        rhs[index] = inverse_diagonal[index] * b;
    }

    // ||b||² 계산
    __shared__ cub::BlockReduce<double, block_size>::TempStorage storage;
    const double block_sum = cub::BlockReduce<double, block_size>(storage).Sum(squared_length);
    if (threadIdx.x == 0) {
        atomicAdd(buffers.residual_squared, block_sum);
    }
}

__global__ void compute_rhs_term_kernel(CSRMatrix B,
                                        const double* inverse_diagonal,
                                        const glm::dvec3* scaled_rhs,
                                        glm::dvec3* rhs_term,
                                        std::uint32_t vertex_count)
{
    const auto row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= vertex_count) {
        return;
    }

    // D⁻¹b + D⁻¹B(D⁻¹b)
    rhs_term[row] = scaled_rhs[row] + inverse_diagonal[row] * B.multiply_row(row, scaled_rhs);
}

__global__ void iterate_jacobi_kernel(PdSystemMatrix matrix,
                                      JacobiBuffers buffers,
                                      const glm::dvec3* scaled_rhs,
                                      const glm::dvec3* positions,
                                      glm::dvec3* next_positions,
                                      double omega,
                                      std::uint32_t vertex_count)
{
    const auto group = cooperative_groups::tiled_partition<threads_per_row>(cooperative_groups::this_thread_block());
    const std::uint32_t row = (blockIdx.x * blockDim.x + threadIdx.x) / threads_per_row;

    double squared_length = 0.0;
    if (row < vertex_count) {
        const auto squared_Rx = matrix.a_jacobi_operator.squared_R.multiply_row(row, positions, group);
        const auto Bx = matrix.B.multiply_row(row, positions, group);

        if (group.thread_rank() == 0) {
            // x̃ₖ₊₁ = R²xₖ + D⁻¹b + R(D⁻¹b)
            const auto jacobi_position = squared_Rx + buffers.rhs_term[row];

            // xₖ₊₁ = x̃ₖ₊₁ + (ωₖ₊₁ − 1)(x̃ₖ₊₁ − xₖ₋₁)
            const auto previous_position = next_positions[row];
            next_positions[row] = jacobi_position + (omega - 1.0) * (jacobi_position - previous_position);

            // ||rᵢ||² = (b - Dx + Bx)²
            const auto residual = (scaled_rhs[row] - positions[row]) / matrix.inverse_D[row] + Bx;
            squared_length = glm::dot(residual, residual);
        }
    }

    __shared__ cub::BlockReduce<double, block_size>::TempStorage storage;
    const double block_sum = cub::BlockReduce<double, block_size>(storage).Sum(squared_length);
    if (threadIdx.x == 0) {
        atomicAdd(buffers.residual_squared, block_sum);
    }
}

__global__ void store_positions_kernel(const glm::dvec3* solution, float4* positions, std::uint32_t vertex_count)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < vertex_count) {
        positions[index].x = static_cast<float>(solution[index].x);
        positions[index].y = static_cast<float>(solution[index].y);
        positions[index].z = static_cast<float>(solution[index].z);
    }
}
}

void solve_global(PdGpuState& state, float4* positions)
{
    const std::uint32_t vertex_count = state.cloth_gpu_state().vertex_count();

    // 1. D⁻¹b + D⁻¹B(D⁻¹b), ||b||² 계산
    CUDA_CHECK(cudaMemsetAsync(state.jacobi_buffers_.residual_squared, 0, sizeof(double)));
    prepare_jacobi_kernel<<<block_count(vertex_count, block_size), block_size>>>(state.system_matrix_.inverse_D,
                                                                                 state.jacobi_buffers_,
                                                                                 state.rhs_buffer_,
                                                                                 positions,
                                                                                 vertex_count);
    CUDA_CHECK(cudaGetLastError());

    compute_rhs_term_kernel<<<block_count(vertex_count, block_size), block_size>>>(state.system_matrix_.B,
                                                                                   state.system_matrix_.inverse_D,
                                                                                   state.rhs_buffer_,
                                                                                   state.jacobi_buffers_.rhs_term,
                                                                                   vertex_count);
    CUDA_CHECK(cudaGetLastError());

    // 2. jacobi iteration -> x 계산
    const double tolerance = relative_tolerance_squared * read_gpu_scalar(state.jacobi_buffers_.residual_squared);
    const double rho = state.system_matrix_.vBv / read_gpu_scalar(state.system_matrix_.vDv);
    const double a_jacobi_rho_squared = (rho * rho) * (rho * rho);

    glm::dvec3* current_positions = state.jacobi_buffers_.positions;
    glm::dvec3* next_positions = current_positions + vertex_count;
    double omega = 1.0;
    const auto iteration_blocks = block_count(vertex_count * threads_per_row, block_size);

    for (std::uint32_t iteration = 0;; ++iteration) {
        omega = compute_chebyshev_omega(iteration, a_jacobi_rho_squared, omega);
        CUDA_CHECK(cudaMemsetAsync(state.jacobi_buffers_.residual_squared, 0, sizeof(double)));
        iterate_jacobi_kernel<<<iteration_blocks, block_size>>>(state.system_matrix_,
                                                                state.jacobi_buffers_,
                                                                state.rhs_buffer_,
                                                                current_positions,
                                                                next_positions,
                                                                omega,
                                                                vertex_count);
        CUDA_CHECK(cudaGetLastError());

        if (read_gpu_scalar(state.jacobi_buffers_.residual_squared) <= tolerance ||
            iteration == max_iterations) {
            break;
        }

        std::swap(current_positions, next_positions);
    }

    store_positions_kernel<<<block_count(vertex_count, block_size), block_size>>>(current_positions,
                                                                                  positions,
                                                                                  vertex_count);
    CUDA_CHECK(cudaGetLastError());
}
