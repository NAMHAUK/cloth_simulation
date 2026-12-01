#include "gpu/pd/PdGpuState.h"
#include "pd/PdGlobalSolve.h"
#include "utils/CudaUtils.h"

#include <utility>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>
#include <glm/geometric.hpp>
#include <glm/gtc/type_ptr.hpp>

namespace {
constexpr std::uint32_t block_size = 256;
constexpr std::uint32_t max_iterations = 10000;
constexpr double relative_tolerance = 1.0e-4;

__global__ void prepare_jacobi_kernel(const double* inverse_diagonal,
                                      JacobiBuffers buffers,
                                      double* rhs,
                                      const float4* positions,
                                      std::uint32_t vertex_count)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    double squared_length = 0.0;
    if (index < vertex_count) {
        buffers.positions[index] = make_double3(positions[index].x, positions[index].y, positions[index].z);
        
        for (std::uint32_t axis = 0; axis < 3; ++axis) {
            double& value = rhs[index + axis * vertex_count];
            squared_length += value * value;
            value *= inverse_diagonal[index];
        }
    }

    // ||b||² 계산
    __shared__ cub::BlockReduce<double, block_size>::TempStorage storage;
    const double block_sum = cub::BlockReduce<double, block_size>(storage).Sum(squared_length);
    if (threadIdx.x == 0) {
        atomicAdd(buffers.residual_squared, block_sum);
    }
}

__global__ void iterate_jacobi_kernel(PdSystemMatrix matrix,
                                      const double* scaled_rhs,
                                      const double3* positions,
                                      double3* next_positions,
                                      double* residual_norm_squared,
                                      std::uint32_t vertex_count)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    double squared_length = 0.0;
    if (index < vertex_count) {
        // Bx
        glm::dvec3 bx(0.0);
        for (auto entry = matrix.row_offsets_ptr[index]; entry < matrix.row_offsets_ptr[index + 1]; ++entry) {
            const auto x = glm::make_vec3(&positions[matrix.col_indices_ptr[entry]].x);
            bx += matrix.values_ptr[entry] * x;
        }

        // x_next = D⁻¹b + D⁻¹Bx
        const double inverse_diagonal = matrix.inverse_D[index];
        const glm::dvec3 rhs(scaled_rhs[index], scaled_rhs[index + vertex_count], scaled_rhs[index + 2 * vertex_count]);
        const glm::dvec3 next_position = rhs + inverse_diagonal * bx;
        next_positions[index] = make_double3(next_position.x, next_position.y, next_position.z);

        // ||rᵢ||² = (b - Dx + Bx)²
        const glm::dvec3 position = glm::make_vec3(&positions[index].x);
        const glm::dvec3 residual = (rhs - position) / inverse_diagonal + bx;
        squared_length = glm::dot(residual, residual);
    }

    __shared__ cub::BlockReduce<double, block_size>::TempStorage storage;
    const double block_sum = cub::BlockReduce<double, block_size>(storage).Sum(squared_length);
    if (threadIdx.x == 0) {
        atomicAdd(residual_norm_squared, block_sum);
    }
}

__global__ void store_positions_kernel(const double3* solution, float4* positions, std::uint32_t vertex_count)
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

    // 1. D⁻¹b, ||b||² 계산
    CUDA_CHECK(cudaMemsetAsync(state.jacobi_buffers_.residual_squared, 0, sizeof(double)));
    prepare_jacobi_kernel<<<block_count(vertex_count, block_size), block_size>>>(
        state.system_matrix_.inverse_D,
        state.jacobi_buffers_,
        state.rhs_buffer_,
        positions,
        vertex_count);
    CUDA_CHECK(cudaGetLastError());

    // 2. jacobi iteration -> x 계산
    const double rhs_norm_squared = read_gpu_scalar(state.jacobi_buffers_.residual_squared);
    const double tolerance_squared = relative_tolerance * relative_tolerance * rhs_norm_squared;

    double3* current_positions = state.jacobi_buffers_.positions;
    double3* next_positions = current_positions + vertex_count;

    for (std::uint32_t iteration = 0;; ++iteration) {
        CUDA_CHECK(cudaMemsetAsync(state.jacobi_buffers_.residual_squared, 0, sizeof(double)));
        iterate_jacobi_kernel<<<block_count(vertex_count, block_size), block_size>>>(
            state.system_matrix_,
            state.rhs_buffer_,
            current_positions,
            next_positions,
            state.jacobi_buffers_.residual_squared,
            vertex_count);
        CUDA_CHECK(cudaGetLastError());

        if (read_gpu_scalar(state.jacobi_buffers_.residual_squared) <= tolerance_squared ||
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
