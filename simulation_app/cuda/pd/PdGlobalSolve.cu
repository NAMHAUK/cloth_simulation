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
constexpr float relative_tolerance = 1.0e-4f;

__global__ void prepare_rhs_kernel(float* rhs,
                                   const float* inverse_diagonal,
                                   float* norm_squared,
                                   std::uint32_t vertex_count)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    float squared_length = 0.0f;
    if (index < vertex_count) {
        for (std::uint32_t axis = 0; axis < 3; ++axis) {
            float& value = rhs[index + axis * vertex_count];
            squared_length += value * value;
            value *= inverse_diagonal[index];
        }
    }

    // ||b||² 계산
    __shared__ cub::BlockReduce<float, block_size>::TempStorage storage;
    const float block_sum = cub::BlockReduce<float, block_size>(storage).Sum(squared_length);
    if (threadIdx.x == 0) {
        atomicAdd(norm_squared, block_sum);
    }
}

__global__ void iterate_jacobi_kernel(PdSystemMatrix matrix,
                                      const float* scaled_rhs,
                                      const float4* positions,
                                      float4* next_positions,
                                      float* residual_norm_squared,
                                      std::uint32_t vertex_count)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    float squared_length = 0.0f;
    if (index < vertex_count) {
        // Bx
        glm::vec3 bx(0.0f);
        for (auto entry = matrix.row_offsets_ptr[index]; entry < matrix.row_offsets_ptr[index + 1]; ++entry) {
            const auto x = glm::make_vec3(&positions[matrix.col_indices_ptr[entry]].x);
            bx += matrix.values_ptr[entry] * x;
        }

        // 
        const float inverse_diagonal = matrix.inverse_D[index];
        const glm::vec3 rhs(scaled_rhs[index], scaled_rhs[index + vertex_count], scaled_rhs[index + 2 * vertex_count]);
        const glm::vec3 next_position = rhs + inverse_diagonal * bx;
        next_positions[index] = make_float4(next_position.x, next_position.y, next_position.z, positions[index].w);

        const glm::vec3 position = glm::make_vec3(&positions[index].x);
        const glm::vec3 residual = (rhs - position) / inverse_diagonal + bx;
        squared_length = glm::dot(residual, residual);
    }

    __shared__ cub::BlockReduce<float, block_size>::TempStorage storage;
    const float block_sum = cub::BlockReduce<float, block_size>(storage).Sum(squared_length);
    if (threadIdx.x == 0) {
        atomicAdd(residual_norm_squared, block_sum);
    }
}
}

void solve_global(PdGpuState& state, float4* positions)
{
    const std::uint32_t vertex_count = state.cloth_gpu_state().vertex_count();

    // 1. D⁻¹b, ||b||² 계산
    CUDA_CHECK(cudaMemsetAsync(state.jacobi_buffers_.residual_squared, 0, sizeof(float)));
    prepare_rhs_kernel<<<block_count(vertex_count, block_size), block_size>>>(
        state.rhs_buffer_,
        state.system_matrix_.inverse_D,
        state.jacobi_buffers_.residual_squared,
        vertex_count);
    CUDA_CHECK(cudaGetLastError());

    // 2. jacobi iteration -> x 계산
    const float rhs_norm_squared = read_gpu_scalar(state.jacobi_buffers_.residual_squared);
    const float tolerance_squared = relative_tolerance * relative_tolerance * rhs_norm_squared;

    float4* current_positions = positions;
    float4* next_positions = state.jacobi_buffers_.positions;

    for (std::uint32_t iteration = 0;; ++iteration) {
        CUDA_CHECK(cudaMemsetAsync(state.jacobi_buffers_.residual_squared, 0, sizeof(float)));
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

    if (current_positions != positions) {
        CUDA_CHECK(
            cudaMemcpyAsync(positions, current_positions, sizeof(float4) * vertex_count, cudaMemcpyDeviceToDevice));
    }
}
