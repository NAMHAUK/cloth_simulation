#include "gpu/pd/ConstraintTypes.h"
#include "gpu/pd/PdClothGpuState.h"
#include "gpu/pd/PdConstraints.h"
#include "pd/PdRhs.h"
#include "utils/CudaUtils.h"

#include <cuda_runtime.h>

namespace {
constexpr std::uint32_t block_size = 256;

template <typename Constraint>
__global__ void compute_constraint_rhs_matrices_kernel(Constraint* constraints, std::uint32_t constraint_count)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= constraint_count) {
        return;
    }

    Constraint& constraint = constraints[index];

    // rhs_matrix = w * Aᵀ * B
    // rhs_matrix[row, column] = weight * (Aᵀ[row, :]·B[:, column])
    for (std::uint32_t row = 0; row < constraint.vertex_count; ++row) {
        for (std::uint32_t column = 0; column < constraint.projection_vector_count; ++column) {
            double value = 0.0;

            for (std::uint32_t k = 0; k < constraint.matrix_row_count; ++k) {
                value += static_cast<double>(constraint.A[k][row]) * constraint.B[k][column];
            }

            constraint.rhs_matrix[row][column] = constraint.weight * value;
        }
    }
}

__global__ void compute_inertia_rhs_kernel(double* rhs,
                                           const float* masses,
                                           const float4* predicted_positions,
                                           std::uint32_t vertex_count,
                                           double inv_dt_squared)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= vertex_count) {
        return;
    }

    // rhs_i = (m_i / h^2) * s_i
    const double coefficient = masses[index] * inv_dt_squared;
    const float4 position = predicted_positions[index];

    double* rhs_x = rhs;
    double* rhs_y = rhs + vertex_count;
    double* rhs_z = rhs + 2 * vertex_count;

    rhs_x[index] = coefficient * position.x;
    rhs_y[index] = coefficient * position.y;
    rhs_z[index] = coefficient * position.z;
}

template <typename Constraint>
__global__ void accumulate_constraint_rhs_kernel(const Constraint* constraints,
                                                 std::uint32_t constraint_count,
                                                 double* rhs,
                                                 std::uint32_t vertex_count)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= constraint_count) {
        return;
    }

    const Constraint& constraint = constraints[index];

    double* rhs_x = rhs;
    double* rhs_y = rhs + vertex_count;
    double* rhs_z = rhs + 2 * vertex_count;

    // rhs_matrix = w · A^T · B
    // rhs += sum (w · S^T · A^T · B · p)
    for (std::uint32_t row = 0; row < constraint.vertex_count; ++row) {
        double3 rhs_value = make_double3(0.0, 0.0, 0.0);

        for (std::uint32_t column = 0; column < constraint.projection_vector_count; ++column) {
            const double coefficient = constraint.rhs_matrix[row][column];
            const float3 p = constraint.p[column];

            rhs_value.x += coefficient * p.x;
            rhs_value.y += coefficient * p.y;
            rhs_value.z += coefficient * p.z;
        }

        const std::uint32_t vertex_index = constraint.vertex_indices[row];
        atomicAdd(&rhs_x[vertex_index], rhs_value.x);
        atomicAdd(&rhs_y[vertex_index], rhs_value.y);
        atomicAdd(&rhs_z[vertex_index], rhs_value.z);
    }
}
}

void compute_constraint_rhs_matrices(PdConstraints& constraints)
{
    constraints.execute_each([](const auto& constraint_set) {
        compute_constraint_rhs_matrices_kernel<<<block_count(constraint_set.count, block_size), block_size>>>(
            constraint_set.buffer,
            constraint_set.count);
        CUDA_CHECK(cudaGetLastError());
    });
}

void compute_inertia_rhs(double* rhs,
                         const float4* predicted_positions,
                         const PdClothGpuState& cloth_state,
                         double inv_dt_squared)
{
    const std::uint32_t vertex_count = cloth_state.vertex_count();
    compute_inertia_rhs_kernel<<<block_count(vertex_count, block_size), block_size>>>(rhs,
                                                                                      cloth_state.mass_buffer(),
                                                                                      predicted_positions,
                                                                                      vertex_count,
                                                                                      inv_dt_squared);
    CUDA_CHECK(cudaGetLastError());
}

void accumulate_constraint_rhs(PdConstraints& constraints, double* rhs, std::uint32_t vertex_count)
{
    constraints.execute_each([rhs, vertex_count](const auto& constraint_set) {
        accumulate_constraint_rhs_kernel<<<block_count(constraint_set.count, block_size), block_size>>>(
            constraint_set.buffer,
            constraint_set.count,
            rhs,
            vertex_count);
        CUDA_CHECK(cudaGetLastError());
    });
}
