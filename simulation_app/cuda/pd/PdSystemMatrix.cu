#include "gpu/pd/ConstraintTypes.h"
#include "gpu/pd/PdGpuState.h"
#include "pd/AJacobi.h"
#include "pd/PdSystemMatrix.h"
#include "utils/CudaUtils.h"

#include <cstdint>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/sort.h>

namespace {
constexpr std::uint32_t block_size = 256;

__global__ void initialize_diagonal_kernel(double* diagonal,
                                           std::uint32_t vertex_count,
                                           const float* masses,
                                           double inv_dt_squared)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < vertex_count) {
        diagonal[index] = masses[index] * inv_dt_squared;
    }
}

template <typename Constraint>
__global__ void write_constraint_elements_kernel(CSRMatrix::Element* elements,
                                                 double* diagonal,
                                                 const Constraint* constraints,
                                                 std::uint32_t constraint_count)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= constraint_count) {
        return;
    }

    const Constraint& constraint = constraints[index];
    std::uint32_t offset = index * Constraint::vertex_count * (Constraint::vertex_count - 1);

    for (std::uint32_t column_a = 0; column_a < Constraint::vertex_count; ++column_a) {
        for (std::uint32_t column_b = 0; column_b < Constraint::vertex_count; ++column_b) {
            // Aᵀ·A[column_a, column_b]: A의 column_a와 column_b 내적
            double value = 0.0;
            for (std::uint32_t row = 0; row < Constraint::matrix_row_count; ++row) {
                value += static_cast<double>(constraint.A[row][column_a]) * constraint.A[row][column_b];
            }
            value *= constraint.weight;

            if (column_a == column_b) {
                atomicAdd(&diagonal[constraint.vertex_indices[column_a]], value);
            } else {
                elements[offset] = {constraint.vertex_indices[column_a], constraint.vertex_indices[column_b], -value};
                ++offset;
            }
        }
    }
}

__global__ void accumulate_contact_diagonal_kernel(double* diagonal,
                                                   const BodyCollisionConstraint* constraints,
                                                   std::uint32_t constraint_count)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < constraint_count) {
        const BodyCollisionConstraint& constraint = constraints[index];
        atomicAdd(&diagonal[constraint.vertex_indices[0]], static_cast<double>(constraint.weight));
    }
}

__global__ void invert_diagonal_kernel(PdSystemMatrix matrix, std::uint32_t vertex_count)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    
    double vDv_term = 0.0;
    if (index < vertex_count) {
        const double diagonal_element = matrix.inverse_D[index];
        vDv_term = diagonal_element * matrix.eigenvector_squares[index];
        matrix.inverse_D[index] = 1.0 / diagonal_element;
    }

    __shared__ cub::BlockReduce<double, block_size>::TempStorage storage;
    const double block_sum = cub::BlockReduce<double, block_size>(storage).Sum(vDv_term);
    if (threadIdx.x == 0) {
        atomicAdd(matrix.vDv, block_sum);
    }
}
}

void PdSystemMatrix::apply_constraints(PdConstraints& pd_constraints, std::uint32_t vertex_count)
{
    // 각 constraint에 대해 system matrix 값 계산
    std::uint32_t element_count = 0;
    pd_constraints.execute_each(
        [&](const auto& constraints) { element_count += constraints.off_diagonal_entry_count(); });

    thrust::device_vector<CSRMatrix::Element> matrix_elements(element_count, thrust::no_init);

    std::uint32_t offset = 0;
    pd_constraints.execute_each([&](const auto& constraints) {
        write_constraint_elements_kernel<<<block_count(constraints.count, block_size), block_size>>>(
            matrix_elements.data().get() + offset,
            base_D,
            constraints.buffer,
            constraints.count);
        CUDA_CHECK(cudaGetLastError());

        offset += constraints.off_diagonal_entry_count();
    });

    // off-diagonal matrix(B) build
    thrust::sort(matrix_elements.begin(), matrix_elements.end());
    B.build(matrix_elements.data().get(), element_count, vertex_count);
}

void initialize_pd_system(PdGpuState& state)
{
    const std::uint32_t vertex_count = state.cloth_gpu_state().vertex_count();
    PdSystemMatrix& matrix = state.system_matrix_;

    // mass로 diagonal matrix 초기화
    initialize_diagonal_kernel<<<block_count(vertex_count, block_size), block_size>>>(
        matrix.base_D,
        vertex_count,
        state.cloth_gpu_state().mass_buffer(),
        state.inv_dt_squared_);
    CUDA_CHECK(cudaGetLastError());

    matrix.apply_constraints(state.constraints(), vertex_count);
    build_squared_R(matrix.a_jacobi_operator, matrix.B, vertex_count);
    initialize_eigenvector(matrix, vertex_count);
}

void update_pd_system(PdGpuState& state)
{
    const std::uint32_t vertex_count = state.cloth_gpu_state().vertex_count();
    PdSystemMatrix& matrix = state.system_matrix_;
    CUDA_CHECK(
        cudaMemcpyAsync(matrix.inverse_D, matrix.base_D, sizeof(double) * vertex_count, cudaMemcpyDeviceToDevice));

    const auto& contacts = state.constraints().get<ConstraintIndex::BodyCollision>();
    if (contacts.count > 0) {
        accumulate_contact_diagonal_kernel<<<block_count(contacts.count, block_size), block_size>>>(matrix.inverse_D,
                                                                                                    contacts.buffer,
                                                                                                    contacts.count);
        CUDA_CHECK(cudaGetLastError());
    }

    CUDA_CHECK(cudaMemsetAsync(matrix.vDv, 0, sizeof(double)));
    invert_diagonal_kernel<<<block_count(vertex_count, block_size), block_size>>>(matrix, vertex_count);
    CUDA_CHECK(cudaGetLastError());

    update_squared_R(matrix.a_jacobi_operator, matrix.inverse_D);
}
