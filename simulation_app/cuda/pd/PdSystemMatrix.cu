#include "gpu/pd/ConstraintTypes.h"
#include "gpu/pd/PdGpuState.h"
#include "pd/PdSystemMatrix.h"
#include "utils/CudaUtils.h"

#include <cstdint>

#include <cub/block/block_reduce.cuh>
#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/reduce.h>
#include <thrust/sort.h>

struct MatrixIndex
{
    std::uint32_t row;
    std::uint32_t column;

    __host__ __device__ bool operator<(const MatrixIndex& other) const
    {
        return row < other.row || (row == other.row && column < other.column);
    }

    __host__ __device__ bool operator==(const MatrixIndex& other) const
    {
        return row == other.row && column == other.column;
    }
};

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
__global__ void write_constraint_entries_kernel(MatrixIndex* indices,
                                                double* values,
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
                indices[offset] = {constraint.vertex_indices[column_a], constraint.vertex_indices[column_b]};
                values[offset] = -value;
                ++offset;
            }
        }
    }
}

__global__ void build_csr_matrix_kernel(PdSystemMatrix matrix,
                                        const MatrixIndex* indices,
                                        const double* values,
                                        std::uint32_t entry_count,
                                        std::uint32_t vertex_count)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index > entry_count) {
        return;
    }

    if (index < entry_count) {
        matrix.col_indices_ptr[index] = indices[index].column;
        matrix.values_ptr[index] = values[index];
    }

    const std::uint32_t first_row = index == 0 ? 0 : indices[index - 1].row + 1;
    const std::uint32_t last_row = index == entry_count ? vertex_count : indices[index].row;
    for (std::uint32_t row = first_row; row <= last_row; ++row) {
        matrix.row_offsets_ptr[row] = index;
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

void initialize_pd_system(PdGpuState& state)
{
    const std::uint32_t vertex_count = state.cloth_gpu_state().vertex_count();
    PdSystemMatrix& matrix = state.system_matrix_;

    // 1. mass로 diagonal matrix 초기화
    initialize_diagonal_kernel<<<block_count(vertex_count, block_size), block_size>>>(
        matrix.base_D,
        vertex_count,
        state.cloth_gpu_state().mass_buffer(),
        state.inv_dt_squared_);
    CUDA_CHECK(cudaGetLastError());

    // 2. 각 constraint에 대해 system matrix 값 계산
    std::uint32_t index_count = 0;
    state.constraints().execute_each(
        [&](const auto& constraints) { index_count += constraints.off_diagonal_entry_count(); });

    thrust::device_vector<MatrixIndex> matrix_indices(index_count, thrust::no_init);
    thrust::device_vector<double> matrix_values(index_count, thrust::no_init);

    std::uint32_t offset = 0;
    state.constraints().execute_each([&](const auto& constraints) {
        write_constraint_entries_kernel<<<block_count(constraints.count, block_size), block_size>>>(
            matrix_indices.data().get() + offset,
            matrix_values.data().get() + offset,
            matrix.base_D,
            constraints.buffer,
            constraints.count);
        CUDA_CHECK(cudaGetLastError());

        offset += constraints.off_diagonal_entry_count();
    });

    // 3. off-diagonal matrix (row, col) index 기준으로 정렬
    thrust::sort_by_key(matrix_indices.begin(), matrix_indices.end(), matrix_values.begin());

    // 4. off-diagonal matrix에서 동일한 (row, col) element를 합쳐서 중복 제거
    thrust::device_vector<MatrixIndex> unique_indices(index_count, thrust::no_init);
    thrust::device_vector<double> summed_values(index_count, thrust::no_init);

    const auto result_end = thrust::reduce_by_key(matrix_indices.begin(),
                                                  matrix_indices.end(),
                                                  matrix_values.begin(),
                                                  unique_indices.begin(),
                                                  summed_values.begin());
    index_count = static_cast<std::uint32_t>(result_end.first - unique_indices.begin());

    // 5. 구한 System matrix 내부의 index와 value 값을 CSR matrix로 변환
    CUDA_CHECK(cudaMalloc(&matrix.row_offsets_ptr, sizeof(std::int32_t) * (vertex_count + 1)));
    CUDA_CHECK(cudaMalloc(&matrix.col_indices_ptr, sizeof(std::int32_t) * index_count));
    CUDA_CHECK(cudaMalloc(&matrix.values_ptr, sizeof(double) * index_count));

    build_csr_matrix_kernel<<<block_count(index_count + 1, block_size), block_size>>>(matrix,
                                                                                      unique_indices.data().get(),
                                                                                      summed_values.data().get(),
                                                                                      index_count,
                                                                                      vertex_count);
    CUDA_CHECK(cudaGetLastError());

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
}
