#include "pd/AJacobi.h"
#include "utils/CudaUtils.h"

#include <thrust/binary_search.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

namespace {
constexpr std::uint32_t block_size = 256;

__global__ void count_products_kernel(CSRMatrix B, std::uint32_t row_count, std::uint32_t* product_row_offsets)
{
    const auto row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < row_count) {
        std::uint32_t count = 0;
        for (const auto& B_ik : B[row]) {
            count += static_cast<std::uint32_t>(B[B_ik.column].size());
        }
        product_row_offsets[row + 1] = count;
    }
}

__global__ void write_squared_R_elements_kernel(CSRMatrix B,
                                                std::uint32_t row_count,
                                                const std::uint32_t* product_row_offsets,
                                                CSRMatrix::Element* elements,
                                                AProduct* products)
{
    const auto row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < row_count) {
        auto index = product_row_offsets[row];

        for (const auto& B_ik : B[row]) {
            for (const auto& B_kj : B[B_ik.column]) {
                elements[index] = {row, B_kj.column, 0.0};
                products[index] = {B_ik.column, B_ik.value * B_kj.value};
                ++index;
            }
        }
    }
}

__global__ void update_squared_R_kernel(AJacobiOperator matrix, const double* inverse_diagonal)
{
    const auto index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= matrix.squared_R.elements.size()) {
        return;
    }

    const auto product_begin = matrix.product_offsets[index];
    const auto product_end = matrix.product_offsets[index + 1];

    // R²[i,j] = D⁻¹[i,i] · Σₖ (B[i,k] · B[k,j] · D⁻¹[k,k])
    double sum = 0.0;
    for (auto p = product_begin; p < product_end; ++p) {
        const auto& product = matrix.products[p];
        sum += product.value * inverse_diagonal[product.k];
    }

    auto& element = matrix.squared_R.elements[index];
    element.value = inverse_diagonal[element.row] * sum;
}
}

void build_squared_R(AJacobiOperator& matrix, CSRMatrix B, std::uint32_t row_count)
{
    const auto blocks = block_count(row_count, block_size);
    
    // row product 개수 계산
    thrust::device_vector<std::uint32_t> product_row_offsets(row_count + 1, 0u);
    count_products_kernel<<<blocks, block_size>>>(B, row_count, product_row_offsets.data().get());
    CUDA_CHECK(cudaGetLastError());
    thrust::inclusive_scan(product_row_offsets.begin(), product_row_offsets.end(), product_row_offsets.begin());

    // R²의 element와 product를 계산
    const std::uint32_t product_count = product_row_offsets.back();
    CUDA_CHECK(cudaMalloc(&matrix.products, sizeof(AProduct) * product_count));
    thrust::device_vector<CSRMatrix::Element> elements(product_count, thrust::no_init);
    write_squared_R_elements_kernel<<<blocks, block_size>>>(B,
                                                            row_count,
                                                            product_row_offsets.data().get(),
                                                            elements.data().get(),
                                                            matrix.products);
    CUDA_CHECK(cudaGetLastError());

    // R² element와 product (i,j)로 정렬 -> CSR Matrix로 생성
    thrust::sort_by_key(elements.begin(), elements.end(), thrust::device_pointer_cast(matrix.products));
    matrix.squared_R.build(elements.data().get(), product_count, row_count);
    
    // R² 각 element 내부 product 구간 계산
    CUDA_CHECK(cudaMalloc(&matrix.product_offsets, sizeof(std::uint32_t) * (matrix.squared_R.elements.size() + 1)));
    const auto offsets = thrust::device_pointer_cast(matrix.product_offsets);
    thrust::lower_bound(thrust::device,
                        elements.begin(),
                        elements.end(),
                        matrix.squared_R.elements.begin(),
                        matrix.squared_R.elements.end(),
                        offsets);
    offsets[matrix.squared_R.elements.size()] = product_count;
}

void update_squared_R(AJacobiOperator matrix, const double* inverse_diagonal)
{
    const auto blocks = block_count(static_cast<std::uint32_t>(matrix.squared_R.elements.size()), block_size);
    update_squared_R_kernel<<<blocks, block_size>>>(matrix, inverse_diagonal);
    CUDA_CHECK(cudaGetLastError());
}

void AJacobiOperator::release_buffers()
{
    squared_R.release_buffers();
    CUDA_CHECK(cudaFree(products));
    CUDA_CHECK(cudaFree(product_offsets));
    *this = {};
}
