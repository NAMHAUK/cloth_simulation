#include "pd/CSRMatrix.h"
#include "utils/CudaUtils.h"

#include <thrust/device_free.h>
#include <thrust/device_malloc.h>
#include <thrust/execution_policy.h>
#include <thrust/scan.h>

namespace {
constexpr std::uint32_t block_size = 256;

__global__ void count_row_elements_kernel(const CSRMatrix::Element* input_elements,
                                          std::uint32_t element_count,
                                          std::uint32_t* row_offsets)
{
    const auto index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < element_count && (index == 0 || input_elements[index - 1] < input_elements[index])) {
        atomicAdd(&row_offsets[input_elements[index].row + 1], 1u);
    }
}

__global__ void build_csr_matrix_kernel(const std::uint32_t* row_offsets,
                                        CSRMatrix::Element* elements,
                                        const CSRMatrix::Element* input_elements,
                                        std::uint32_t element_count)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= element_count) {
        return;
    }

    // 같은 row는 한 번만 처리
    const auto row_index = input_elements[index].row;
    if (index > 0 && input_elements[index - 1].row == row_index) {
        return;
    }

    // 같은 row에서 column이 같은 element는 value를 합침
    auto input_index = index;
    auto output_index = row_offsets[row_index];

    while (input_index < element_count && input_elements[input_index].row == row_index) {
        const auto& element = input_elements[input_index];

        if (input_index > index && elements[output_index - 1].column == element.column) {
            elements[output_index - 1].value += element.value;
        } else {
            elements[output_index++] = element;
        }
        ++input_index;
    }
}
}

void CSRMatrix::build(const Element* sorted_elements, std::uint32_t input_element_count, std::uint32_t row_count)
{
    CUDA_CHECK(cudaMalloc(&row_offsets, sizeof(std::uint32_t) * (row_count + 1)));
    CUDA_CHECK(cudaMemsetAsync(row_offsets, 0, sizeof(std::uint32_t) * (row_count + 1)));

    const auto blocks = block_count(input_element_count, block_size);
    count_row_elements_kernel<<<blocks, block_size>>>(sorted_elements, input_element_count, row_offsets);
    CUDA_CHECK(cudaGetLastError());
    thrust::inclusive_scan(thrust::device, row_offsets, row_offsets + row_count + 1, row_offsets);

    const auto element_count = read_gpu_scalar(row_offsets + row_count);
    elements = {thrust::device_malloc<Element>(element_count).get(), element_count};
    build_csr_matrix_kernel<<<blocks, block_size>>>(row_offsets, elements.data(), sorted_elements, input_element_count);
    CUDA_CHECK(cudaGetLastError());
}

void CSRMatrix::release_buffers()
{
    CUDA_CHECK(cudaFree(row_offsets));
    thrust::device_free(thrust::device_pointer_cast(elements.data()));

    *this = {};
}
