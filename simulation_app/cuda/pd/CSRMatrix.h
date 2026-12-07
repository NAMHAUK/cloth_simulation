#pragma once

#include <cstdint>

#include <cuda/std/span>
#include <cuda_runtime_api.h>

struct CSRMatrix
{
    struct Element
    {
        std::uint32_t row;
        std::uint32_t column;
        double value;

        __host__ __device__ bool operator<(const Element& other) const
        {
            return row < other.row || (row == other.row && column < other.column);
        }
    };

    cuda::std::span<Element> elements;

    __device__ cuda::std::span<Element> operator[](std::uint32_t row_index)
    {
        const auto begin = row_offsets[row_index];
        return elements.subspan(begin, row_offsets[row_index + 1] - begin);
    }

    __device__ cuda::std::span<const Element> operator[](std::uint32_t row_index) const
    {
        const auto begin = row_offsets[row_index];
        return elements.subspan(begin, row_offsets[row_index + 1] - begin);
    }

    template <typename T>
    __device__ T multiply_row(std::uint32_t row_index, const T* x) const
    {
        T sum(0.0);
        for (const auto& element : (*this)[row_index]) {
            sum += element.value * x[element.column];
        }
        return sum;
    }

    void build(const Element* sorted_elements, std::uint32_t input_element_count, std::uint32_t row_count);
    void release_buffers();

private:
    std::uint32_t* row_offsets = nullptr;
};
