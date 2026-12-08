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

    template <typename T, typename Group>
    __device__ T multiply_row(std::uint32_t row_index, const T* x, const Group& group) const
    {
        const auto entries = (*this)[row_index];
        T sum(0.0);
        for (unsigned i = group.thread_rank(); i < entries.size(); i += group.size()) {
            const auto& element = entries[i];
            sum += element.value * x[element.column];
        }

        for (unsigned offset = group.size() / 2; offset > 0; offset /= 2) {
            sum += group.shfl_down(sum, offset);
        }
        return sum;
    }

    void build(const Element* sorted_elements, std::uint32_t input_element_count, std::uint32_t row_count);
    void release_buffers();

private:
    std::uint32_t* row_offsets = nullptr;
};
