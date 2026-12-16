#pragma once

#include "utils/CudaUtils.h"

#include <cstdint>

#include <cuda_runtime.h>

struct CollisionCandidates final
{
    struct Buffers final
    {
        void resize(std::uint32_t new_capacity)
        {
            uint2* new_pairs = nullptr;
            CUDA_CHECK(cudaMalloc(&new_pairs, sizeof(uint2) * new_capacity));
            CUDA_CHECK(cudaFree(pairs));

            pairs = new_pairs;
            capacity = new_capacity;
        }

        uint2* pairs = nullptr;
        std::uint32_t* count = nullptr;
        std::uint32_t capacity = 0;
    };

    explicit CollisionCandidates(std::uint32_t initial_capacity)
    {
        vertex_triangle.resize(initial_capacity);
        CUDA_CHECK(cudaMalloc(&vertex_triangle.count, sizeof(std::uint32_t)));
        CUDA_CHECK(cudaMemsetAsync(vertex_triangle.count, 0, sizeof(std::uint32_t)));
    }

    CollisionCandidates(const CollisionCandidates&) = delete;
    CollisionCandidates& operator=(const CollisionCandidates&) = delete;

    ~CollisionCandidates()
    {
        cudaFree(vertex_triangle.pairs);
        cudaFree(vertex_triangle.count);
    }

    Buffers vertex_triangle;
    std::uint32_t vertex_triangle_count = 0;
};
