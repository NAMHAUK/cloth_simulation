#pragma once

#include "utils/CudaUtils.h"

#include <cstdint>
#include <initializer_list>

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
        for (Buffers* buffers : {&vertex_triangle, &edge_edge}) {
            buffers->resize(initial_capacity);
            CUDA_CHECK(cudaMalloc(&buffers->count, sizeof(std::uint32_t)));
            CUDA_CHECK(cudaMemsetAsync(buffers->count, 0, sizeof(std::uint32_t)));
        }
    }

    CollisionCandidates(const CollisionCandidates&) = delete;
    CollisionCandidates& operator=(const CollisionCandidates&) = delete;

    ~CollisionCandidates()
    {
        for (const Buffers* buffers : {&vertex_triangle, &edge_edge}) {
            cudaFree(buffers->pairs);
            cudaFree(buffers->count);
        }
    }

    Buffers vertex_triangle;
    Buffers edge_edge;
    std::uint32_t vertex_triangle_count = 0;
    std::uint32_t edge_edge_count = 0;
};
