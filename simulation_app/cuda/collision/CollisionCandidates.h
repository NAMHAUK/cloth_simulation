#pragma once

#include "utils/CudaUtils.h"

#include <cstdint>

#include <cuda_runtime.h>

class PdClothGpuState;
class PdGpuState;
struct EdgeBvhBuffers;
struct TriangleBvhBuffers;

struct CollisionCandidateBuffer final
{
    explicit CollisionCandidateBuffer(std::uint32_t initial_capacity)
    {
        resize(initial_capacity);
        CUDA_CHECK(cudaMalloc(&count_buffer, sizeof(std::uint32_t)));
        CUDA_CHECK(cudaStreamCreate(&stream));
    }

    CollisionCandidateBuffer(const CollisionCandidateBuffer&) = delete;
    CollisionCandidateBuffer& operator=(const CollisionCandidateBuffer&) = delete;

    ~CollisionCandidateBuffer()
    {
        cudaStreamDestroy(stream);
        cudaFree(pairs);
        cudaFree(count_buffer);
    }

    void detect(const float4* previous_positions,
                const float4* positions,
                const PdClothGpuState& cloth,
                const EdgeBvhBuffers& bvh) const;
    void detect(const float4* previous_positions,
                const float4* positions,
                const PdClothGpuState& cloth,
                const TriangleBvhBuffers& bvh) const;

    void read_count() { count = read_gpu_scalar(count_buffer); }
    bool overflow() const { return count > capacity; }
    void resize() { resize(count); }

    uint2* pairs = nullptr;
    std::uint32_t* count_buffer = nullptr;
    std::uint32_t count = 0;
    std::uint32_t capacity = 0;
    cudaStream_t stream = nullptr;

private:
    void resize(std::uint32_t new_capacity)
    {
        uint2* new_pairs = nullptr;
        CUDA_CHECK(cudaMalloc(&new_pairs, sizeof(uint2) * new_capacity));
        CUDA_CHECK(cudaFree(pairs));

        pairs = new_pairs;
        capacity = new_capacity;
    }
};

struct CollisionCandidates final
{
    explicit CollisionCandidates(std::uint32_t initial_capacity)
        : vertex_triangle(initial_capacity),
          edge_edge(initial_capacity)
    {}

    CollisionCandidateBuffer vertex_triangle;
    CollisionCandidateBuffer edge_edge;
};

void collision_culling(const float4* previous_positions, const float4* positions, PdGpuState& state);
