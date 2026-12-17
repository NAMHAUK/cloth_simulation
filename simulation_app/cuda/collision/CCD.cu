#include "asset/AssetDataTypes.h"
#include "collision/CCD.h"
#include "collision/CollisionCandidates.h"
#include "collision/TOI.cuh"
#include "utils/CudaUtils.h"

#include <cuda/atomic>
#include <cuda_runtime.h>
#include <glm/vec3.hpp>
#include <thrust/device_vector.h>

namespace {
constexpr std::uint32_t block_size = 128;

__device__ glm::dvec3 position(float4 p)
{
    return glm::dvec3(p.x, p.y, p.z);
}

__global__ void vertex_triangle_ccd_kernel(const uint2* candidates,
                                           std::uint32_t candidate_count,
                                           const float4* cloth_positions_t0,
                                           const float4* cloth_positions_t1,
                                           const float4* body_positions_t0,
                                           const float4* body_positions_t1,
                                           const TriangleVertexIndices* triangle_vertex_indices,
                                           double* toi,
                                           bool is_body_fixed)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= candidate_count) {
        return;
    }

    const uint2 pair = candidates[index];
    const TriangleVertexIndices vertices = triangle_vertex_indices[pair.y];

    const glm::dvec3 a_t0 = position(body_positions_t0[vertices.a]);
    const glm::dvec3 b_t0 = position(body_positions_t0[vertices.b]);
    const glm::dvec3 c_t0 = position(body_positions_t0[vertices.c]);

    const double candidate_toi = find_vertex_triangle_toi(
        position(cloth_positions_t0[pair.x]),
        a_t0,
        b_t0,
        c_t0,
        position(cloth_positions_t1[pair.x]),
        is_body_fixed ? a_t0 : position(body_positions_t1[vertices.a]),
        is_body_fixed ? b_t0 : position(body_positions_t1[vertices.b]),
        is_body_fixed ? c_t0 : position(body_positions_t1[vertices.c]),
        is_body_fixed);

    if (candidate_toi < 1.0) {
        cuda::atomic_ref<double, cuda::thread_scope_device>(*toi).fetch_min(candidate_toi, cuda::memory_order_relaxed);
    }
}

__global__ void edge_edge_ccd_kernel(const uint2* candidates,
                                     std::uint32_t candidate_count,
                                     const float4* cloth_positions_t0,
                                     const float4* cloth_positions_t1,
                                     const float4* body_positions_t0,
                                     const float4* body_positions_t1,
                                     const EdgeVertexIndices* cloth_edges,
                                     const EdgeVertexIndices* body_edges,
                                     double* toi,
                                     bool is_body_fixed)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= candidate_count) {
        return;
    }

    const uint2 pair = candidates[index];
    const EdgeVertexIndices cloth_edge = cloth_edges[pair.x];
    const EdgeVertexIndices body_edge = body_edges[pair.y];

    const glm::dvec3 eb0_t0 = position(body_positions_t0[body_edge.vertex_a]);
    const glm::dvec3 eb1_t0 = position(body_positions_t0[body_edge.vertex_b]);

    const double candidate_toi = find_edge_edge_toi(
        position(cloth_positions_t0[cloth_edge.vertex_a]),
        position(cloth_positions_t0[cloth_edge.vertex_b]),
        eb0_t0,
        eb1_t0,
        position(cloth_positions_t1[cloth_edge.vertex_a]),
        position(cloth_positions_t1[cloth_edge.vertex_b]),
        is_body_fixed ? eb0_t0 : position(body_positions_t1[body_edge.vertex_a]),
        is_body_fixed ? eb1_t0 : position(body_positions_t1[body_edge.vertex_b]));

    if (candidate_toi < 1.0) {
        cuda::atomic_ref<double, cuda::thread_scope_device>(*toi).fetch_min(candidate_toi, cuda::memory_order_relaxed);
    }
}
}

double ccd(const CollisionCandidates& candidates,
           const float4* cloth_positions_t0,
           const float4* cloth_positions_t1,
           const float4* body_positions_t0,
           const float4* body_positions_t1,
           const TriangleVertexIndices* triangle_indices,
           const EdgeVertexIndices* cloth_edges,
           const EdgeVertexIndices* body_edges)
{
    if (candidates.vertex_triangle.count == 0 && candidates.edge_edge.count == 0) {
        return 1.0;
    }

    const bool is_body_fixed = body_positions_t0 == body_positions_t1;
    thrust::device_vector<double> toi(1, 1.0);

    if (candidates.vertex_triangle.count > 0) {
        const auto blocks = block_count(candidates.vertex_triangle.count, block_size);
        vertex_triangle_ccd_kernel<<<blocks, block_size, 0, candidates.vertex_triangle.stream>>>(
            candidates.vertex_triangle.pairs,
            candidates.vertex_triangle.count,
            cloth_positions_t0,
            cloth_positions_t1,
            body_positions_t0,
            body_positions_t1,
            triangle_indices,
            toi.data().get(),
            is_body_fixed);
        CUDA_CHECK(cudaGetLastError());
    }

    if (candidates.edge_edge.count > 0) {
        const auto blocks = block_count(candidates.edge_edge.count, block_size);
        edge_edge_ccd_kernel<<<blocks, block_size, 0, candidates.edge_edge.stream>>>(candidates.edge_edge.pairs,
                                                                                     candidates.edge_edge.count,
                                                                                     cloth_positions_t0,
                                                                                     cloth_positions_t1,
                                                                                     body_positions_t0,
                                                                                     body_positions_t1,
                                                                                     cloth_edges,
                                                                                     body_edges,
                                                                                     toi.data().get(),
                                                                                     is_body_fixed);
        CUDA_CHECK(cudaGetLastError());
    }

    return read_gpu_scalar(toi.data().get());
}
