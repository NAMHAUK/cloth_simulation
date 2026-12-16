#include "collision/CollisionCandidates.h"
#include "gpu/pd/PdGpuState.h"
#include "simulation/bvh/Bvh.h"
#include "utils/CudaUtils.h"

#include <cstdint>

#include <cuda_runtime.h>
#include <glm/common.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/vector_relational.hpp>

namespace {
constexpr std::uint32_t block_size = 128;
constexpr std::uint32_t max_bvh_stack_depth = 32;

__device__ Aabb swept_vertex_bounds(const float4* previous_positions,
                                    const float4* positions,
                                    std::uint32_t vertex_index)
{
    const glm::vec3 previous = glm::make_vec3(&previous_positions[vertex_index].x);
    const glm::vec3 current = glm::make_vec3(&positions[vertex_index].x);
    return {glm::vec4(glm::min(previous, current), 0.0f), glm::vec4(glm::max(previous, current), 0.0f)};
}

__device__ Aabb swept_edge_bounds(const float4* previous_positions,
                                  const float4* positions,
                                  const EdgeVertexIndices& edge)
{
    const Aabb a = swept_vertex_bounds(previous_positions, positions, edge.vertex_a);
    const Aabb b = swept_vertex_bounds(previous_positions, positions, edge.vertex_b);
    return {glm::min(a.min_bounds, b.min_bounds), glm::max(a.max_bounds, b.max_bounds)};
}

__device__ bool overlaps_aabb(const Aabb& left, const Aabb& right)
{
    return glm::all(glm::lessThanEqual(glm::vec3(left.min_bounds), glm::vec3(right.max_bounds))) &&
           glm::all(glm::greaterThanEqual(glm::vec3(left.max_bounds), glm::vec3(right.min_bounds)));
}

__global__ void detect_body_collision_candidates_kernel(const float4* positions,
                                                        const float4* previous_positions,
                                                        std::uint32_t cloth_element_count,
                                                        const EdgeVertexIndices* cloth_edges,
                                                        const BvhNode* nodes,
                                                        const Aabb* body_element_bounds,
                                                        uint2* pairs,
                                                        std::uint32_t* count,
                                                        std::uint32_t capacity)
{
    const std::uint32_t cloth_element_index = blockIdx.x * blockDim.x + threadIdx.x;
    if (cloth_element_index >= cloth_element_count) {
        return;
    }

    Aabb bounds;
    if (cloth_edges) {
        bounds = swept_edge_bounds(previous_positions, positions, cloth_edges[cloth_element_index]);
    } else {
        bounds = swept_vertex_bounds(previous_positions, positions, cloth_element_index);
    }

    std::uint32_t node_index_stack[max_bvh_stack_depth];
    node_index_stack[0] = 0;
    std::uint32_t stack_count = 1;

    while (stack_count > 0) {
        const BvhNode& node = nodes[node_index_stack[--stack_count]];
        if (!overlaps_aabb(bounds, node.bounds)) {
            continue;
        }

        // internal node
        if (node.element_count == 0) {
            node_index_stack[stack_count++] = node.left_child_index;
            node_index_stack[stack_count++] = node.right_child_index;
            continue;
        }

        // leaf node
        for (std::uint32_t i = 0; i < node.element_count; ++i) {
            const std::uint32_t body_element_index = node.first_element_index + i;
            if (!overlaps_aabb(bounds, body_element_bounds[body_element_index])) {
                continue;
            }

            const std::uint32_t candidate_index = atomicAdd(count, 1u);
            if (candidate_index < capacity) {
                pairs[candidate_index] = make_uint2(cloth_element_index, body_element_index);
            }
        }
    }
}
}

void CollisionCandidateBuffer::detect(const float4* previous_positions,
                                      const float4* positions,
                                      const PdClothGpuState& cloth,
                                      const EdgeBvhBuffers& bvh) const
{
    CUDA_CHECK(cudaMemsetAsync(count_buffer, 0, sizeof(*count_buffer)));

    const auto edge_count = cloth.edge_count();
    detect_body_collision_candidates_kernel<<<block_count(edge_count, block_size), block_size>>>(
        positions,
        previous_positions,
        edge_count,
        cloth.edge_vertex_indices(),
        bvh.nodes,
        bvh.edge_bounds,
        pairs,
        count_buffer,
        capacity);
    CUDA_CHECK(cudaGetLastError());
}

void CollisionCandidateBuffer::detect(const float4* previous_positions,
                                      const float4* positions,
                                      const PdClothGpuState& cloth,
                                      const TriangleBvhBuffers& bvh) const
{
    CUDA_CHECK(cudaMemsetAsync(count_buffer, 0, sizeof(*count_buffer)));

    const auto vertex_count = cloth.vertex_count();
    detect_body_collision_candidates_kernel<<<block_count(vertex_count, block_size), block_size>>>(positions,
                                                                                                   previous_positions,
                                                                                                   vertex_count,
                                                                                                   nullptr,
                                                                                                   bvh.nodes,
                                                                                                   bvh.triangle_bounds,
                                                                                                   pairs,
                                                                                                   count_buffer,
                                                                                                   capacity);
    CUDA_CHECK(cudaGetLastError());
}

void collision_culling(const float4* previous_positions, const float4* positions, PdGpuState& state)
{
    auto& edge_edge = state.body_collision_candidates()->edge_edge;
    auto& vertex_triangle = state.body_collision_candidates()->vertex_triangle;

    const auto& cloth = state.cloth_gpu_state();
    const auto& character = state.character_gpu_state();

    // Detect collision candidates
    edge_edge.detect(previous_positions, positions, cloth, character.edge_bvh());
    edge_edge.read_count();

    vertex_triangle.detect(previous_positions, positions, cloth, character.triangle_bvh());
    vertex_triangle.read_count();

    // overflow -> resize
    if (edge_edge.overflow()) {
        edge_edge.resize();
        edge_edge.detect(previous_positions, positions, cloth, character.edge_bvh());
    }

    if (vertex_triangle.overflow()) {
        vertex_triangle.resize();
        vertex_triangle.detect(previous_positions, positions, cloth, character.triangle_bvh());
    }
}
