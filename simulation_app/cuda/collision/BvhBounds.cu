#include "collision/BvhBounds.h"
#include "gpu/pd/PdCharacterGpuState.h"
#include "simulation/bvh/Bvh.h"
#include "utils/CudaUtils.h"

#include <cfloat>
#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>
#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/type_ptr.hpp>

namespace {
constexpr std::uint32_t block_size = 128;

__device__ Aabb compute_bounds(const float4* positions, const TriangleVertexIndices& indices)
{
    const glm::vec3 a = glm::make_vec3(&positions[indices.a].x);
    const glm::vec3 b = glm::make_vec3(&positions[indices.b].x);
    const glm::vec3 c = glm::make_vec3(&positions[indices.c].x);

    const glm::vec3 lower = glm::min(a, glm::min(b, c));
    const glm::vec3 upper = glm::max(a, glm::max(b, c));
    return {glm::vec4(lower, 0.0f), glm::vec4(upper, 0.0f)};
}

__device__ Aabb compute_bounds(const float4* positions, const EdgeVertexIndices& edge)
{
    const glm::vec3 a = glm::make_vec3(&positions[edge.vertex_a].x);
    const glm::vec3 b = glm::make_vec3(&positions[edge.vertex_b].x);
    return {glm::vec4(glm::min(a, b), 0.0f), glm::vec4(glm::max(a, b), 0.0f)};
}

template <typename VertexIndices>
__global__ void update_bvh_bounds_kernel(BvhNode* nodes,
                                         const VertexIndices* vertex_indices,
                                         Aabb* primitive_bounds,
                                         const float4* prev_positions,
                                         const float4* cur_positions,
                                         std::uint32_t first_node_index,
                                         std::uint32_t node_count)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= node_count) {
        return;
    }

    BvhNode& node = nodes[first_node_index + index];
    const bool is_leaf = node.element_count > 0;
    if (is_leaf) {
        node.bounds = {glm::vec4(glm::vec3(FLT_MAX), 0.0f), glm::vec4(glm::vec3(-FLT_MAX), 0.0f)};

        for (std::uint32_t i = 0; i < node.element_count; ++i) {
            const std::uint32_t primitive_index = node.first_element_index + i;
            const VertexIndices indices = vertex_indices[primitive_index];

            const Aabb prev_bounds = compute_bounds(prev_positions, indices);
            const Aabb cur_bounds = compute_bounds(cur_positions, indices);
            Aabb& element_bounds = primitive_bounds[primitive_index];
            element_bounds.min_bounds = glm::min(prev_bounds.min_bounds, cur_bounds.min_bounds);
            element_bounds.max_bounds = glm::max(prev_bounds.max_bounds, cur_bounds.max_bounds);

            node.bounds.min_bounds = glm::min(node.bounds.min_bounds, element_bounds.min_bounds);
            node.bounds.max_bounds = glm::max(node.bounds.max_bounds, element_bounds.max_bounds);
        }
    } else {
        const Aabb& left_bounds = nodes[node.left_child_index].bounds;
        const Aabb& right_bounds = nodes[node.right_child_index].bounds;
        node.bounds.min_bounds = glm::min(left_bounds.min_bounds, right_bounds.min_bounds);
        node.bounds.max_bounds = glm::max(left_bounds.max_bounds, right_bounds.max_bounds);
    }
}

template <typename BvhBuffers, typename VertexIndices>
void update_bvh_bounds(const BvhBuffers& bvh,
                       const VertexIndices* vertex_indices,
                       Aabb* primitive_bounds,
                       const float4* prev_positions,
                       const float4* cur_positions)
{
    const int level_count = static_cast<int>(bvh.level_offsets.size()) - 1;
    for (int level = level_count - 1; level >= 0; --level) {
        const std::uint32_t first_node_index = bvh.level_offsets[level];
        const std::uint32_t node_count = bvh.level_offsets[level + 1] - first_node_index;

        update_bvh_bounds_kernel<<<block_count(node_count, block_size), block_size>>>(bvh.nodes,
                                                                                      vertex_indices,
                                                                                      primitive_bounds,
                                                                                      prev_positions,
                                                                                      cur_positions,
                                                                                      first_node_index,
                                                                                      node_count);
        CUDA_CHECK(cudaGetLastError());
    }
}
}

void update_triangle_bvh_bounds(const TriangleBvhBuffers& bvh,
                                const float4* prev_positions,
                                const float4* cur_positions)
{
    update_bvh_bounds(bvh, bvh.triangle_vertex_indices, bvh.triangle_bounds, prev_positions, cur_positions);
}

void update_edge_bvh_bounds(const EdgeBvhBuffers& bvh, const float4* prev_positions, const float4* cur_positions)
{
    update_bvh_bounds(bvh, bvh.edge_vertex_indices, bvh.edge_bounds, prev_positions, cur_positions);
}
