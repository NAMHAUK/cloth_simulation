#include "asset/AssetDataTypes.h"
#include "collision/CollisionCandidates.h"
#include "collision/CollisionDetection.h"
#include "constraints/BodyCollisionConstraints.h"
#include "gpu/pd/PdGpuState.h"
#include "utils/CudaUtils.h"

#include <cfloat>
#include <cstdint>

#include <cuda_runtime.h>
#include <glm/common.hpp>
#include <glm/geometric.hpp>
#include <glm/gtc/type_ptr.hpp>
#include <glm/vector_relational.hpp>

namespace {
constexpr std::uint32_t block_size = 128;
constexpr float body_collision_weight = 1000.0f;

__device__ glm::vec3 compute_barycentric(const glm::vec3& point, const glm::vec3* triangle)
{
    const glm::vec3 ab = triangle[1] - triangle[0];
    const glm::vec3 ac = triangle[2] - triangle[0];
    const glm::vec3 ap = point - triangle[0];
    const float d00 = glm::dot(ab, ab);
    const float d01 = glm::dot(ab, ac);
    const float d11 = glm::dot(ac, ac);
    const float d20 = glm::dot(ap, ab);
    const float d21 = glm::dot(ap, ac);
    const float denominator = d00 * d11 - d01 * d01;

    glm::vec3 barycentric;
    barycentric.y = (d11 * d20 - d01 * d21) / denominator;
    barycentric.z = (d00 * d21 - d01 * d20) / denominator;
    barycentric.x = 1.0f - barycentric.y - barycentric.z;
    return barycentric;
}

__device__ float find_thickness_contact_time(const glm::vec3& offset, const glm::vec3& displacement, float thickness)
{
    const float c = glm::dot(offset, offset) - thickness * thickness;
    if (c <= 0.0f) {
        return 0.0f;
    }

    const float a = glm::dot(displacement, displacement);
    const float b = glm::dot(offset, displacement);
    const float discriminant = b * b - a * c;
    if (a <= 0.0f || b >= 0.0f || discriminant < 0.0f) {
        return FLT_MAX;
    }

    const float time = c / (sqrtf(discriminant) - b);
    return time <= 1.0f ? time : FLT_MAX;
}

__global__ void detect_body_contacts_kernel(const float4* positions,
                                            const float4* previous_positions,
                                            const float4* body_positions,
                                            const TriangleVertexIndices* triangle_indices,
                                            const uint2* candidates,
                                            std::uint32_t candidate_count,
                                            BodyCollisionConstraint* constraints,
                                            std::uint32_t* constraint_count)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= candidate_count) {
        return;
    }

    const uint2 pair = candidates[index];
    const TriangleVertexIndices indices = triangle_indices[pair.y];
    const glm::vec3 triangle[]{glm::make_vec3(&body_positions[indices.a].x),
                               glm::make_vec3(&body_positions[indices.b].x),
                               glm::make_vec3(&body_positions[indices.c].x)};
    glm::vec3 normal = glm::cross(triangle[1] - triangle[0], triangle[2] - triangle[0]);
    normal *= rsqrtf(glm::dot(normal, normal));

    const glm::vec3 position = glm::make_vec3(&positions[pair.x].x);
    const glm::vec3 previous_position = glm::make_vec3(&previous_positions[pair.x].x);
    const float distance = glm::dot(position - triangle[0], normal);
    const float previous_distance = glm::dot(previous_position - triangle[0], normal);
    if (distance >= body_collision_thickness || fmaxf(previous_distance, distance) < -body_collision_thickness) {
        return;
    }

    const glm::vec3 displacement = position - previous_position;
    const float entry_distance = glm::clamp(previous_distance, -body_collision_thickness, body_collision_thickness);
    float entry_time = 0.0f;
    if (fabsf(previous_distance) > body_collision_thickness) {
        entry_time = (entry_distance - previous_distance) / (distance - previous_distance);
    }

    const glm::vec3 projected_position = previous_position + displacement * entry_time - normal * entry_distance;
    const glm::vec3 barycentric = compute_barycentric(projected_position, triangle);
    bool has_contact = glm::all(glm::greaterThanEqual(barycentric, glm::vec3(0.0f)));
    for (int start = 0; start < 3 && !has_contact; ++start) {
        if (barycentric[(start + 2) % 3] >= 0.0f) {
            continue;
        }

        const glm::vec3 edge = triangle[(start + 1) % 3] - triangle[start];
        const glm::vec3 offset = previous_position - triangle[start];
        const float edge_length_squared = glm::dot(edge, edge);
        const float initial_edge_fraction = glm::dot(offset, edge) / edge_length_squared;
        const float edge_fraction_delta = glm::dot(displacement, edge) / edge_length_squared;
        float time = find_thickness_contact_time(offset - edge * initial_edge_fraction,
                                                 displacement - edge * edge_fraction_delta,
                                                 body_collision_thickness);
        if (time == FLT_MAX) {
            continue;
        }

        const float edge_fraction = initial_edge_fraction + edge_fraction_delta * time;
        if (edge_fraction < 0.0f || edge_fraction > 1.0f) {
            const glm::vec3 endpoint = edge_fraction < 0.0f ? triangle[start] : triangle[(start + 1) % 3];
            time = find_thickness_contact_time(previous_position - endpoint, displacement, body_collision_thickness);
        }
        has_contact = time < FLT_MAX;
    }

    if (!has_contact && distance >= -body_collision_thickness) {
        const glm::vec3 current_barycentric = compute_barycentric(position - normal * distance, triangle);
        has_contact = glm::all(glm::greaterThanEqual(current_barycentric, glm::vec3(0.0f)));
    }

    if (has_contact) {
        BodyCollisionConstraint& constraint = constraints[atomicAdd(constraint_count, 1u)];
        constraint = BodyCollisionConstraint{};
        constraint.vertex_indices[0] = pair.x;
        constraint.contact_point = make_float3(triangle[0].x, triangle[0].y, triangle[0].z);
        constraint.normal = make_float3(normal.x, normal.y, normal.z);
        constraint.A[0][0] = 1.0f;
        constraint.B[0][0] = 1.0f;
        constraint.weight = body_collision_weight;
        constraint.rhs_matrix[0][0] = body_collision_weight;
    }
}
}

void detect_body_collisions(const float4* positions, const float4* body_positions, PdGpuState& state)
{
    const float4* previous_positions = state.cloth_gpu_state().previous_position_buffer();
    collision_culling(previous_positions, positions, state);

    auto& constraints = state.constraints().get<ConstraintIndex::BodyCollision>();
    const auto& vertex_triangle = state.body_collision_candidates()->vertex_triangle;
    if (vertex_triangle.count == 0) {
        constraints.count = 0;
        return;
    }

    // Build body collision constraints
    constraints.reserve(vertex_triangle.count);
    auto* constraint_count = vertex_triangle.count_buffer;
    CUDA_CHECK(cudaMemsetAsync(constraint_count, 0, sizeof(*constraint_count)));

    detect_body_contacts_kernel<<<block_count(vertex_triangle.count, block_size), block_size>>>(
        positions,
        previous_positions,
        body_positions,
        state.character_gpu_state().triangle_bvh().triangle_vertex_indices,
        vertex_triangle.pairs,
        vertex_triangle.count,
        constraints.buffer,
        constraint_count);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(&constraints.count, constraint_count, sizeof(constraints.count), cudaMemcpyDeviceToHost));
    state.constraints().validate_constraint_count();
}
