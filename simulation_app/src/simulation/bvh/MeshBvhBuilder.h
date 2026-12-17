#pragma once

#include "asset/AssetDataTypes.h"
#include "simulation/bvh/Bvh.h"

#include <cstdint>
#include <variant>
#include <vector>

#include <glm/glm.hpp>

class MeshBvhBuilder final
{
public:
    MeshBvhBuilder(const CharacterMotion& motion, const std::vector<std::uint8_t>& triangle_part_labels);
    explicit MeshBvhBuilder(const GarmentMesh& mesh);

    TriangleBvh build_triangle_bvh();
    EdgeBvh build_edge_bvh();

private:
    struct BvhPrimitive final
    {
        std::uint32_t element_index = 0;
        glm::vec3 center{};
        glm::vec3 min_bounds{};
        glm::vec3 max_bounds{};
        std::uint8_t part_label = 0;
    };

    struct LabeledEdge final
    {
        EdgeVertexIndices edge;
        std::uint8_t part_label = 0;
    };

    // BVH construction
    void reset_build();
    void build_bvh();
    void build_node(std::uint32_t node_index);
    std::uint32_t update_node_bounds(BvhNode& node) const;
    std::size_t partition_primitives(const BvhNode& node, std::uint32_t part_label_mask);
    std::uint32_t choose_left_part_labels(const BvhNode& node, std::uint32_t part_label_mask) const;
    std::size_t partition_primitives_by_part_labels(const BvhNode& node, std::uint32_t left_part_label_mask);
    std::size_t partition_primitives_by_axis(const BvhNode& node);

    // Primitive construction
    void make_triangle_primitives();
    void make_edge_primitives(const std::vector<LabeledEdge>& edges);
    glm::vec3 vertex_position(std::uint32_t vertex_index) const;

    // Part label assignment
    std::vector<LabeledEdge> make_labeled_edges() const;

    // Source data
    const std::vector<TriangleVertexIndices>& source_triangle_vertex_indices_;
    std::variant<const glm::vec3*, const glm::vec4*> source_vertex_positions_;
    std::vector<std::uint32_t> collision_triangle_indices_;
    std::vector<std::uint32_t> excluded_triangle_indices_;
    std::vector<std::uint8_t> triangle_part_labels_;

    // Build state
    std::vector<BvhPrimitive> primitives_;
    Bvh bvh_;
};
