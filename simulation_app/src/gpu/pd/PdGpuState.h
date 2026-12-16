#pragma once

#include "collision/CollisionCandidates.h"
#include "gpu/pd/PdCharacterGpuState.h"
#include "gpu/pd/PdClothGpuState.h"
#include "gpu/pd/PdConstraints.h"
#include "pd/PdGlobalSolve.h"
#include "pd/PdSystemMatrix.h"

#include <cstdint>
#include <optional>
#include <vector>

#include <vector_types.h>

class ClothGpuState;
struct GarmentObject;

class PdGpuState final
{
public:
    PdGpuState() = default;
    PdGpuState(const PdGpuState&) = delete;
    PdGpuState& operator=(const PdGpuState&) = delete;

    void initialize(float dt);
    void prepare_system(const std::vector<GarmentObject>& garments, const ClothGpuState& cloth_state);
    
    PdCharacterGpuState& character_gpu_state();
    PdClothGpuState& cloth_gpu_state();
    const PdClothGpuState& cloth_gpu_state() const;

    PdConstraints& constraints();
    glm::dvec3* inertia_rhs_buffer() const;
    glm::dvec3* rhs_buffer() const;
    void set_rhs(const glm::dvec3* source);

    std::optional<CollisionCandidates>& body_collision_candidates();

    void release_simulation_buffers();
    void release_garment_resources();
    void release();

private:
    friend void initialize_pd_system(PdGpuState& state);
    friend void update_pd_system(PdGpuState& state);
    friend void solve_global(PdGpuState& state, float4* positions);

    PdCharacterGpuState character_gpu_state_;
    PdClothGpuState cloth_gpu_state_;
    double inv_dt_squared_ = 0.0;

    PdConstraints constraints_;

    PdSystemMatrix system_matrix_;
    JacobiBuffers jacobi_buffers_;
    glm::dvec3* inertia_rhs_buffer_ = nullptr;
    glm::dvec3* rhs_buffer_ = nullptr;

    std::optional<CollisionCandidates> body_collision_candidates_;
};
