#include "gpu/pd/PdGpuState.h"
#include "gpu/common/ClothGpuState.h"
#include "pd/PdSystemMatrix.h"
#include "utils/CudaUtils.h"

#include <cuda_runtime.h>

// Initialization
void PdGpuState::initialize(float dt)
{
    inv_dt_squared_ = 1.0 / (static_cast<double>(dt) * dt);
}

void PdGpuState::prepare_system(const std::vector<GarmentObject>& garments, const ClothGpuState& cloth_state)
{
    if (cloth_state.element_counts().vertex == 0) {
        return;
    }

    cloth_gpu_state_.create_simulation_buffers(garments, cloth_state);

    constraints_.initialize(garments, cloth_state);

    CUDA_CHECK(cudaMalloc(&system_matrix_.base_D, sizeof(double) * cloth_gpu_state_.vertex_count()));
    CUDA_CHECK(cudaMalloc(&system_matrix_.inverse_D, sizeof(double) * cloth_gpu_state_.vertex_count()));
    CUDA_CHECK(cudaMalloc(&system_matrix_.vDv, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&jacobi_buffers_.positions, sizeof(glm::dvec3) * 2 * cloth_gpu_state_.vertex_count()));
    CUDA_CHECK(cudaMalloc(&jacobi_buffers_.rhs_term, sizeof(glm::dvec3) * cloth_gpu_state_.vertex_count()));
    CUDA_CHECK(cudaMalloc(&jacobi_buffers_.residual_squared, sizeof(double)));
    CUDA_CHECK(cudaMalloc(&inertia_rhs_buffer_, sizeof(glm::dvec3) * cloth_gpu_state_.vertex_count()));
    CUDA_CHECK(cudaMalloc(&rhs_buffer_, sizeof(glm::dvec3) * cloth_gpu_state_.vertex_count()));

    CUDA_CHECK(cudaMalloc(&body_collision_count_buffer_, sizeof(std::uint32_t)));

    initialize_pd_system(*this);
}

// Setter
void PdGpuState::set_rhs(const glm::dvec3* source)
{
    CUDA_CHECK(cudaMemcpyAsync(rhs_buffer_,
                               source,
                               sizeof(glm::dvec3) * cloth_gpu_state_.vertex_count(),
                               cudaMemcpyDeviceToDevice));
}

void PdGpuState::prepare_body_collision_candidates()
{
    resize_body_collision_candidates(cloth_gpu_state_.vertex_count() * 8);
    CUDA_CHECK(cudaMalloc(&body_collision_candidates_.count, sizeof(std::uint32_t)));
    CUDA_CHECK(cudaMemsetAsync(body_collision_candidates_.count, 0, sizeof(std::uint32_t)));
}

void PdGpuState::resize_body_collision_candidates(std::uint32_t capacity)
{
    uint2* pairs = nullptr;
    CUDA_CHECK(cudaMalloc(&pairs, sizeof(uint2) * capacity));
    CUDA_CHECK(cudaFree(body_collision_candidates_.pairs));

    body_collision_candidates_.pairs = pairs;
    body_collision_candidates_.capacity = capacity;
}

// Accessor
PdCharacterGpuState& PdGpuState::character_gpu_state()
{
    return character_gpu_state_;
}

PdClothGpuState& PdGpuState::cloth_gpu_state()
{
    return cloth_gpu_state_;
}

const PdClothGpuState& PdGpuState::cloth_gpu_state() const
{
    return cloth_gpu_state_;
}

PdConstraints& PdGpuState::constraints()
{
    return constraints_;
}

glm::dvec3* PdGpuState::inertia_rhs_buffer() const
{
    return inertia_rhs_buffer_;
}

glm::dvec3* PdGpuState::rhs_buffer() const
{
    return rhs_buffer_;
}

const PdGpuState::CollisionCandidateBuffers& PdGpuState::body_collision_candidates() const
{
    return body_collision_candidates_;
}

std::uint32_t* PdGpuState::body_collision_count_buffer() const
{
    return body_collision_count_buffer_;
}

// Release
void PdGpuState::release_simulation_buffers()
{
    cloth_gpu_state_.release_simulation_buffers();
    constraints_.release_buffers();

    system_matrix_.release_buffers();
    jacobi_buffers_.release_buffers();

    CUDA_CHECK(cudaFree(inertia_rhs_buffer_));
    CUDA_CHECK(cudaFree(rhs_buffer_));

    inertia_rhs_buffer_ = nullptr;
    rhs_buffer_ = nullptr;

    CUDA_CHECK(cudaFree(body_collision_count_buffer_));
    body_collision_count_buffer_ = nullptr;
}

void PdGpuState::release_garment_resources()
{
    release_simulation_buffers();
    cloth_gpu_state_.release_normal_buffers();
    cloth_gpu_state_.release_edge_indices();

    CUDA_CHECK(cudaFree(body_collision_candidates_.pairs));
    CUDA_CHECK(cudaFree(body_collision_candidates_.count));
    body_collision_candidates_ = {};
}

void PdGpuState::release()
{
    release_garment_resources();
    character_gpu_state_.release();
}
