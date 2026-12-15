#include "simulation/pd/PdSimulation.h"
#include "collision/BvhBounds.h"
#include "gpu/common/SceneGpuState.h"
#include "mesh/CharacterMotion.h"
#include "mesh/GarmentPrefit.h"
#include "mesh/MeshNormals.h"
#include "simulation/SceneState.h"

#include <algorithm>
#include <cassert>
#include <stdexcept>

#include <cuda_gl_interop.h>

// Initialization
PdSimulation::PdSimulation(SceneState& scene, SceneGpuState& gpu_state, SimulationParams params)
    : scene_(scene),
      gpu_state_(gpu_state),
      cloth_gpu_state_(gpu_state.cloth_gpu_state()),
      params_(params),
      dt_(params.step.dt() / static_cast<float>(params.pd.substep_count)),
      projective_dynamics_solver_(pd_gpu_state_, params, dt_)
{}

void PdSimulation::initialize(const std::filesystem::path&, QOpenGLFunctions_4_5_Core& gl)
{
    initialize_cuda();
    pd_gpu_state_.initialize(dt_);
    pd_gpu_state_.character_gpu_state().initialize(scene_, gpu_state_.character_gpu_state());
    set_character_motion(gl);

    initialized_ = true;
}

void PdSimulation::initialize_cuda()
{
    unsigned int cuda_device_count = 0;
    int cuda_device = -1;
    if (cudaGLGetDevices(&cuda_device_count, &cuda_device, 1, cudaGLDeviceListAll) != cudaSuccess ||
        cuda_device_count == 0 ||
        cudaSetDevice(cuda_device) != cudaSuccess) {
        throw std::runtime_error("CUDA device initialization failed.");
    }
}

// Simulation
void PdSimulation::step(std::uint32_t motion_step_index, QOpenGLFunctions_4_5_Core& gl)
{
    assert(is_initialized());

    for (std::uint32_t substep = 0; substep < params_.pd.substep_count; ++substep) {
        update_character_motion(motion_step_index, substep + 1u, gl);
        projective_dynamics_solver_.solve();
    }
}

void PdSimulation::prepare_garments(const std::vector<const GarmentObject*>&, QOpenGLFunctions_4_5_Core& gl)
{
    // Garment pre-fit
    assert(is_initialized());
    auto& cloth_state = pd_gpu_state_.cloth_gpu_state();
    auto& character_state = pd_gpu_state_.character_gpu_state();
    if (cloth_state.vertex_count() > 0) {
        const MappedMeshBuffers cloth_buffers = cloth_state.shared_buffers.map();
        const MappedMeshBuffers character_buffers = character_state.shared_buffers.map();

        prefit_garments(cloth_buffers.positions,
                        cloth_state.vertex_count(),
                        character_buffers.positions,
                        character_state.triangle_bvh(),
                        params_.prefit);

        character_state.shared_buffers.unmap();
        cloth_state.shared_buffers.unmap();
    }

    create_simulation_buffers(gl);
}

// Garment resources
void PdSimulation::rebuild_garment_resources(GarmentLayer changed_layer, QOpenGLFunctions_4_5_Core& gl)
{
    pd_gpu_state_.release_garment_resources();

    cloth_gpu_state_.rebuild_buffers(scene_.garments(), changed_layer, gl);
    if (cloth_gpu_state_.element_counts().vertex == 0) {
        return;
    }

    pd_gpu_state_.cloth_gpu_state().prepare_normal_buffers(scene_.garments(), cloth_gpu_state_);
    pd_gpu_state_.prepare_body_collision_candidates();
}

void PdSimulation::create_simulation_buffers(QOpenGLFunctions_4_5_Core&)
{
    pd_gpu_state_.release_simulation_buffers();
    pd_gpu_state_.prepare_system(scene_.garments(), cloth_gpu_state_);

    PdClothGpuState& cloth_state = pd_gpu_state_.cloth_gpu_state();
    if (cloth_state.vertex_count() == 0) {
        return;
    }

    cloth_state.upload_edge_indices(scene_.garments(), cloth_gpu_state_);

    const MappedMeshBuffers cloth_buffers = cloth_state.shared_buffers.map();
    const MappedMeshBuffers character_buffers = pd_gpu_state_.character_gpu_state().shared_buffers.map();

    update_normals(cloth_buffers, cloth_state.vertex_count(), cloth_state.triangle_color_counts());
    find_attachment_targets(pd_gpu_state_.constraints().get<ConstraintIndex::Attachment>(),
                            cloth_buffers.positions,
                            character_buffers,
                            gpu_state_.character_gpu_state().triangle_count());

    pd_gpu_state_.character_gpu_state().shared_buffers.unmap();
    cloth_state.shared_buffers.unmap();
}

// Character
void PdSimulation::set_character_motion(QOpenGLFunctions_4_5_Core& gl)
{
    pd_gpu_state_.character_gpu_state().set_motion(scene_.character_motion());
    update_character_pose(0.0f, gl);
}

void PdSimulation::update_character_motion(std::uint32_t motion_step_index,
                                           std::uint32_t substep,
                                           QOpenGLFunctions_4_5_Core& gl)
{
    const float substep_fraction = static_cast<float>(substep) / params_.pd.substep_count;
    const float motion_frame_position = params_.step.motion_frame_position(motion_step_index, substep_fraction);
    const float frame_alpha = scene_.motion_frame_alpha(motion_frame_position);
    scene_.update_reference_frame_kinematics(frame_alpha, dt_);
    update_character_pose(frame_alpha, gl);
}

void PdSimulation::update_character_pose(float frame_alpha, QOpenGLFunctions_4_5_Core&)
{
    PdCharacterGpuState& character_state = pd_gpu_state_.character_gpu_state();
    const std::uint32_t frame_index = scene_.motion_frame_index();
    const std::uint32_t next_frame_index = std::min(frame_index + 1u, scene_.character_motion().frame_count - 1u);

    const MappedMeshBuffers character_buffers = character_state.shared_buffers.map();
    interpolate_character_positions(character_buffers.positions,
                                    character_state,
                                    frame_index,
                                    next_frame_index,
                                    frame_alpha);

    update_triangle_bvh_bounds(character_state.triangle_bvh(),
                               character_state.previous_position_buffer(),
                               character_buffers.positions);
    update_edge_bvh_bounds(character_state.edge_bvh(),
                           character_state.previous_position_buffer(),
                           character_buffers.positions);

    update_normals(character_buffers,
                   character_state.vertex_count(),
                   gpu_state_.character_gpu_state().triangle_color_counts());
    character_state.shared_buffers.unmap();
}

// Base positions
void PdSimulation::capture_garment_base_positions(QOpenGLFunctions_4_5_Core& gl)
{
    if (cloth_gpu_state_.element_counts().vertex == 0) {
        return;
    }

    cloth_gpu_state_.capture_base_positions(gl);
}

void PdSimulation::restore_garment_base_positions(QOpenGLFunctions_4_5_Core& gl)
{
    if (cloth_gpu_state_.element_counts().vertex == 0) {
        return;
    }

    cloth_gpu_state_.restore_base_positions(gl);
    auto& pd_cloth_state = pd_gpu_state_.cloth_gpu_state();
    pd_cloth_state.reset_velocities();

    const MappedMeshBuffers cloth_buffers = pd_cloth_state.shared_buffers.map();
    update_normals(cloth_buffers, pd_cloth_state.vertex_count(), pd_cloth_state.triangle_color_counts());
    pd_cloth_state.shared_buffers.unmap();
}

void PdSimulation::clear_garment_base_positions(QOpenGLFunctions_4_5_Core& gl)
{
    cloth_gpu_state_.clear_base_positions(gl);
}

// State
bool PdSimulation::is_initialized() const
{
    return initialized_;
}

// Release
void PdSimulation::release(QOpenGLFunctions_4_5_Core&)
{
    pd_gpu_state_.release();
    initialized_ = false;
}

void PdSimulation::release_garment_resources(QOpenGLFunctions_4_5_Core& gl)
{
    pd_gpu_state_.release_garment_resources();
    cloth_gpu_state_.release(gl);
}
