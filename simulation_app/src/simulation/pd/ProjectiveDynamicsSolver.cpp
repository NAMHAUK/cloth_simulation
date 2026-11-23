#include "simulation/pd/ProjectiveDynamicsSolver.h"
#include "collision/CollisionDetection.h"
#include "constraints/AttachmentConstraints.h"
#include "constraints/BendingConstraints.h"
#include "constraints/BodyCollisionConstraints.h"
#include "constraints/GroundConstraints.h"
#include "constraints/StretchConstraints.h"
#include "gpu/pd/PdGpuState.h"
#include "mesh/ClothIntegration.h"
#include "mesh/MeshNormals.h"
#include "pd/PdGlobalSolve.h"
#include "pd/PdRhs.h"
#include "simulation/SimulationParams.h"

#include <cmath>

ProjectiveDynamicsSolver::ProjectiveDynamicsSolver(PdGpuState& pd_state, const SimulationParams& params, float dt)
    : pd_state_(pd_state),
      gravity_(params.gravity),
      dt_(dt),
      velocity_damping_(std::pow(params.pd.velocity_damping, 1.0f / static_cast<float>(params.pd.substep_count))),
      inv_dt_squared_(1.0f / (dt * dt)),
      iteration_count_(params.pd.iteration_count)
{}

void ProjectiveDynamicsSolver::solve()
{
    PdClothGpuState& cloth_state = pd_state_.cloth_gpu_state();
    const std::uint32_t vertex_count = cloth_state.vertex_count();
    if (vertex_count == 0) {
        return;
    }

    const MappedMeshBuffers cloth_buffers = cloth_state.shared_buffers.map();
    const MappedMeshBuffers character_buffers = pd_state_.character_gpu_state().shared_buffers.map();

    integrate_cloth(cloth_buffers.positions, cloth_state, gravity_, dt_, velocity_damping_);
    compute_inertia_rhs(pd_state_.inertia_rhs_buffer(), cloth_buffers.positions, cloth_state, inv_dt_squared_);

    for (std::uint32_t iteration = 0; iteration < iteration_count_; ++iteration) {
        detect_body_collisions(cloth_buffers.positions, character_buffers.positions, pd_state_);
        update_pd_system(pd_state_);

        project_constraints(pd_state_.constraints().get<ConstraintIndex::Stretch>(), cloth_buffers.positions);
        project_constraints(pd_state_.constraints().get<ConstraintIndex::Bending>(), cloth_buffers.positions);
        project_constraints(pd_state_.constraints().get<ConstraintIndex::Attachment>(),
                            character_buffers.positions,
                            character_buffers.triangle_vertex_indices);
        project_constraints(pd_state_.constraints().get<ConstraintIndex::Ground>(), cloth_buffers.positions);
        project_constraints(pd_state_.constraints().get<ConstraintIndex::BodyCollision>(), cloth_buffers.positions);

        pd_state_.set_rhs(pd_state_.inertia_rhs_buffer());
        accumulate_constraint_rhs(pd_state_.constraints(), pd_state_.rhs_buffer(), vertex_count);

        solve_global(pd_state_.system_matrix(), pd_state_.rhs_buffer(), cloth_buffers.positions, vertex_count);
    }

    update_cloth_velocities(cloth_buffers.positions, cloth_state, dt_);
    update_normals(cloth_buffers, vertex_count, cloth_state.triangle_color_counts());

    pd_state_.character_gpu_state().shared_buffers.unmap();
    cloth_state.shared_buffers.unmap();
}
