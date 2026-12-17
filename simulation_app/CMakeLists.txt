cmake_minimum_required(VERSION 3.21)

set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA GPU architectures")

project(simulation_app LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
set(CMAKE_AUTOMOC ON)

find_package(CUDAToolkit REQUIRED)
find_package(Qt6 CONFIG REQUIRED COMPONENTS Widgets OpenGLWidgets OpenGL Concurrent Svg)
find_package(glm CONFIG REQUIRED)

get_filename_component(REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

add_executable(simulation_app
    cuda/collision/BvhBounds.cu
    cuda/collision/BvhBounds.h
    cuda/collision/CCD.cu
    cuda/collision/CCD.h
    cuda/collision/CollisionCandidates.cu
    cuda/collision/CollisionCandidates.h
    cuda/collision/CollisionDetection.cu
    cuda/collision/CollisionDetection.h
    cuda/collision/TOI.cuh
    cuda/constraints/AttachmentConstraints.cu
    cuda/constraints/AttachmentConstraints.h
    cuda/constraints/BendingConstraints.cu
    cuda/constraints/BendingConstraints.h
    cuda/constraints/BodyCollisionConstraints.cu
    cuda/constraints/BodyCollisionConstraints.h
    cuda/constraints/GroundConstraints.cu
    cuda/constraints/GroundConstraints.h
    cuda/constraints/StretchConstraints.cu
    cuda/constraints/StretchConstraints.h
    cuda/mesh/CharacterMotion.cu
    cuda/mesh/CharacterMotion.h
    cuda/mesh/ClothIntegration.cu
    cuda/mesh/ClothIntegration.h
    cuda/mesh/ClothMass.cu
    cuda/mesh/ClothMass.h
    cuda/mesh/GarmentPrefit.cu
    cuda/mesh/GarmentPrefit.h
    cuda/mesh/MeshNormals.cu
    cuda/mesh/MeshNormals.h
    cuda/pd/AJacobi.cu
    cuda/pd/AJacobi.h
    cuda/pd/Chebyshev.cu
    cuda/pd/CSRMatrix.cu
    cuda/pd/CSRMatrix.h
    cuda/pd/PdGlobalSolve.cu
    cuda/pd/PdGlobalSolve.h
    cuda/pd/PdRhs.cu
    cuda/pd/PdRhs.h
    cuda/pd/PdSystemMatrix.cu
    cuda/pd/PdSystemMatrix.h
    src/app/main.cpp
    src/asset/AssetConverter.cpp
    src/asset/AssetConverter.h
    src/asset/AssetDataTypes.h
    src/asset/AssetIO.cpp
    src/asset/AssetIO.h
    src/app/ProjectPaths.h
    src/app/SimulationController.cpp
    src/app/SimulationController.h
    src/simulation/SimulationParams.h
    src/simulation/Simulation.h
    src/simulation/pbd/PbdSimulation.cpp
    src/simulation/pbd/PbdSimulation.h
    src/simulation/pbd/PbdSimulationParams.h
    src/simulation/pd/PdSimulation.cpp
    src/simulation/pd/PdSimulation.h
    src/simulation/pd/PdSimulationParams.h
    src/simulation/pbd/ClothIntegrator.cpp
    src/simulation/pbd/ClothIntegrator.h
    src/simulation/pd/ProjectiveDynamicsSolver.cpp
    src/simulation/pd/ProjectiveDynamicsSolver.h
    src/simulation/pbd/constraints/StretchConstraintSolver.cpp
    src/simulation/pbd/constraints/StretchConstraintSolver.h
    src/simulation/pbd/constraints/BendingConstraintSolver.cpp
    src/simulation/pbd/constraints/BendingConstraintSolver.h
    src/simulation/pbd/constraints/AttachmentConstraintSolver.cpp
    src/simulation/pbd/constraints/AttachmentConstraintSolver.h
    src/simulation/pbd/collision/GroundCollisionSolver.cpp
    src/simulation/pbd/collision/GroundCollisionSolver.h
    src/simulation/bvh/Bvh.h
    src/simulation/bvh/MeshBvhBuilder.cpp
    src/simulation/bvh/MeshBvhBuilder.h
    src/simulation/pbd/collision/CollisionDetector.cpp
    src/simulation/pbd/collision/CollisionDetector.h
    src/simulation/pbd/collision/ClothBodyCollisionSolver.cpp
    src/simulation/pbd/collision/ClothBodyCollisionSolver.h
    src/simulation/pbd/collision/ClothClothCollisionSolver.cpp
    src/simulation/pbd/collision/ClothClothCollisionSolver.h
    src/simulation/pbd/collision/GarmentPrefitSolver.cpp
    src/simulation/pbd/collision/GarmentPrefitSolver.h
    src/utils/MeshGeometryUtils.cpp
    src/utils/MeshGeometryUtils.h
    src/gpu/common/CharacterGpuState.cpp
    src/gpu/common/CharacterGpuState.h
    src/gpu/common/ClothGpuState.cpp
    src/gpu/common/ClothGpuState.h
    src/gpu/common/SceneGpuState.cpp
    src/gpu/common/SceneGpuState.h
    src/gpu/pbd/BvhBoundsUpdater.cpp
    src/gpu/pbd/BvhBoundsUpdater.h
    src/gpu/pbd/PbdBufferBindings.cpp
    src/gpu/pbd/PbdBufferBindings.h
    src/gpu/pbd/PbdCharacterGpuState.cpp
    src/gpu/pbd/PbdCharacterGpuState.h
    src/gpu/pbd/PbdClothGpuState.cpp
    src/gpu/pbd/PbdClothGpuState.h
    src/gpu/pbd/PbdGpuState.cpp
    src/gpu/pbd/PbdGpuState.h
    src/gpu/pd/ConstraintTypes.h
    src/gpu/pd/CudaMeshResources.h
    src/gpu/pd/PdCharacterGpuState.cpp
    src/gpu/pd/PdCharacterGpuState.h
    src/gpu/pd/PdClothGpuState.cpp
    src/gpu/pd/PdClothGpuState.h
    src/gpu/pd/PdConstraints.h
    src/gpu/pd/PdGpuState.cpp
    src/gpu/pd/PdGpuState.h
    src/rendering/BackgroundGradient.cpp
    src/rendering/BackgroundGradient.h
    src/rendering/GroundGridMesh.cpp
    src/rendering/GroundGridMesh.h
    src/rendering/SceneRenderer.cpp
    src/rendering/SceneRenderer.h
    src/ui/Viewport.cpp
    src/ui/Viewport.h
    src/simulation/SceneState.cpp
    src/simulation/SceneState.h
    src/utils/QtUtils.h
    src/utils/BufferUtils.h
    src/utils/CudaUtils.h
    src/utils/FileUtils.h
    src/utils/NumericUtils.h
    src/utils/ShaderUtils.cpp
    src/utils/ShaderUtils.h
    src/ui/MainWindow.cpp
    src/ui/MainWindow.h
    src/ui/AssetBrowserPanel.cpp
    src/ui/AssetBrowserPanel.h
    src/ui/ElidedLabel.h
    src/ui/MotionCard.cpp
    src/ui/MotionCard.h
    src/ui/GarmentColorPanel.cpp
    src/ui/GarmentColorPanel.h
    src/ui/GarmentCardsPanel.cpp
    src/ui/GarmentCardsPanel.h
    src/ui/PlacementPanel.cpp
    src/ui/PlacementPanel.h
    src/ui/PlacementController.cpp
    src/ui/PlacementController.h
    shaders/rendering/viewer.vert
    shaders/rendering/viewer.frag
    shaders/simulation_buffer_bindings.glsl
    shaders/rendering/background.vert
    shaders/rendering/background.frag
    shaders/mesh/triangle_normal.comp
    shaders/mesh/vertex_normal.comp
    shaders/character/vertex_position_update.comp
    shaders/character/triangle_geometry_update.comp
    shaders/bvh/body_bounds_update.comp
    shaders/bvh/cloth_bounds_update.comp
    shaders/cloth/integrate_cloth.comp
    shaders/cloth/constraints/stretch.comp
    shaders/cloth/constraints/bending.comp
    shaders/cloth/constraints/attachment.comp
    shaders/collision/ground.comp
    shaders/collision/dispatch_size.comp
    shaders/collision/cloth_cloth/vertex_face_detect.comp
    shaders/collision/cloth_cloth/vertex_face_accumulate.comp
    shaders/collision/cloth_cloth/edge_edge_detect.comp
    shaders/collision/cloth_cloth/edge_edge_accumulate.comp
    shaders/collision/cloth_cloth/contact_correction.glsl
    shaders/collision/cloth_cloth/initial_layer_accumulate.comp
    shaders/collision/cloth_cloth/apply.comp
    shaders/collision/cloth_body/cloth_vertex_body_face_detect.comp
    shaders/collision/cloth_body/cloth_vertex_body_face_accumulate.comp
    shaders/collision/cloth_body/cloth_edge_body_edge_detect.comp
    shaders/collision/cloth_body/cloth_edge_body_edge_accumulate.comp
    shaders/collision/cloth_body/contact_correction.glsl
    shaders/collision/cloth_body/apply.comp
    shaders/bvh/bvh.glsl
    shaders/mesh/primitive_geometry.glsl
    shaders/mesh/position_io.glsl
    shaders/collision/contact_geometry.glsl
    shaders/collision/correction.glsl
    shaders/collision/detection.glsl
    shaders/cloth/setup/garment_prefit.comp
    shaders/cloth/setup/attachment_target_build.comp
    shaders/bvh/body_surface_search.glsl
)

qt_add_resources(simulation_app ui_icons
    PREFIX "/icons"
    BASE "${CMAKE_CURRENT_SOURCE_DIR}/resources/icons"
    FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/resources/icons/play.svg
        ${CMAKE_CURRENT_SOURCE_DIR}/resources/icons/pause.svg
        ${CMAKE_CURRENT_SOURCE_DIR}/resources/icons/default-pose.svg
        ${CMAKE_CURRENT_SOURCE_DIR}/resources/icons/reset-scene.svg
        ${CMAKE_CURRENT_SOURCE_DIR}/resources/icons/close.svg
        ${CMAKE_CURRENT_SOURCE_DIR}/resources/icons/plus.svg
        ${CMAKE_CURRENT_SOURCE_DIR}/resources/icons/confirm.svg
        ${CMAKE_CURRENT_SOURCE_DIR}/resources/icons/file-import-solid-full.svg
        ${CMAKE_CURRENT_SOURCE_DIR}/resources/icons/motion.png
        ${CMAKE_CURRENT_SOURCE_DIR}/resources/icons/garment.png
)

qt_add_resources(simulation_app ui_styles
    PREFIX "/styles"
    BASE "${CMAKE_CURRENT_SOURCE_DIR}/resources/styles"
    FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/resources/styles/app.qss
)

add_executable(garment_converter
    tools/garment_converter/main.cpp
    tools/garment_converter/GarmentConverter.cpp
    tools/garment_converter/GarmentConverter.h
    src/asset/AssetDataTypes.h
    src/asset/AssetIO.cpp
    src/asset/AssetIO.h
    src/utils/MeshGeometryUtils.cpp
    src/utils/MeshGeometryUtils.h
)

target_include_directories(simulation_app PRIVATE
    cuda
    src
)

target_include_directories(garment_converter PRIVATE
    src
)

if(MSVC)
    set_source_files_properties(cuda/mesh/ClothMass.cu cuda/collision/CCD.cu cuda/collision/CollisionCandidates.cu cuda/collision/CollisionDetection.cu cuda/pd/AJacobi.cu cuda/pd/Chebyshev.cu cuda/pd/CSRMatrix.cu cuda/pd/PdGlobalSolve.cu cuda/pd/PdRhs.cu cuda/pd/PdSystemMatrix.cu cuda/constraints/StretchConstraints.cu cuda/constraints/BendingConstraints.cu cuda/constraints/AttachmentConstraints.cu cuda/constraints/GroundConstraints.cu cuda/constraints/BodyCollisionConstraints.cu cuda/mesh/GarmentPrefit.cu PROPERTIES
        COMPILE_OPTIONS "-Xcompiler=/Zc:preprocessor;-Xcompiler=/Zc:__cplusplus;-Xcompiler=/permissive-"
    )
    target_compile_options(simulation_app PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8>
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
    )
    target_compile_options(garment_converter PRIVATE /utf-8)
endif()

target_compile_options(simulation_app PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
)

target_compile_definitions(simulation_app PRIVATE
    PROJECT_ROOT_DIR="${REPO_ROOT}"
)

target_link_libraries(simulation_app PRIVATE
    CUDA::cudart_static
    Qt6::Widgets
    Qt6::OpenGLWidgets
    Qt6::OpenGL
    Qt6::Concurrent
    Qt6::Svg
    glm::glm
    opengl32
)

target_link_libraries(garment_converter PRIVATE
    glm::glm
)

if(WIN32)
    get_target_property(QT_QMAKE_EXECUTABLE Qt6::qmake IMPORTED_LOCATION)
    get_filename_component(QT_BIN_DIR "${QT_QMAKE_EXECUTABLE}" DIRECTORY)
    find_program(WINDEPLOYQT_EXECUTABLE windeployqt HINTS "${QT_BIN_DIR}" REQUIRED)

    add_custom_command(TARGET simulation_app POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E env
            "VCINSTALLDIR=${CMAKE_GENERATOR_INSTANCE}/VC/"
            "${WINDEPLOYQT_EXECUTABLE}"
            "$<IF:$<CONFIG:Debug>,--debug,--release>"
            "$<TARGET_FILE:simulation_app>"
        COMMENT "Deploying Qt runtime dependencies"
    )
endif()
