#include "asset/AssetDataTypes.h"
#include "collision/CCD.h"
#include "utils/CudaUtils.h"

#include <cuda/atomic>
#include <cuda_runtime.h>
#include <glm/geometric.hpp>
#include <glm/vec3.hpp>
#include <thrust/device_vector.h>

namespace {
constexpr double no_coplanarity_time = -1.0;
constexpr double linear_toi_scale = 0.8;
constexpr double distance_tolerance = 1e-5;

__device__ double polynomial_value(double A, double B, double C, double D, double t)
{
    return ((A * t + B) * t + C) * t + D;
}

__device__ double polynomial_derivative(double A, double B, double C, double t)
{
    return (3.0 * A * t + 2.0 * B) * t + C;
}

__device__ double minimum_gradient_newton(double A,
                                          double B,
                                          double C,
                                          double D,
                                          double time,
                                          double min_gradient,
                                          const glm::dvec3& normal)
{
    const double residual_tolerance = distance_tolerance * glm::length(normal);

    while (true) {
        const double d = polynomial_value(A, B, C, D, time);
        if (d <= residual_tolerance) {
            return time;
        }

        time -= d / min_gradient;
    }
}

__device__ double find_linear_coplanarity_time(double C, double D)
{
    if (C == 0.0) {
        return no_coplanarity_time;
    }

    const double hit_time = -D / C;
    if (hit_time <= 0.0 || hit_time > 1.0) {
        return no_coplanarity_time;
    }
    return hit_time;
}

__device__ double quadratic_search(double B, double C, double D, const glm::dvec3& normal)
{
    const double turning_time = -C / (2.0 * B);
    double start = 0.0;
    double end = 1.0;
    double min_gradient;

    if (B > 0.0) {
        end = fmin(turning_time, 1.0);
        min_gradient = polynomial_derivative(0.0, B, C, start);
    } else {
        start = fmax(turning_time, 0.0);
        min_gradient = polynomial_derivative(0.0, B, C, end);
    }

    if (start >= end || polynomial_value(0.0, B, C, D, end) > 0.0) {
        return no_coplanarity_time;
    }

    return minimum_gradient_newton(0.0, B, C, D, start, min_gradient, normal);
}

__device__ double cubic_search(double A, double B, double C, double D, const glm::dvec3& normal)
{
    // t_min: 극소점, t_max: 극대점
    const double discriminant = B * B - 3.0 * A * C;
    const double root = sqrt(fmax(discriminant, 0.0));
    const double t_min = (-B + root) / (3.0 * A);
    const double t_max = (-B - root) / (3.0 * A);

    // Case 0: 극값이 없는 경우
    if (discriminant <= 0.0) {
        if (A > 0.0 || polynomial_value(A, B, C, D, 1.0) > 0.0) {
            return no_coplanarity_time;
        }

        // A < 0, min_gradient = min(d′(0), d′(1))
        const double min_gradient = fmin(polynomial_derivative(A, B, C, 0.0), polynomial_derivative(A, B, C, 1.0));
        return minimum_gradient_newton(A, B, C, D, 0.0, min_gradient, normal);
    }
    // Case 1: 극대점과 극소점 사이 TOI
    else if (A > 0.0) {
        const double start = fmax(0.0, t_max);
        const double end = fmin(1.0, t_min);
        if (start >= end || polynomial_value(A, B, C, D, end) > 0.0) {
            return no_coplanarity_time;
        }

        const double min_gradient_time = fmin(fmax(-B / (3.0 * A), start), end);
        const double min_gradient = polynomial_derivative(A, B, C, min_gradient_time);
        return minimum_gradient_newton(A, B, C, D, start, min_gradient, normal);
    }
    // Case 2: 극대점 이후 TOI
    // A < 0, d(t_min) >= 0
    else if (polynomial_value(A, B, C, D, t_min) >= 0.0) {
        const double start = fmax(0.0, t_max);
        if (start >= 1.0 || polynomial_value(A, B, C, D, 1.0) > 0.0) {
            return no_coplanarity_time;
        }

        const double min_gradient = polynomial_derivative(A, B, C, 1.0);
        return minimum_gradient_newton(A, B, C, D, start, min_gradient, normal);
    }
    // Case 3: 극소점 이전 또는 극대점 이후 TOI
    // A < 0, d(t_min) < 0
    else {
        if (t_min > 0.0) {
            if (t_min > 1.0 && polynomial_value(A, B, C, D, 1.0) > 0.0) {
                return no_coplanarity_time;
            }

            const double min_gradient = polynomial_derivative(A, B, C, 0.0);
            return minimum_gradient_newton(A, B, C, D, 0.0, min_gradient, normal);
        } else {
            const double start = fmax(0.0, t_max);
            if (start >= 1.0 || polynomial_value(A, B, C, D, 1.0) > 0.0) {
                return no_coplanarity_time;
            }

            const double min_gradient = polynomial_derivative(A, B, C, 1.0);
            return minimum_gradient_newton(A, B, C, D, start, min_gradient, normal);
        }
    }
}

__device__ double find_coplanarity_time(double A, double B, double C, double D, const glm::dvec3& normal)
{
    if (D < 0.0) {
        A = -A;
        B = -B;
        C = -C;
        D = -D;
    }

    if (A != 0.0) {
        return cubic_search(A, B, C, D, normal);
    } else if (B != 0.0) {
        return quadratic_search(B, C, D, normal);
    } else {
        return find_linear_coplanarity_time(C, D);
    }
}

__device__ bool is_projection_inside_triangle(const glm::dvec3& ab,
                                              const glm::dvec3& ac,
                                              const glm::dvec3& ap,
                                              const glm::dvec3& normal)
{
    const glm::dvec3 ap_cross_normal = glm::cross(ap, normal);
    const double area_abp = glm::dot(ab, ap_cross_normal);
    const double area_cap = -glm::dot(ac, ap_cross_normal);

    return area_abp >= 0.0 && area_cap >= 0.0 && area_abp + area_cap <= glm::dot(normal, normal);
}

__device__ double find_toi(const glm::dvec3& p_t0,
                           const glm::dvec3& a_t0,
                           const glm::dvec3& b_t0,
                           const glm::dvec3& c_t0,
                           const glm::dvec3& p_t1,
                           const glm::dvec3& a_t1,
                           const glm::dvec3& b_t1,
                           const glm::dvec3& c_t1,
                           bool is_triangle_fixed)
{
    const glm::dvec3 ap = p_t0 - a_t0;
    const glm::dvec3 ab = b_t0 - a_t0;
    const glm::dvec3 ac = c_t0 - a_t0;
    const glm::dvec3 normal = glm::cross(ab, ac);
    const double D = glm::dot(ap, normal);

    if (is_triangle_fixed) {
        const double C = glm::dot(p_t1 - a_t0, normal) - D;
        const double time = find_linear_coplanarity_time(C, D);
        if (time == no_coplanarity_time) {
            return 1.0;
        }

        const glm::dvec3 ap_t = ap + time * (p_t1 - p_t0);
        return is_projection_inside_triangle(ab, ac, ap_t, normal) ? linear_toi_scale * time : 1.0;
    }

    const glm::dvec3 ap_delta = (p_t1 - p_t0) - (a_t1 - a_t0);
    const glm::dvec3 ab_delta = (b_t1 - a_t1) - ab;
    const glm::dvec3 ac_delta = (c_t1 - a_t1) - ac;
    const glm::dvec3 linear_normal = glm::cross(ab_delta, ac) + glm::cross(ab, ac_delta);
    const glm::dvec3 quadratic_normal = glm::cross(ab_delta, ac_delta);

    const double A = glm::dot(ap_delta, quadratic_normal);
    const double B = glm::dot(ap, quadratic_normal) + glm::dot(ap_delta, linear_normal);
    const double C = glm::dot(ap, linear_normal) + glm::dot(ap_delta, normal);
    double time = find_coplanarity_time(A, B, C, D, normal);
    if (time == no_coplanarity_time) {
        return 1.0;
    }

    const glm::dvec3 ab_t = ab + time * ab_delta;
    const glm::dvec3 ac_t = ac + time * ac_delta;
    const glm::dvec3 ap_t = ap + time * ap_delta;

    if (A == 0.0 && B == 0.0) {
        time *= linear_toi_scale;
    }
    return is_projection_inside_triangle(ab_t, ac_t, ap_t, glm::cross(ab_t, ac_t)) ? time : 1.0;
}

__global__ void ccd_kernel(const uint2* candidates,
                           std::uint32_t candidate_count,
                           const float4* cloth_positions_t0,
                           const float4* cloth_positions_t1,
                           const float4* body_positions_t0,
                           const float4* body_positions_t1,
                           const TriangleVertexIndices* triangle_vertex_indices,
                           double* toi)
{
    const std::uint32_t index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= candidate_count) {
        return;
    }

    const uint2 pair = candidates[index];
    const TriangleVertexIndices vertices = triangle_vertex_indices[pair.y];
    const auto position = [](float4 p) { return glm::dvec3(p.x, p.y, p.z); };
    const glm::dvec3 a_t0 = position(body_positions_t0[vertices.a]);
    const glm::dvec3 b_t0 = position(body_positions_t0[vertices.b]);
    const glm::dvec3 c_t0 = position(body_positions_t0[vertices.c]);

    const bool is_triangle_fixed = body_positions_t0 == body_positions_t1;
    const double candidate_toi = find_toi(position(cloth_positions_t0[pair.x]),
                                          a_t0,
                                          b_t0,
                                          c_t0,
                                          position(cloth_positions_t1[pair.x]),
                                          is_triangle_fixed ? a_t0 : position(body_positions_t1[vertices.a]),
                                          is_triangle_fixed ? b_t0 : position(body_positions_t1[vertices.b]),
                                          is_triangle_fixed ? c_t0 : position(body_positions_t1[vertices.c]),
                                          is_triangle_fixed);
    if (candidate_toi < 1.0) {
        cuda::atomic_ref<double, cuda::thread_scope_device>(*toi).fetch_min(candidate_toi, cuda::memory_order_relaxed);
    }
}
}

double ccd(const uint2* candidates,
           std::uint32_t candidate_count,
           const float4* cloth_positions_t0,
           const float4* cloth_positions_t1,
           const float4* body_positions_t0,
           const float4* body_positions_t1,
           const TriangleVertexIndices* triangle_indices)
{
    if (candidate_count == 0) {
        return 1.0;
    }

    constexpr std::uint32_t block_size = 128;
    thrust::device_vector<double> toi(1, 1.0);
    ccd_kernel<<<block_count(candidate_count, block_size), block_size>>>(candidates,
                                                                         candidate_count,
                                                                         cloth_positions_t0,
                                                                         cloth_positions_t1,
                                                                         body_positions_t0,
                                                                         body_positions_t1,
                                                                         triangle_indices,
                                                                         toi.data().get());
    CUDA_CHECK(cudaGetLastError());

    return read_gpu_scalar(toi.data().get());
}
