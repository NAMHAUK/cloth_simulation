#pragma once

#include <cuda_runtime.h>
#include <glm/geometric.hpp>
#include <glm/vec3.hpp>

namespace toi_detail {
inline constexpr double no_coplanarity_time = -1.0;
inline constexpr double linear_toi_scale = 0.8;
inline constexpr double distance_tolerance = 1e-5;

__device__ inline double polynomial_value(double A, double B, double C, double D, double t)
{
    return ((A * t + B) * t + C) * t + D;
}

__device__ inline double polynomial_derivative(double A, double B, double C, double t)
{
    return (3.0 * A * t + 2.0 * B) * t + C;
}

__device__ inline double minimum_gradient_newton(double A,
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

__device__ inline double find_linear_coplanarity_time(double C, double D)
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

__device__ inline double quadratic_search(double B, double C, double D, const glm::dvec3& normal)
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

__device__ inline double cubic_search(double A, double B, double C, double D, const glm::dvec3& normal)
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

__device__ inline double find_coplanarity_time(double A, double B, double C, double D, const glm::dvec3& normal)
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

__device__ inline bool is_projection_inside_triangle(const glm::dvec3& ab,
                                                     const glm::dvec3& ac,
                                                     const glm::dvec3& ap,
                                                     const glm::dvec3& normal)
{
    const glm::dvec3 ap_cross_normal = glm::cross(ap, normal);
    const double area_abp = glm::dot(ab, ap_cross_normal);
    const double area_cap = -glm::dot(ac, ap_cross_normal);

    return area_abp >= 0.0 && area_cap >= 0.0 && area_abp + area_cap <= glm::dot(normal, normal);
}

__device__ inline bool is_within_both_edges(const glm::dvec3& ea_vec,
                                            const glm::dvec3& eb_vec,
                                            const glm::dvec3& ea0_eb0_vec)
{
    const glm::dvec3 normal = glm::cross(ea_vec, eb_vec);
    const double normal_squared = glm::dot(normal, normal);
    if (normal_squared == 0.0) {
        return false;
    }

    const glm::dvec3 normal_cross_offset = glm::cross(normal, ea0_eb0_vec);
    const double scaled_ea_parameter = glm::dot(eb_vec, normal_cross_offset);
    const double scaled_eb_parameter = glm::dot(ea_vec, normal_cross_offset);

    const bool is_on_ea = 0.0 <= scaled_ea_parameter && scaled_ea_parameter <= normal_squared;
    const bool is_on_eb = 0.0 <= scaled_eb_parameter && scaled_eb_parameter <= normal_squared;

    return is_on_ea && is_on_eb;
}
}

__device__ inline double find_vertex_triangle_toi(const glm::dvec3& p_t0,
                                                  const glm::dvec3& a_t0,
                                                  const glm::dvec3& b_t0,
                                                  const glm::dvec3& c_t0,
                                                  const glm::dvec3& p_t1,
                                                  const glm::dvec3& a_t1,
                                                  const glm::dvec3& b_t1,
                                                  const glm::dvec3& c_t1,
                                                  bool is_triangle_fixed)
{
    using namespace toi_detail;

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

__device__ inline double find_edge_edge_toi(const glm::dvec3& ea0_t0,
                                            const glm::dvec3& ea1_t0,
                                            const glm::dvec3& eb0_t0,
                                            const glm::dvec3& eb1_t0,
                                            const glm::dvec3& ea0_t1,
                                            const glm::dvec3& ea1_t1,
                                            const glm::dvec3& eb0_t1,
                                            const glm::dvec3& eb1_t1)
{
    using namespace toi_detail;

    const glm::dvec3 ea_vec = ea1_t0 - ea0_t0;
    const glm::dvec3 eb_vec = eb1_t0 - eb0_t0;
    const glm::dvec3 ea0_eb0_vec = eb0_t0 - ea0_t0;
    const glm::dvec3 ea_vec_delta = (ea1_t1 - ea0_t1) - ea_vec;
    const glm::dvec3 eb_vec_delta = (eb1_t1 - eb0_t1) - eb_vec;
    const glm::dvec3 ea0_eb0_vec_delta = (eb0_t1 - eb0_t0) - (ea0_t1 - ea0_t0);

    const glm::dvec3 normal = glm::cross(ea_vec, eb_vec);
    const glm::dvec3 linear_normal = glm::cross(ea_vec_delta, eb_vec) + glm::cross(ea_vec, eb_vec_delta);
    const glm::dvec3 quadratic_normal = glm::cross(ea_vec_delta, eb_vec_delta);

    const double A = glm::dot(ea0_eb0_vec_delta, quadratic_normal);
    const double B = glm::dot(ea0_eb0_vec, quadratic_normal) + glm::dot(ea0_eb0_vec_delta, linear_normal);
    const double C = glm::dot(ea0_eb0_vec, linear_normal) + glm::dot(ea0_eb0_vec_delta, normal);
    const double D = glm::dot(ea0_eb0_vec, normal);

    double time = find_coplanarity_time(A, B, C, D, normal);
    if (time == no_coplanarity_time) {
        return 1.0;
    }

    const glm::dvec3 ea_vec_t = ea_vec + time * ea_vec_delta;
    const glm::dvec3 eb_vec_t = eb_vec + time * eb_vec_delta;
    const glm::dvec3 ea0_eb0_vec_t = ea0_eb0_vec + time * ea0_eb0_vec_delta;

    if (A == 0.0 && B == 0.0) {
        time *= linear_toi_scale;
    }
    return is_within_both_edges(ea_vec_t, eb_vec_t, ea0_eb0_vec_t) ? time : 1.0;
}
