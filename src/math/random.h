#ifndef RANDOM_H
#define RANDOM_H

#include <random>
#include <cmath>
#include "vec3.h"

// Constants
constexpr double PI = 3.14159265358979323846;

/**
 * @brief Thread-safe random number generator for Monte Carlo sampling
 * 
 * Uses thread_local storage to avoid race conditions in parallel code.
 * Provides various sampling distributions needed for path tracing.
 */
class RandomGenerator {
public:
    // Seed the generator (for reproducibility)
    // IMPORTANT: Also resets the distribution cache to avoid stale state
    static void seed(uint32_t s) {
        generator().seed(s);
        // Reset cached distribution state after re-seeding
        get_distribution().reset();
    }

    // Random double in [0, 1)
    static double random_double() {
        return get_distribution()(generator());
    }

    // Thread-local distribution (separate so seed() can reset it)
    static std::uniform_real_distribution<double>& get_distribution() {
        static thread_local std::uniform_real_distribution<double> distribution(0.0, 1.0);
        return distribution;
    }

    // Random double in [min, max)
    static double random_double(double min, double max) {
        return min + (max - min) * random_double();
    }

    // Random integer in [min, max]
    static int random_int(int min, int max) {
        static thread_local std::uniform_int_distribution<int> distribution;
        using param_type = std::uniform_int_distribution<int>::param_type;
        return distribution(generator(), param_type(min, max));
    }

    // Random point in unit sphere (rejection sampling)
    // Safety: breaks after 100 iterations to prevent infinite loop with bad RNG state
    static Vec3 random_in_unit_sphere() {
        for (int safety = 0; safety < 100; ++safety) {
            Vec3 p(random_double(-1, 1), random_double(-1, 1), random_double(-1, 1));
            if (p.length_squared() < 1.0) {
                return p;
            }
        }
        // Fallback: return a safe default (straight up)
        return Vec3(0, 0.5, 0);
    }

    // Random unit vector (normalized random in sphere)
    static Vec3 random_unit_vector() {
        return random_in_unit_sphere().normalize();
    }

    // Random vector on hemisphere oriented around normal
    static Vec3 random_on_hemisphere(const Vec3& normal) {
        Vec3 on_unit_sphere = random_unit_vector();
        if (on_unit_sphere.dot(normal) > 0.0) {
            return on_unit_sphere;
        }
        return -on_unit_sphere;
    }

    // Cosine-weighted hemisphere sampling (for Lambertian diffuse)
    // More samples toward the normal = better importance sampling
    static Vec3 random_cosine_hemisphere(const Vec3& normal) {
        double r1 = random_double();
        double r2 = random_double();
        
        double phi = 2.0 * PI * r1;
        double cos_theta = std::sqrt(1.0 - r2);
        double sin_theta = std::sqrt(r2);
        
        // Local coordinate in hemispherical space
        Vec3 local_dir(
            std::cos(phi) * sin_theta,
            std::sin(phi) * sin_theta,
            cos_theta
        );
        
        // Build orthonormal basis around normal
        Vec3 w = normal.normalize();
        Vec3 a = (std::fabs(w.x) > 0.9) ? Vec3(0, 1, 0) : Vec3(1, 0, 0);
        Vec3 v = w.cross(a).normalize();
        Vec3 u = w.cross(v);
        
        // Transform to world space
        return (u * local_dir.x + v * local_dir.y + w * local_dir.z).normalize();
    }

    // Random point in unit disk (for depth of field)
    // Safety: breaks after 100 iterations to prevent infinite loop with bad RNG state
    static Vec3 random_in_unit_disk() {
        for (int safety = 0; safety < 100; ++safety) {
            Vec3 p(random_double(-1, 1), random_double(-1, 1), 0);
            if (p.length_squared() < 1.0) {
                return p;
            }
        }
        // Fallback: return center of disk
        return Vec3(0.1, 0.1, 0);
    }

private:
    // Thread-local random generator
    static std::mt19937& generator() {
        static thread_local std::mt19937 gen(std::random_device{}());
        return gen;
    }
};

// Convenience shorthand
inline double random_double() { return RandomGenerator::random_double(); }
inline double random_double(double min, double max) { return RandomGenerator::random_double(min, max); }
inline Vec3 random_unit_vector() { return RandomGenerator::random_unit_vector(); }
inline Vec3 random_on_hemisphere(const Vec3& n) { return RandomGenerator::random_on_hemisphere(n); }
inline Vec3 random_cosine_hemisphere(const Vec3& n) { return RandomGenerator::random_cosine_hemisphere(n); }

#endif // RANDOM_H
