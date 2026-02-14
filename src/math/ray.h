#ifndef RAY_H
#define RAY_H

#include "vec3.h"

/**
 * @brief Ray structure for ray tracing
 * 
 * Represents a ray with origin and direction.
 * Parameterized as P(t) = origin + t * direction
 */
class Ray {
public:
    Point3 origin;
    Vec3 direction;

    // Constructors
    CUDA_HOSTDEV Ray() : origin(), direction() {}
    CUDA_HOSTDEV Ray(const Point3& origin, const Vec3& direction) 
        : origin(origin), direction(direction) {}

    // Get point along ray at parameter t
    CUDA_HOSTDEV Point3 at(double t) const {
        return origin + direction * t;
    }

    // Get normalized direction
    CUDA_HOSTDEV Vec3 normalized_direction() const {
        return direction.normalize();
    }
};

#endif // RAY_H
