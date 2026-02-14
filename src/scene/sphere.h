#ifndef SPHERE_H
#define SPHERE_H

#include "math/vec3.h"
#include "math/ray.h"
#include <cmath>

/**
 * @brief Hit record containing intersection information
 */
struct HitRecord {
    Point3 point;       // Hit point in world space
    Vec3 normal;        // Surface normal at hit point
    Color color;        // Surface color/albedo
    double t;           // Ray parameter at intersection
    bool front_face;    // True if ray hit front face

    // Set face normal to always point against the ray
    CUDA_HOSTDEV void set_face_normal(const Ray& ray, const Vec3& outward_normal) {
        front_face = ray.direction.dot(outward_normal) < 0;
        normal = front_face ? outward_normal : -outward_normal;
    }
};

/**
 * @brief Sphere primitive for ray tracing
 * 
 * Implements analytic ray-sphere intersection using the quadratic formula.
 * This is the most common primitive in simple path tracers.
 */
class Sphere {
public:
    Point3 center;
    double radius;
    Color color;        // Diffuse albedo

    // Constructors
    CUDA_HOSTDEV Sphere() : center(), radius(1.0), color(0.5, 0.5, 0.5) {}
    
    CUDA_HOSTDEV Sphere(const Point3& center, double radius, const Color& color)
        : center(center), radius(radius), color(color) {}

    /**
     * @brief Ray-sphere intersection test
     * 
     * Solves the quadratic equation:
     *   |P(t) - C|² = r²
     *   |origin + t*direction - center|² = radius²
     * 
     * Expands to: at² + bt + c = 0
     * where:
     *   a = direction · direction
     *   b = 2 * (origin - center) · direction
     *   c = (origin - center) · (origin - center) - radius²
     * 
     * @param ray The ray to test
     * @param t_min Minimum t value (to avoid self-intersection)
     * @param t_max Maximum t value
     * @param rec Output hit record if intersection found
     * @return true if intersection found in valid range
     */
    CUDA_HOSTDEV bool intersect(const Ray& ray, double t_min, double t_max, HitRecord& rec) const {
        Vec3 oc = ray.origin - center;
        
        // Quadratic coefficients
        double a = ray.direction.dot(ray.direction);
        double half_b = oc.dot(ray.direction);  // Using half_b optimization
        double c = oc.dot(oc) - radius * radius;
        
        // Discriminant
        double discriminant = half_b * half_b - a * c;
        
        if (discriminant < 0) {
            return false;  // No intersection
        }
        
        double sqrtd = std::sqrt(discriminant);
        
        // Find the nearest root in acceptable range
        double root = (-half_b - sqrtd) / a;
        if (root < t_min || root > t_max) {
            root = (-half_b + sqrtd) / a;
            if (root < t_min || root > t_max) {
                return false;  // Both roots outside valid range
            }
        }
        
        // Fill hit record
        rec.t = root;
        rec.point = ray.at(rec.t);
        Vec3 outward_normal = (rec.point - center) / radius;
        rec.set_face_normal(ray, outward_normal);
        rec.color = color;
        
        return true;
    }
};

#endif // SPHERE_H
