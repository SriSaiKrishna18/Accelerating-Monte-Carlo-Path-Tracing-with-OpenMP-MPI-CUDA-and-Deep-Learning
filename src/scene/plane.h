#ifndef PLANE_H
#define PLANE_H

#include "math/vec3.h"
#include "math/ray.h"
#include "sphere.h"  // For HitRecord

/**
 * @brief Axis-aligned quad/plane for Cornell Box walls
 * 
 * Uses very large spheres as planes (as in the baseline implementation)
 * This is a simple but effective approximation for flat surfaces.
 */
class Quad {
public:
    Point3 center;      // Center point of the quad
    Vec3 normal;        // Surface normal
    double size;        // Half-extent of the quad
    Color color;        // Surface color

    // Constructor
    CUDA_HOSTDEV Quad() : center(), normal(0, 1, 0), size(1.0), color(0.5, 0.5, 0.5) {}
    
    CUDA_HOSTDEV Quad(const Point3& center, const Vec3& normal, double size, const Color& color)
        : center(center), normal(normal.normalize()), size(size), color(color) {}

    /**
     * @brief Ray-plane intersection test
     * 
     * For an infinite plane: (P - center) · normal = 0
     * Substituting P = origin + t*direction:
     *   (origin + t*direction - center) · normal = 0
     *   t = (center - origin) · normal / (direction · normal)
     * 
     * @param ray The ray to test
     * @param t_min Minimum t value
     * @param t_max Maximum t value  
     * @param rec Output hit record if intersection found
     * @return true if intersection found
     */
    CUDA_HOSTDEV bool intersect(const Ray& ray, double t_min, double t_max, HitRecord& rec) const {
        double denom = ray.direction.dot(normal);
        
        // Ray is parallel to plane
        if (std::fabs(denom) < 1e-8) {
            return false;
        }
        
        Vec3 oc = center - ray.origin;
        double t = oc.dot(normal) / denom;
        
        // Check range
        if (t < t_min || t > t_max) {
            return false;
        }
        
        // Check if hit point is within quad bounds
        Point3 hit_point = ray.at(t);
        Vec3 local = hit_point - center;
        
        // For axis-aligned quads, check bounds
        // This is a simplified check - for general quads, use proper UV coordinates
        if (std::fabs(local.x) > size && std::fabs(normal.x) < 0.5) return false;
        if (std::fabs(local.y) > size && std::fabs(normal.y) < 0.5) return false;
        if (std::fabs(local.z) > size && std::fabs(normal.z) < 0.5) return false;
        
        // Fill hit record
        rec.t = t;
        rec.point = hit_point;
        rec.set_face_normal(ray, normal);
        rec.color = color;
        
        return true;
    }
};

#endif // PLANE_H
