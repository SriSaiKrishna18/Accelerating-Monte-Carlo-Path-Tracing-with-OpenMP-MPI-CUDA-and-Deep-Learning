#ifndef SCENE_H
#define SCENE_H

#include "sphere.h"
#include "camera.h"
#include <vector>
#include <memory>
#include <limits>

/**
 * @brief Scene container holding all objects and the camera
 * 
 * Manages scene geometry and provides ray-scene intersection testing.
 * Uses vector of spheres (which can also represent walls as large spheres).
 */
class Scene {
public:
    std::vector<Sphere> spheres;
    std::shared_ptr<Camera> camera;

    // Scene settings
    Color background_color;
    Color sky_color_top;
    Color sky_color_bottom;

    Scene() 
        : background_color(0.0, 0.0, 0.0)
        , sky_color_top(0.5, 0.7, 1.0)      // Light blue
        , sky_color_bottom(1.0, 1.0, 1.0)   // White
    {}

    /**
     * @brief Add a sphere to the scene
     */
    void add_sphere(const Sphere& sphere) {
        spheres.push_back(sphere);
    }

    /**
     * @brief Add a sphere with parameters
     */
    void add_sphere(const Point3& center, double radius, const Color& color) {
        spheres.emplace_back(center, radius, color);
    }

    /**
     * @brief Set the camera for the scene
     */
    void set_camera(std::shared_ptr<Camera> cam) {
        camera = cam;
    }

    /**
     * @brief Test ray against all objects in scene
     * 
     * @param ray The ray to test
     * @param t_min Minimum t value (to avoid self-intersection)
     * @param t_max Maximum t value
     * @param rec Output hit record if intersection found
     * @return true if any intersection found
     */
    bool intersect(const Ray& ray, double t_min, double t_max, HitRecord& rec) const {
        HitRecord temp_rec;
        bool hit_anything = false;
        double closest_so_far = t_max;

        // Test against all spheres
        for (const auto& sphere : spheres) {
            if (sphere.intersect(ray, t_min, closest_so_far, temp_rec)) {
                hit_anything = true;
                closest_so_far = temp_rec.t;
                rec = temp_rec;
            }
        }

        return hit_anything;
    }

    /**
     * @brief Get sky color for rays that miss all geometry
     * 
     * Creates a gradient from bottom (horizon) to top based on ray direction.
     * @param ray The ray direction used for gradient calculation
     * @return Sky color
     */
    Color get_sky_color(const Ray& ray) const {
        Vec3 unit_direction = ray.direction.normalize();
        double t = 0.5 * (unit_direction.y + 1.0);  // Map y from [-1,1] to [0,1]
        return sky_color_bottom * (1.0 - t) + sky_color_top * t;
    }

    /**
     * @brief Get the number of objects in the scene
     */
    size_t object_count() const {
        return spheres.size();
    }

    /**
     * @brief Clear all objects from the scene
     */
    void clear() {
        spheres.clear();
    }
};

#endif // SCENE_H
