#ifndef CAMERA_H
#define CAMERA_H

#include "math/vec3.h"
#include "math/ray.h"
#include "math/random.h"
#include <cmath>

/**
 * @brief Camera class for generating rays through pixel coordinates
 * 
 * Implements a simple pinhole camera model with configurable:
 * - Position and look-at point
 * - Field of view
 * - Aspect ratio
 * - (Future: depth of field via aperture/focus distance)
 */
class Camera {
public:
    Point3 origin;
    Point3 lower_left_corner;
    Vec3 horizontal;
    Vec3 vertical;
    Vec3 u, v, w;  // Camera basis vectors
    int image_width;
    int image_height;

    /**
     * @brief Construct camera with given parameters
     * 
     * @param look_from Camera position
     * @param look_at Point camera is looking at
     * @param vup World up vector (usually 0,1,0)
     * @param vfov Vertical field of view in degrees
     * @param aspect_ratio Width / height ratio
     * @param width Image width in pixels
     * @param height Image height in pixels
     */
    Camera(
        Point3 look_from,
        Point3 look_at,
        Vec3 vup,
        double vfov,
        double aspect_ratio,
        int width,
        int height
    ) : image_width(width), image_height(height) {
        // Convert fov to radians and compute viewport dimensions
        double theta = vfov * PI / 180.0;
        double h = std::tan(theta / 2.0);
        double viewport_height = 2.0 * h;
        double viewport_width = aspect_ratio * viewport_height;

        // Compute camera basis (right-handed coordinate system)
        w = (look_from - look_at).normalize();  // Points away from target
        u = vup.cross(w).normalize();            // Points right
        v = w.cross(u);                          // Points up

        origin = look_from;
        horizontal = u * viewport_width;
        vertical = v * viewport_height;
        lower_left_corner = origin - horizontal / 2.0 - vertical / 2.0 - w;
    }

    /**
     * @brief Generate a ray for a given pixel coordinate
     * 
     * @param px Pixel x coordinate (0 to width-1)
     * @param py Pixel y coordinate (0 to height-1)
     * @param jitter Add random jitter for anti-aliasing (default true)
     * @return Ray through the pixel
     */
    Ray get_ray(int px, int py, bool jitter = true) const {
        // Compute UV coordinates with optional jitter for anti-aliasing
        double s = (px + (jitter ? random_double() : 0.5)) / (image_width - 1);
        double t = (py + (jitter ? random_double() : 0.5)) / (image_height - 1);
        
        Vec3 direction = lower_left_corner + horizontal * s + vertical * t - origin;
        return Ray(origin, direction.normalize());
    }

    /**
     * @brief Generate ray with explicit UV coordinates
     * 
     * @param u Horizontal coordinate [0, 1]
     * @param v Vertical coordinate [0, 1]
     * @return Ray through the UV coordinate
     */
    Ray get_ray_uv(double s, double t) const {
        Vec3 direction = lower_left_corner + horizontal * s + vertical * t - origin;
        return Ray(origin, direction.normalize());
    }
};

#endif // CAMERA_H
