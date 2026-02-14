#include "scene/scene.h"
#include <memory>

/**
 * @brief Create the classic Cornell Box scene
 * 
 * The Cornell Box is a standard test scene for global illumination:
 * - Left wall: Red
 * - Right wall: Green  
 * - Back wall, floor, ceiling: White/gray
 * - One or more spheres in the center
 * 
 * Uses large spheres to represent walls (as in the baseline implementation).
 * This is an effective approximation that avoids needing separate plane geometry.
 * 
 * @param width Image width in pixels
 * @param height Image height in pixels
 * @return Scene configured as Cornell Box
 */
Scene create_cornell_box(int width, int height) {
    Scene scene;
    
    // Aspect ratio for camera
    double aspect_ratio = static_cast<double>(width) / height;
    
    // Camera setup - looking into the box
    auto camera = std::make_shared<Camera>(
        Point3(0, 0, -5),           // Camera position (outside box)
        Point3(0, 0, 0),            // Look at origin
        Vec3(0, 1, 0),              // Up vector
        60.0,                       // Field of view (degrees)
        aspect_ratio,
        width,
        height
    );
    scene.set_camera(camera);
    
    // Cornell Box walls using large spheres
    // This technique approximates planes with spheres of radius 1000
    
    // Floor (white/gray) - sphere below the scene
    scene.add_sphere(
        Point3(0, -1001, 0),        // Center below ground
        1000.0,                     // Large radius
        Color(0.8, 0.8, 0.8)        // Light gray
    );
    
    // Ceiling (white) - sphere above the scene
    scene.add_sphere(
        Point3(0, 1001, 0),
        1000.0,
        Color(0.8, 0.8, 0.8)
    );
    
    // Left wall (RED - signature Cornell Box color)
    scene.add_sphere(
        Point3(-1001, 0, 0),
        1000.0,
        Color(0.8, 0.2, 0.2)        // Red
    );
    
    // Right wall (GREEN - signature Cornell Box color)
    scene.add_sphere(
        Point3(1001, 0, 0),
        1000.0,
        Color(0.2, 0.8, 0.2)        // Green
    );
    
    // Back wall (white)
    scene.add_sphere(
        Point3(0, 0, 1003),
        1000.0,
        Color(0.8, 0.8, 0.8)
    );
    
    // Main sphere in the center (yellow/gold)
    scene.add_sphere(
        Point3(0, 0, -2),
        0.5,
        Color(0.8, 0.8, 0.2)        // Yellow/gold
    );
    
    // Additional sphere (blue) - offset to the side
    scene.add_sphere(
        Point3(-0.6, -0.3, -1.5),
        0.4,
        Color(0.2, 0.4, 0.9)        // Blue
    );
    
    // Additional sphere (pink/magenta) - on the other side
    scene.add_sphere(
        Point3(0.5, -0.4, -2.5),
        0.35,
        Color(0.9, 0.3, 0.6)        // Pink/magenta
    );
    
    // Sky colors (for rays that escape through the front)
    scene.sky_color_top = Color(0.5, 0.7, 1.0);    // Light blue sky
    scene.sky_color_bottom = Color(1.0, 1.0, 1.0); // White horizon
    
    return scene;
}

/**
 * @brief Create a simple test scene for quick debugging
 */
Scene create_simple_scene(int width, int height) {
    Scene scene;
    
    double aspect_ratio = static_cast<double>(width) / height;
    
    auto camera = std::make_shared<Camera>(
        Point3(0, 0, 0),
        Point3(0, 0, -1),
        Vec3(0, 1, 0),
        90.0,
        aspect_ratio,
        width,
        height
    );
    scene.set_camera(camera);
    
    // Ground plane
    scene.add_sphere(Point3(0, -100.5, -1), 100.0, Color(0.8, 0.8, 0.0));
    
    // Center sphere
    scene.add_sphere(Point3(0, 0, -1), 0.5, Color(0.7, 0.3, 0.3));
    
    // Left sphere
    scene.add_sphere(Point3(-1, 0, -1), 0.5, Color(0.3, 0.7, 0.3));
    
    // Right sphere  
    scene.add_sphere(Point3(1, 0, -1), 0.5, Color(0.3, 0.3, 0.7));
    
    return scene;
}
