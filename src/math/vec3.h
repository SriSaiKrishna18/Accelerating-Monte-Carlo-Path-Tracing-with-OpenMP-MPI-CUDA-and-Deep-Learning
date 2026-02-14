#ifndef VEC3_H
#define VEC3_H

#include <cmath>
#include <iostream>

#ifdef __CUDACC__
#define CUDA_HOSTDEV __host__ __device__
#else
#define CUDA_HOSTDEV
#endif

/**
 * @brief 3D Vector class for positions, directions, and colors
 * 
 * Supports both CPU and CUDA compilation with __host__ __device__ decorators.
 */
class Vec3 {
public:
    double x, y, z;

    // Constructors
    CUDA_HOSTDEV Vec3() : x(0), y(0), z(0) {}
    CUDA_HOSTDEV Vec3(double x, double y, double z) : x(x), y(y), z(z) {}
    CUDA_HOSTDEV Vec3(double v) : x(v), y(v), z(v) {}

    // Unary operators
    CUDA_HOSTDEV Vec3 operator-() const { return Vec3(-x, -y, -z); }

    // Binary operators
    CUDA_HOSTDEV Vec3 operator+(const Vec3& v) const { 
        return Vec3(x + v.x, y + v.y, z + v.z); 
    }
    
    CUDA_HOSTDEV Vec3 operator-(const Vec3& v) const { 
        return Vec3(x - v.x, y - v.y, z - v.z); 
    }
    
    CUDA_HOSTDEV Vec3 operator*(const Vec3& v) const { 
        return Vec3(x * v.x, y * v.y, z * v.z); 
    }
    
    CUDA_HOSTDEV Vec3 operator*(double t) const { 
        return Vec3(x * t, y * t, z * t); 
    }
    
    CUDA_HOSTDEV Vec3 operator/(double t) const { 
        double inv = 1.0 / t;
        return Vec3(x * inv, y * inv, z * inv); 
    }

    // Compound assignment operators
    CUDA_HOSTDEV Vec3& operator+=(const Vec3& v) {
        x += v.x; y += v.y; z += v.z;
        return *this;
    }
    
    CUDA_HOSTDEV Vec3& operator*=(double t) {
        x *= t; y *= t; z *= t;
        return *this;
    }
    
    CUDA_HOSTDEV Vec3& operator/=(double t) {
        double inv = 1.0 / t;
        x *= inv; y *= inv; z *= inv;
        return *this;
    }

    // Vector operations
    CUDA_HOSTDEV double dot(const Vec3& v) const { 
        return x * v.x + y * v.y + z * v.z; 
    }
    
    CUDA_HOSTDEV Vec3 cross(const Vec3& v) const {
        return Vec3(
            y * v.z - z * v.y,
            z * v.x - x * v.z,
            x * v.y - y * v.x
        );
    }
    
    CUDA_HOSTDEV double length_squared() const { 
        return x * x + y * y + z * z; 
    }
    
    CUDA_HOSTDEV double length() const { 
        return std::sqrt(length_squared()); 
    }
    
    CUDA_HOSTDEV Vec3 normalize() const {
        double len = length();
        if (len < 1e-10) return Vec3(0, 0, 0);
        return *this / len;
    }

    // Color-specific helpers (assuming RGB values 0-1)
    CUDA_HOSTDEV Vec3 clamp(double min_val = 0.0, double max_val = 1.0) const {
        return Vec3(
            fmin(fmax(x, min_val), max_val),
            fmin(fmax(y, min_val), max_val),
            fmin(fmax(z, min_val), max_val)
        );
    }

    // Gamma correction for display
    CUDA_HOSTDEV Vec3 gamma_correct(double gamma = 2.2) const {
        double inv_gamma = 1.0 / gamma;
        return Vec3(
            std::pow(fmax(x, 0.0), inv_gamma),
            std::pow(fmax(y, 0.0), inv_gamma),
            std::pow(fmax(z, 0.0), inv_gamma)
        );
    }

    // Convert to 8-bit RGB (0-255)
    CUDA_HOSTDEV int to_rgb_r() const { return static_cast<int>(255.999 * clamp().x); }
    CUDA_HOSTDEV int to_rgb_g() const { return static_cast<int>(255.999 * clamp().y); }
    CUDA_HOSTDEV int to_rgb_b() const { return static_cast<int>(255.999 * clamp().z); }

    // Check for near-zero vector
    CUDA_HOSTDEV bool near_zero() const {
        const double s = 1e-8;
        return (fabs(x) < s) && (fabs(y) < s) && (fabs(z) < s);
    }

    // Reflect vector around normal
    CUDA_HOSTDEV Vec3 reflect(const Vec3& normal) const {
        return *this - normal * (2.0 * this->dot(normal));
    }
};

// Scalar multiplication from left
CUDA_HOSTDEV inline Vec3 operator*(double t, const Vec3& v) {
    return v * t;
}

// Dot product as free function
CUDA_HOSTDEV inline double dot(const Vec3& a, const Vec3& b) {
    return a.dot(b);
}

// Cross product as free function
CUDA_HOSTDEV inline Vec3 cross(const Vec3& a, const Vec3& b) {
    return a.cross(b);
}

// Normalize as free function
CUDA_HOSTDEV inline Vec3 normalize(const Vec3& v) {
    return v.normalize();
}

// Stream output for debugging
inline std::ostream& operator<<(std::ostream& out, const Vec3& v) {
    return out << "Vec3(" << v.x << ", " << v.y << ", " << v.z << ")";
}

// Type aliases for clarity
using Point3 = Vec3;  // 3D point
using Color = Vec3;   // RGB color

#endif // VEC3_H
