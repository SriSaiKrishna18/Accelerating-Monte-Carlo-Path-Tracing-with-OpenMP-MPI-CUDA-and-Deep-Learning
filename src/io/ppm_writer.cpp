#include "ppm_writer.h"
#include <fstream>
#include <iostream>
#include <algorithm>

// GCC 8.1 MinGW compat: std::clamp may not be available
static inline double clamp01(double v) {
    return std::min(1.0, std::max(0.0, v));
}

bool PPMWriter::write(const std::string& filename,
                      const std::vector<Color>& pixels,
                      int width, int height) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file for writing: " << filename << std::endl;
        return false;
    }
    
    // PPM header (P3 = ASCII RGB)
    file << "P3\n";
    file << width << " " << height << "\n";
    file << "255\n";  // Max color value
    
    // Write pixel data
    for (size_t i = 0; i < pixels.size(); ++i) {
        const Color& c = pixels[i];
        
        // Clamp to [0, 1] and convert to [0, 255]
        int r = static_cast<int>(255.999 * clamp01(c.x));
        int g = static_cast<int>(255.999 * clamp01(c.y));
        int b = static_cast<int>(255.999 * clamp01(c.z));
        
        file << r << " " << g << " " << b << "\n";
    }
    
    file.close();
    std::cout << "Image saved to: " << filename << std::endl;
    return true;
}

bool PPMWriter::write_binary(const std::string& filename,
                             const std::vector<Color>& pixels,
                             int width, int height) {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file for writing: " << filename << std::endl;
        return false;
    }
    
    // PPM header (P6 = binary RGB)
    file << "P6\n";
    file << width << " " << height << "\n";
    file << "255\n";
    
    // Write binary pixel data
    for (const Color& c : pixels) {
        unsigned char r = static_cast<unsigned char>(255.999 * clamp01(c.x));
        unsigned char g = static_cast<unsigned char>(255.999 * clamp01(c.y));
        unsigned char b = static_cast<unsigned char>(255.999 * clamp01(c.z));
        
        file.put(r);
        file.put(g);
        file.put(b);
    }
    
    file.close();
    std::cout << "Image saved to: " << filename << " (binary)" << std::endl;
    return true;
}
