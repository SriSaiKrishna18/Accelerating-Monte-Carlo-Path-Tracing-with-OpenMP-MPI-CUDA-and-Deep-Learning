#ifndef PPM_WRITER_H
#define PPM_WRITER_H

#include "math/vec3.h"
#include <vector>
#include <string>

/**
 * @brief Write image data to PPM file format
 * 
 * PPM is a simple, portable image format that's easy to read/write.
 * Perfect for debugging and as input to the AI denoising module.
 */
class PPMWriter {
public:
    /**
     * @brief Write RGB image to PPM file
     * 
     * @param filename Output filename (should end in .ppm)
     * @param pixels Flat array of pixel colors (row-major, top to bottom)
     * @param width Image width
     * @param height Image height
     * @return true if successful
     */
    static bool write(const std::string& filename, 
                      const std::vector<Color>& pixels, 
                      int width, int height);

    /**
     * @brief Write RGB image to raw binary PPM (P6 format)
     * 
     * More efficient than text-based P3 format.
     */
    static bool write_binary(const std::string& filename,
                             const std::vector<Color>& pixels,
                             int width, int height);
};

#endif // PPM_WRITER_H
