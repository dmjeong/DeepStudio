#pragma once
#include <cstdint>

// Test-only stand-in for the licensed SDK's BW8 ROI accessors.
namespace Euresys { namespace Open_eVision {
class EROIBW8 {
    std::uint8_t* pixels_;
    int width_, height_, pitch_;
    void (*on_read_)();
public:
    EROIBW8(std::uint8_t* pixels, int width, int height, int pitch, void (*on_read)() = nullptr)
        : pixels_(pixels), width_(width), height_(height), pitch_(pitch), on_read_(on_read) {}
    int GetBitsPerPixel() const { return 8; }
    int GetColPitch() const { return 1; }
    int GetWidth() const { return width_; }
    int GetHeight() const { return height_; }
    int GetRowPitch() const { return pitch_; }
    std::uint8_t* GetImagePtr(int x, int y) {
        if (on_read_) on_read_();
        return pixels_ + y * pitch_ + x;
    }
};
}}
