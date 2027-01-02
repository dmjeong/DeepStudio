// VS2017 15.9 x64, /std:c++17. Uses ONNX Runtime, not OpenCV.
// Run in a folder with fp32.dvsenc, model.key, roi.bw8 (one raw mono ROI).
// Edit the dimensions and byte pitch below to match the training images.
#include "aligner.h"
#include <iostream>
#include <iomanip>
#include <future>

static void Print(const Deepstudio::AlignmentResult& r) {
    std::cout << std::setprecision(10) << (r.accepted ? "OK" : "HOLD") << " score=" << r.score << "\n";
    for (size_t i = 0; i < r.points.size(); ++i) {
        const auto& p = r.points[i];
        std::cout << "P" << i+1 << " " << p.x << " " << p.y << " " << p.score
                  << " inlier=" << p.inlier << "\n";
    }
    if (!r.accepted) return; // Never apply a correction on HOLD.
    std::cout << "dx=" << r.dx << " dy=" << r.dy << " clockwise_deg=" << r.angle
              << " rms_px=" << r.rmse << "\n";
    // r.inverse maps measured coordinates back to the reference.
    const auto& m = r.inverse;
    for (const auto& p : r.points)
        if (p.inlier)
            std::cout << "reference xy " << m[0]*p.x + m[1]*p.y + m[2] << " "
                      << m[3]*p.x + m[4]*p.y + m[5] << "\n";
}

int main() {
    try {
        const int width = 224, height = 192, pitch = width;
        // Create and warm up once at startup. For clear ONNX use ("fp32.json", {}, 1).
        Deepstudio::Aligner model("fp32.dvsenc", "model.key", 1);
        std::vector<uint8_t> frame(pitch * height);
        std::ifstream input("roi.bw8", std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(frame.data()), frame.size()) || input.peek() != EOF)
            throw std::runtime_error("Expected one raw roi.bw8 matching pitch * height");
        // EROIBW8: model.InferBW8(roi.GetImagePtr(0,0), roi.GetWidth(), roi.GetHeight(), roi.GetRowPitch());
        // BGR24:   model.InferBGR(pixels, width, height, rowPitchBytes);
        const auto inspect = [&] { return model.InferBW8(frame.data(), width, height, pitch); };
        auto parallel = std::async(std::launch::async, inspect);
        const auto result = inspect();
        const auto other = parallel.get();
        if (result.accepted != other.accepted || std::abs(result.score - other.score) > 1e-5)
            throw std::runtime_error("Concurrent calls disagree");
        Print(result);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
