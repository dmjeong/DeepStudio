#include "segmenter.h"
#include "../example_paths.h"
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

static cv::Mat ReadImage(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("Cannot open " + path.u8string());
    const std::vector<uint8_t> bytes(std::istreambuf_iterator<char>(file), {});
    cv::Mat image = cv::imdecode(bytes, cv::IMREAD_COLOR);
    if (image.empty()) throw std::runtime_error("Cannot decode " + path.u8string());
    return image;
}

static void WritePng(const fs::path& path, const cv::Mat& image) {
    std::vector<uint8_t> bytes;
    if (!cv::imencode(".png", image, bytes))
        throw std::runtime_error("PNG encoding failed");
    std::ofstream output(path, std::ios::binary);
    if (!output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size()))
        throw std::runtime_error("Cannot write " + path.u8string());
}

int main() {
    try {
        const auto dir = example::ExecutableDirectory();
        std::string device;
        if (!(std::ifstream(dir / "device.txt") >> device) || (device != "GPU" && device != "CPU"))
            throw std::runtime_error("Set device.txt beside the executable to CPU or GPU.");
        std::cout << "OpenVINO " << device << " | " << dir.u8string() << std::endl;
        const auto image = ReadImage(dir / "image.png");
        if (image.step[0] > std::numeric_limits<int>::max()) throw std::runtime_error("Row too wide.");
        const int pitch = static_cast<int>(image.step[0]);
        const auto start = Clock::now();
        Segmenter model((dir / "model" / "model.json").u8string().c_str(),
                        device == "GPU" ? Segmenter::Device::GPU : Segmenter::Device::CPU);
        const auto loaded = Clock::now();
        model.Infer(image.data, image.cols, image.rows, image.channels(), pitch);  // startup warm-up
        const auto ready = Clock::now();

        // In the camera loop only this call is needed. The result owns the mask.
        const auto result = model.Infer(image.data, image.cols, image.rows, image.channels(), pitch);
        const auto finished = Clock::now();
        cv::Mat mask(result->mask_height, result->mask_width, CV_8UC1, result->mask, result->mask_stride_bytes);
        if (mask.size() != image.size()) throw std::runtime_error("Mask and original image size differ.");
        WritePng(dir / "mask_ids.png", mask);
        cv::Mat overlay = image.clone();
        const cv::Vec3b palette[] = {{0, 120, 255}, {255, 170, 0}, {100, 255, 70}, {180, 60, 240}};
        std::vector<size_t> pixels(result->mask_classes);
        for (int y = 0; y < mask.rows; ++y) {
            const auto* ids = mask.ptr<uint8_t>(y);
            auto* row = overlay.ptr<cv::Vec3b>(y);
            for (int x = 0; x < mask.cols; ++x) {
                unsigned id = ids[x];
                ++pixels.at(id);
                if (id == 0) continue;
                const auto& color = palette[(id - 1) % 4];
                for (int c = 0; c < 3; ++c) row[x][c] = (row[x][c] + color[c]) / 2;
            }
        }
        WritePng(dir / "overlay.png", overlay);
        using Ms = std::chrono::duration<double, std::milli>;
        std::cout << "load_ms=" << Ms(loaded-start).count() << " warmup_ms=" << Ms(ready-loaded).count()
                  << " frame_ms=" << Ms(finished-ready).count() << " preprocess_ms=" << result->preprocess_ms
                  << " model_ms=" << result->model_ms << " postprocess_ms=" << result->postprocess_ms << '\n';
        for (size_t id = 0; id < pixels.size(); ++id)
            std::cout << "class_id=" << id << " pixels=" << pixels[id] << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
