#include "segmenter.h"
#include "../example_paths.h"
#include "demo_png.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <limits>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static std::unique_ptr<Segmenter> LoadModel(const std::filesystem::path& dir, Segmenter::Device device) {
    const auto package = dir / "model" / "model.dvsenc";
    if (std::filesystem::exists(package)) {
        const dvs_crypto::ScopedKey key(dir / "model.key");
        return std::make_unique<Segmenter>(package, key.value, device, 4, 1);
    }
    const auto json = (dir / "model" / "model.json").u8string();
    return std::make_unique<Segmenter>(json.c_str(), device, 4, 1);
}

int main() {
    try {
        const auto dir = example::ExecutableDirectory();
        std::string device;
        if (!(std::ifstream(dir / "device.txt") >> device) || (device != "GPU" && device != "CPU"))
            throw std::runtime_error("Set device.txt beside the executable to CPU or GPU.");
        std::cout << "OpenVINO " << device << " | " << dir.u8string() << std::endl;
        demo::Png png;
        const auto image = png.Read(dir / "image.png");
        const auto start = Clock::now();
        auto model = LoadModel(dir, device == "GPU" ? Segmenter::Device::GPU : Segmenter::Device::CPU);
        const auto loaded = Clock::now();
        model->Infer(image.bgr.data(), image.width, image.height, 3, image.width * 3); // startup warm-up
        const auto ready = Clock::now();

        // In the camera loop only this call is needed. The result owns the mask.
        const auto result = model->Infer(image.bgr.data(), image.width, image.height, 3, image.width * 3);
        const auto finished = Clock::now();
        if (result->mask_width != image.width || result->mask_height != image.height)
            throw std::runtime_error("Mask and original image size differ.");
        std::cout << "decision=" << (result->has_defect ? "NG" : "OK") << " class_id=" << result->class_id
                  << " class_name=" << result->class_name << " confidence=" << result->confidence
                  << " defects=" << result->defects.size() << '\n';
        for (const auto &defect : result->defects)
            std::cout << "defect class_id=" << defect.class_id << " class_name=" << defect.class_name
                      << " area=" << defect.area << " confidence=" << defect.confidence << '\n';
        png.Write(dir / "mask_ids.png", image.width, image.height, 1, result->mask);
        auto overlay = image.bgr;
        const uint8_t palette[][3] = {{0, 120, 255}, {255, 170, 0}, {100, 255, 70}, {180, 60, 240}};
        std::vector<size_t> pixels(result->mask_classes);
        for (size_t i = 0; i < result->storage.size(); ++i) {
            unsigned id = result->mask[i];
            ++pixels.at(id);
            if (!id)
                continue;
            for (int c = 0; c < 3; ++c)
                overlay[3 * i + c] = (overlay[3 * i + c] + palette[(id - 1) % 4][c]) / 2;
        }
        png.Write(dir / "overlay.png", image.width, image.height, 3, overlay.data());
        using Ms = std::chrono::duration<double, std::milli>;
        std::cout << "runtime " << model->RuntimeDetails() << '\n';
        std::cout << "load_ms=" << Ms(loaded - start).count() << " warmup_ms=" << Ms(ready - loaded).count()
                  << " frame_ms=" << Ms(finished - ready).count() << " preprocess_ms=" << result->preprocess_ms
                  << " model_ms=" << result->model_ms << " postprocess_ms=" << result->postprocess_ms
                  << " wait_ms=" << result->request_wait_ms << " model_calls=" << result->model_calls
                  << " roi=" << result->roi_size.w << 'x' << result->roi_size.h
                  << " input=" << result->model_input_size.w << 'x' << result->model_input_size.h << '\n';
        for (size_t id = 0; id < pixels.size(); ++id)
            std::cout << "class_id=" << id << " pixels=" << pixels[id] << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
