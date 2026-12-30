// Exercises the same OpenMP helper and public headers that ship to VS2017 consumers.
enum InspectionColor { GRAY = 37 };
#include "inspect_rois.h"
static_assert(GRAY == 37, "The public headers must preserve the inspection application's color enum");
#include <iostream>

#ifndef _OPENMP
#error Build this regression with OpenMP enabled
#endif

struct CameraRoi {
    int width, height, pitch;
    std::vector<uint8_t> pixels;
    int GetWidth() const { return width; }
    int GetHeight() const { return height; }
    int GetRowPitch() const { return pitch; }
    int GetColPitch() const { return 1; }
    int GetBitsPerPixel() const { return 8; }
    const uint8_t *GetImagePtr(int x, int y) const { return pixels.data() + y * pitch + x; }
};

// Exercise the native request pool independently of OS scheduling. A second caller
// must be able to hold and run its own request while the first still owns its logits.
static void CheckRequests(const std::filesystem::path &manifest) {
    std::ifstream stream(manifest);
    const auto doc = nlohmann::json::parse(stream);
    const int c = doc.at("input_channels"), h = doc.at("input_height"), w = doc.at("input_width");
    dvs_seg::Vino net(manifest.parent_path() / std::filesystem::u8path(doc.at("model_path").get<std::string>()),
                      doc.at("input_name"), doc.at("output_name"), c, h, w, doc.at("num_classes"), false, 4, 2);
    auto first = net.Acquire();
    auto second = net.Acquire();
    auto *a = first.Get().Input(), *b = second.Get().Input();
    if (a == b) throw std::runtime_error("Requests share an input buffer");
    std::fill_n(a, c * h * w, 0.f);
    std::fill_n(b, c * h * w, 1.f);
    const float *first_logits = first.Get().Run();
    if (first_logits == second.Get().Run()) throw std::runtime_error("Requests share an output buffer");
}

int main(int argc, char **argv) {
    try {
        if (argc != 3 && argc != 4) throw std::invalid_argument("Expected classification and segmentation JSON paths");
        int workers = 0;
#pragma omp parallel reduction(+:workers)
        { ++workers; }
        if (workers < 2) throw std::runtime_error("Expected multiple OpenMP workers");
        CheckRequests(std::filesystem::u8path(argv[2]));
        Deepstudio::cls classifier(std::filesystem::u8path(argv[1]));
        Deepstudio::seg segmenter(argv[2], Deepstudio::seg::Device::CPU, 4, 2, argc == 4 ? argv[3] : "openvino");
        std::vector<CameraRoi> frames;
        std::vector<RoiInspection> serial;
        for (int k = 0; k < 8; ++k) {
            CameraRoi frame{64, 48, 69 + k, {}};
            frame.pixels.assign(frame.pitch * frame.height, 196);
            for (int y = 0; y < frame.height; ++y)
                for (int x = 0; x < frame.width; ++x)
                    frame.pixels[y * frame.pitch + x] = (k == 7 || x < k * 5 + y / 4) ? 255 : 0;
            serial.push_back({classifier.InferEvision(frame), segmenter.InferEvision(frame)});
            frames.push_back(std::move(frame));
        }
        if (serial.front().classification.class_id == serial.back().classification.class_id ||
            serial.front().segmentation->storage == serial.back().segmentation->storage)
            throw std::runtime_error("Test models must distinguish the inputs");
        for (int round = 0; round < 4; ++round) {
            std::vector<dvs_bw8::Image> rois;
            for (int i = 0; i < 32; ++i) {
                const auto& frame = frames[(i + round) % frames.size()];
                rois.push_back({frame.pixels.data(), frame.width, frame.height, size_t(frame.pitch)});
            }
            const auto results = InspectRois(classifier, segmenter, rois);
            for (size_t i = 0; i < results.size(); ++i) {
                const auto &a = results[i], &b = serial[(i + round) % frames.size()];
                if (a.classification.class_id != b.classification.class_id ||
                    a.classification.probabilities != b.classification.probabilities ||
                    a.segmentation->mask_width != b.segmentation->mask_width ||
                    a.segmentation->mask_height != b.segmentation->mask_height ||
                    a.segmentation->has_defect != b.segmentation->has_defect ||
                    a.segmentation->class_name != b.segmentation->class_name ||
                    a.segmentation->confidence != b.segmentation->confidence ||
                    a.segmentation->defects.size() != b.segmentation->defects.size() ||
                    a.segmentation->storage != b.segmentation->storage)
                    throw std::runtime_error("Parallel output differs from serial output");
            }
        }
        std::cout << "128 parallel ROI pairs matched serial probabilities and masks\n";
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
