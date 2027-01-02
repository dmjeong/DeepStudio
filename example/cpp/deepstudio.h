#pragma once
#if __has_include("aligner.h")
#include "aligner.h"
#endif
// The source tree also has an OpenCV classifier.h. Prefer the explicit BW8 path there.
#if __has_include("with_evision/classifier.h")
#include "with_evision/classifier.h"
#elif __has_include("onnx/include/classifier.h")
#include "onnx/include/classifier.h"
#else
#include "classifier.h"
#endif

#if __has_include("segmentation/segmenter.h")
#include "segmentation/segmenter.h"
#else
#include "segmenter.h"
#endif

// BW8 camera buffers can be passed to either model with InferEvision(roi).
namespace Deepstudio {
using cls = ::dvs_bw8::Classifier;
using seg = ::Segmenter;

inline std::shared_ptr<cls> OpenClassifier(const dvs_crypto::Package &package, const std::string &device,
                                           int cpu_threads, int requests, std::string &device_name) {
    const auto &doc = package.Config();
    if (doc.at("task") != "classify" || !doc.value("cpp_supported", false))
        throw std::invalid_argument("Expected a classification package");
    const int classes = doc.at("num_classes");
    auto net = std::make_shared<dvs_seg::Vino>(
        package.Graph(doc.at("model_path").get<std::string>()), doc.at("input_name"),
        std::vector<std::string>{doc.at("output_name").get<std::string>()}, doc.at("input_channels"),
        doc.at("input_height"), doc.at("input_width"), device, cpu_threads, requests);
    if (net->output_shapes.front() != std::vector<int64_t>{1, classes})
        throw std::invalid_argument("Classification output dimensions disagree with package");
    device_name = net->device_name;
    cls::VisitTiles tiles;
    if (doc.contains("patches")) {
        const auto &p = doc.at("patches"), &prep = doc.at("preprocessing");
        const int size = p.at("size"), overlap = p.at("overlap");
        const double scale = p.at("scale");
        if (doc.at("schema_version") != 7 || size < 32 || size > 4096 || size != doc.at("input_width") ||
            size != doc.at("input_height") || overlap != size / 4 || !(scale >= .1 && scale <= 1) ||
            p.at("version") != 1 || p.at("task") != "classify" || p.at("aggregation") != "max_logits" ||
            p.at("evaluation_unit") != "image" || prep.contains("original_size_region"))
            throw std::invalid_argument("Invalid patch classification contract");
        const auto crop = prep.value("center_crop", nlohmann::json(nullptr));
        tiles = [size, overlap, scale, crop](dvs_bw8::Image image,
                                             const std::function<void(dvs_bw8::Image)> &visit) {
            dvs_bw8::Validate(image);
            int w = crop.is_null() ? image.width : crop.at("width").get<int>();
            int h = crop.is_null() ? image.height : crop.at("height").get<int>();
            if (w < 1 || h < 1 || w > image.width || h > image.height || image.stride > INT32_MAX)
                throw std::invalid_argument("Invalid classification patch ROI");
            auto pixels = static_cast<const uint8_t *>(image.data) + ((image.height - h) / 2) * image.stride +
                          (image.width - w) / 2;
            dvs_seg::Size scaled{(std::max)(1, int(w * scale + .5)), (std::max)(1, int(h * scale + .5))};
            std::vector<float> resized;
            if (scaled.w != w || scaled.h != h) {
                dvs_seg::Lookup lut{};
                for (int i = 0; i < 256; ++i)
                    lut[0][i] = float(i);
                resized = dvs_seg::Prepare({pixels, {w, h}, 1, int(image.stride)}, 1, scaled, scaled, true, lut);
            }
            std::vector<uint8_t> tile(size_t(size) * size);
            for (int y = 0;; y = (std::min)(y + size - overlap, scaled.h - size)) {
                for (int x = 0;; x = (std::min)(x + size - overlap, scaled.w - size)) {
                    std::fill(tile.begin(), tile.end(), 114);
                    const int count = (std::min)(size, scaled.w - x);
                    for (int j = 0; j < size && j + y < scaled.h; ++j) {
                        auto dst = tile.data() + size_t(j) * size;
                        if (resized.empty())
                            std::copy_n(pixels + (j + y) * image.stride + x, count, dst);
                        else
                            std::copy_n(resized.data() + size_t(j + y) * scaled.w + x, count, dst);
                    }
                    visit({tile.data(), size, size, size_t(size)});
                    if (x + size >= scaled.w)
                        break;
                }
                if (y + size >= scaled.h)
                    break;
            }
        };
    }
    return std::make_shared<cls>(
        package,
        [net](const std::vector<float> &input, std::vector<float> &output) {
            auto lease = net->Acquire();
            auto &request = lease.Get();
            std::copy(input.begin(), input.end(), request.Input());
            std::copy_n(request.Run(), output.size(), output.data());
        },
        std::move(tiles));
}
} // namespace Deepstudio

#if __has_include(<Open_eVision.h>)
#include <Open_eVision.h>
namespace Deepstudio {
inline dvs_bw8::Image Bw8View(Euresys::Open_eVision::EROIBW8 &roi) {
    if (roi.GetBitsPerPixel() != 8 || roi.GetColPitch() != 1)
        throw std::invalid_argument("Expected a BW8 camera ROI");
    const int width = roi.GetWidth(), height = roi.GetHeight();
    if (width <= 0 || height <= 0) throw std::invalid_argument("Empty camera ROI");
    return {roi.GetImagePtr(0, 0), width, height, static_cast<size_t>(roi.GetRowPitch())};
}
}
#if __has_include("segmentation/evision_inspection.h")
#include "segmentation/evision_inspection.h"
#elif __has_include("evision_inspection.h")
#include "evision_inspection.h"
#endif
#endif

namespace Deepstudio {
inline dvs_seg::View PixelView(dvs_bw8::Image image) {
    dvs_bw8::Validate(image);
    if (image.stride > INT32_MAX) throw std::invalid_argument("BW8 row pitch exceeds the supported range");
    return {static_cast<const uint8_t*>(image.data), {image.width, image.height}, 1, static_cast<int>(image.stride)};
}
}

#include "inspection_tasks.h"
#include "inspection_models.h"
