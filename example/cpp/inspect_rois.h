#pragma once
#include "deepstudio.h"
#include <exception>

struct RoiInspection {
    dvs_bw8::Result classification;
    Deepstudio::seg::Result segmentation;
};

// Models are already loaded. The caller owns the ROI pixels until this function returns.
inline std::vector<RoiInspection> InspectRois(Deepstudio::cls &classifier, const Deepstudio::seg &segmenter,
                                      const std::vector<dvs_bw8::Image> &rois) {
    for (const auto& roi : rois) Deepstudio::PixelView(roi);
    std::vector<RoiInspection> results(rois.size());
    std::vector<std::exception_ptr> errors(rois.size() * 2);
    const auto jobs = static_cast<std::ptrdiff_t>(errors.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (std::ptrdiff_t job = 0; job < jobs; ++job) {
        const auto index = static_cast<size_t>(job / 2);
        try {
            const auto& roi = rois[index];
            if (job % 2 == 0)
                results[index].classification = classifier.InferBW8(roi.data, roi.width, roi.height, roi.stride);
            else
                results[index].segmentation = segmenter.Infer(static_cast<const uint8_t*>(roi.data),
                                                              roi.width, roi.height, 1, static_cast<int>(roi.stride));
        } catch (...) {
            errors[job] = std::current_exception();
        }
    }
    for (const auto &error : errors)
        if (error) std::rethrow_exception(error);
    return results;
}

#if __has_include(<Open_eVision.h>)
inline std::vector<RoiInspection> InspectRois(Deepstudio::cls &classifier, const Deepstudio::seg &segmenter,
    const std::vector<Euresys::Open_eVision::EROIBW8*> &rois) {
    std::vector<dvs_bw8::Image> images;
    images.reserve(rois.size());
    for (auto* roi : rois) {
        if (!roi) throw std::invalid_argument("Null ROI");
        images.push_back(Deepstudio::Bw8View(*roi));
    }
    return InspectRois(classifier, segmenter, images);
}
#endif
