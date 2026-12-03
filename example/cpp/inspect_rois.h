#pragma once
#include "deepstudio.h"
#include <exception>

struct RoiInspection {
    dvs_bw8::Result classification;
    Deepstudio::seg::Result segmentation;
};

// Models are already loaded. The caller owns the ROI pixels until this function returns.
template<class BW8Image>
std::vector<RoiInspection> InspectRois(Deepstudio::cls &classifier, const Deepstudio::seg &segmenter,
                                      const std::vector<BW8Image *> &rois) {
    for (auto *roi : rois)
        if (!roi)
            throw std::invalid_argument("Null ROI");
    std::vector<RoiInspection> results(rois.size());
    std::vector<std::exception_ptr> errors(rois.size() * 2);
    const auto jobs = static_cast<std::ptrdiff_t>(errors.size());
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (std::ptrdiff_t job = 0; job < jobs; ++job) {
        const auto index = static_cast<size_t>(job / 2);
        try {
            if (job % 2 == 0)
                results[index].classification = classifier.InferEvision(*rois[index]);
            else
                results[index].segmentation = segmenter.InferEvision(*rois[index]);
        } catch (...) {
            errors[job] = std::current_exception();
        }
    }
    for (const auto &error : errors)
        if (error) std::rethrow_exception(error);
    return results;
}
