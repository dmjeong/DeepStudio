#include "ex.h"
#include <exception>

#if __has_include(<Open_eVision.h>)
std::vector<CSeVision::ChipResult>
CSeVision::InspectTray(const std::vector<Euresys::Open_eVision::EROIBW8*>& rois) const {
    // This shared snapshot pins both CSV slots while a new deployment is warming up.
    const auto tray = Snapshot();
    std::vector<ChipResult> results(rois.size());
    std::vector<std::exception_ptr> errors(rois.size());
    const auto count = static_cast<std::ptrdiff_t>(rois.size());
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (std::ptrdiff_t i = 0; i < count; ++i) {
        try {
            if (!rois[i]) throw std::invalid_argument("Missing tray ROI");
            results[i].classification = tray->Infer(*rois[i], 0);
            results[i].segmentation = tray->InferSeg(*rois[i], 1);
        } catch (...) {
            errors[i] = std::current_exception();
        }
    }
    for (const auto& error : errors)
        if (error) std::rethrow_exception(error);
    return results;
}
#endif
