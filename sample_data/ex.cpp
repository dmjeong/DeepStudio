#include "ex.h"
#include <exception>
#include <ostream>

void CSeVision::StartFromDirectory(const std::filesystem::path& exeDir) {
    std::string error;
    if (!InitializeModel(exeDir / "models.csv", "models", "inspection.key", error))
        throw std::runtime_error(error);
    StartWatching();
}

#if __has_include(<Open_eVision.h>)
std::vector<CSeVision::ChipResult>
CSeVision::InspectTray(const std::vector<Euresys::Open_eVision::EROIBW8*>& rois) const {
    // This shared snapshot pins both CSV slots while a new deployment is warming up.
    const auto tray = Snapshot();
    std::vector<ChipResult> results(rois.size());
    std::vector<std::exception_ptr> errors(rois.size());
    const auto count = static_cast<std::ptrdiff_t>(rois.size());
#ifdef _OPENMP
    // With one ROI, leave the CPU threads available to the model runtime.
#pragma omp parallel for if(count > 1)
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

// Call after InspectTray returns, e.g. vision.PrintDefects(results, std::cout).
void CSeVision::PrintDefects(const std::vector<ChipResult>& results, std::ostream& output) {
    for (std::size_t chip = 0; chip < results.size(); ++chip) {
        const auto& seg = results[chip].segmentation;
        if (!seg) throw std::logic_error("Missing segmentation result");
        for (const auto& defect : seg->defects) {
            output << "chip=" << chip + 1 << " class=" << defect.class_name
                   << " score=" << defect.confidence * 100.0f << "%"
                   << " area=" << defect.area << "px"
                   << " x=" << defect.x << " y=" << defect.y
                   << " width=" << defect.width << " height=" << defect.height << '\n';
        }
    }
}
