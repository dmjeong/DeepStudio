#pragma once
#include <Open_eVision.h>
#include "segmenter.h"

// Create once when a model is selected; keep this object in your inspection class.
class SegmentationInspection {
public:
    SegmentationInspection(const char* json_utf8, Segmenter::Device device,
                   Euresys::Open_eVision::EROIBW8& representative_roi)
        : model_(json_utf8, device) {
        Inspect(representative_roi);  // Warm up before enabling the inspection trigger.
    }

    Segmenter::Result Inspect(Euresys::Open_eVision::EROIBW8& roi) const {
        return model_.Infer(static_cast<const uint8_t*>(roi.GetImagePtr(0, 0)), roi.GetWidth(), roi.GetHeight(),
                            1, roi.GetRowPitch());
    }
private:
    Segmenter model_;
};

using DinoInspection = SegmentationInspection;  // Existing inspection integrations.
