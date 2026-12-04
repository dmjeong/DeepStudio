#pragma once
#include "deepstudio.h"

// The inspection program owns one CSeVision for the lifetime of its cameras.
class CSeVision : public Deepstudio::Models {
public:
#if __has_include(<Open_eVision.h>)
    struct ChipResult {
        dvs_bw8::Result classification;
        Deepstudio::seg::Result segmentation;
    };

    std::vector<ChipResult> InspectTray(const std::vector<Euresys::Open_eVision::EROIBW8*>& rois) const;
#endif
};
