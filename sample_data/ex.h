#pragma once
#include "deepstudio.h"
#include <iosfwd>

// The inspection program owns one CSeVision for the lifetime of its cameras.
class CSeVision : public Deepstudio::Models {
public:
    void StartFromDirectory(const std::filesystem::path& exeDir);

    struct ChipResult {
        dvs_bw8::Result classification;
        Deepstudio::seg::Result segmentation;
    };

    static void PrintDefects(const std::vector<ChipResult>& results, std::ostream& output);

#if __has_include(<Open_eVision.h>)
    std::vector<ChipResult> InspectTray(const std::vector<Euresys::Open_eVision::EROIBW8*>& rois) const;
#endif
};
