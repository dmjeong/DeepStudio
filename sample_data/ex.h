#pragma once
#include "deepstudio.h"
#if __has_include("with_evision/csv_model_manager.h")
#include "with_evision/csv_model_manager.h"
#else
#include "csv_model_manager.h"
#endif
#include <atomic>
#include <map>
#include <memory>
#include <mutex>

// Standalone declaration. If your project already declares CSeVision, merge these
// members into that declaration and have ex.cpp include your project's header.
class CSeVision {
public:
    bool InitializeModel(const std::filesystem::path& csv, const std::filesystem::path& modelDirectory,
                         const std::filesystem::path& keyFile, std::string& error);
    bool ChangeModel(std::string& error);

    // Take one snapshot before the OpenMP loop to use the same model for the whole tray.
    std::shared_ptr<Deepstudio::cls> ClassifierSnapshot(int index = 0) const;
    std::shared_ptr<Deepstudio::seg> SegmenterSnapshot(int index = 1) const;

    template<class BW8Image> dvs_bw8::Result Infer(BW8Image& roi, int index = 0) const {
        return ClassifierSnapshot(index)->InferEvision(roi);
    }
    // Original call signature. A Context created before a model change cannot be
    // passed to the new model. Infer(roi) borrows a workspace from the live model.
    template<class BW8Image> dvs_bw8::Result Infer(Deepstudio::cls::Context&, BW8Image& roi) const {
        return Infer(roi);
    }
    template<class BW8Image> Deepstudio::seg::Result InferSeg(BW8Image& roi, int index = 1) const {
        return SegmenterSnapshot(index)->InferEvision(roi);
    }

    // For existing code that uses atomic_load(&thd_classifiers.at(index)).
    // Indices are fixed after initialization. Access the pointers atomically.
    std::map<int, std::shared_ptr<Deepstudio::cls>> thd_classifiers;
    std::map<int, std::shared_ptr<Deepstudio::seg>> thd_segmenters;

private:
    std::atomic<bool> initialized_{false};
    std::filesystem::path csv_, directory_, key_;
    dvs_bw8::filename_csv_detail::Specs applied_;
    // One retired model per index, kept until its last inspection releases it.
    std::map<int, std::shared_ptr<void>> retired_;
    std::mutex change_mutex_;
};
