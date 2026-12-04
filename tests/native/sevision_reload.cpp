// Compile the same ex.h/ex.cpp consumed by the inspection application.
#define GRAY 73
#include "ex.h"
static_assert(GRAY == 73, "The flat SDK headers must preserve the inspection application's GRAY macro");
#undef GRAY
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>

#ifndef _OPENMP
#error This test requires OpenMP
#endif

namespace {
namespace fs = std::filesystem;

struct CameraRoi {
    std::array<uint8_t, 37 * 32> pixels{};
    CameraRoi() {
        for (int y = 0; y < GetHeight(); ++y) std::fill_n(pixels.data() + y * GetRowPitch(), GetWidth(), 255);
    }
    int GetWidth() const { return 32; }
    int GetHeight() const { return 32; }
    int GetRowPitch() const { return 37; }
    int GetColPitch() const { return 1; }
    int GetBitsPerPixel() const { return 8; }
    const uint8_t* GetImagePtr(int x, int y) const { return pixels.data() + y * GetRowPitch() + x; }
};

void Require(bool value, const std::string& message) {
    if (!value) throw std::runtime_error(message);
}

void WriteCsv(const fs::path& csv, int cls_hour, int seg_hour, bool encrypted_seg = true) {
    std::ofstream out(csv);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << "index,camtype,task,name\n";
    if (cls_hour) out << "0,TOP,classify,sevision_ai_261126_" << cls_hour << "H.dvsenc\n";
    out << "1,TOP,segment,sevision_seg_261126_" << seg_hour << (encrypted_seg ? "H.dvsenc\n" : "H.json\n");
    out.close();
}

int MaskId(const Deepstudio::seg::Result& result) {
    Require(result && result->mask_width == 32 && result->mask_height == 32 && result->storage.size() == 32 * 32,
            "Invalid mask dimensions");
    const int id = result->storage.front();
    Require((id == 0 || id == 1) && std::all_of(result->storage.begin(), result->storage.end(),
            [id](uint8_t value) { return value == id; }), "Mixed mask pixels for a white ROI");
    Require(result->has_defect == (id == 1) && result->class_id == id &&
            result->class_name == (id ? "Class 1" : "background") &&
            std::abs(result->confidence - (id ? 0.7311f : 0.f)) < 0.00001f &&
            result->defects.size() == static_cast<size_t>(id), "Incorrect verdict after InferSeg");
    return id;
}

void CheckUpdate(CSeVision& vision) {
    std::string error;
    if (!vision.ChangeModel(error)) throw std::runtime_error(error);
}

void TestMixedModels() {
    const fs::path csv = "models.csv", directory = "models", key = "example-only.key";
    std::string error;
    CSeVision vision;
    WriteCsv("bad-start.csv", 16, 18);
    Require(!vision.InitializeModel("bad-start.csv", directory, key, error) && !error.empty(),
            "Startup accepted a corrupt segmentation graph");
    Require(vision.thd_classifiers.empty() && vision.thd_segmenters.empty(), "Startup published partial models");

    if (!vision.InitializeModel(csv, directory, key, error)) throw std::runtime_error(error);
    CameraRoi frame;
    auto old_cls = vision.ClassifierSnapshot(0);
    auto old_seg = vision.SegmenterSnapshot(1);
    std::weak_ptr<Deepstudio::seg> retired_seg = old_seg;
    auto old_context = old_cls->CreateContext();
    Require(vision.Infer(frame).class_name == "white_v1" && MaskId(vision.InferSeg(frame)) == 1,
            "Initial mixed CSV routed the ROI incorrectly");
    CheckUpdate(vision);
    Require(old_cls == vision.ClassifierSnapshot(0) && old_seg == vision.SegmenterSnapshot(1),
            "Unchanged CSV reloaded a model");

    WriteCsv(csv, 17, 17);
    bool changed = false;
    int workers = 0, failures = 0;
#pragma omp parallel num_threads(4) reduction(+:workers,failures)
    {
        ++workers;
        // Each worker holds its tray snapshot while one worker publishes the replacements.
        auto tray_cls = vision.ClassifierSnapshot(0);
        auto tray_seg = vision.SegmenterSnapshot(1);
#pragma omp barrier
#pragma omp single nowait
        { changed = vision.ChangeModel(error); }
        try {
            for (int i = 0; i < 8; ++i) {
                Require(tray_cls->InferEvision(frame).class_name == "white_v1" && MaskId(tray_seg->InferEvision(frame)) == 1,
                        "In-flight tray changed model");
                const auto name = vision.Infer(frame).class_name;
                Require(name == "white_v1" || name == "white_v2", "Invalid live classification");
                MaskId(vision.InferSeg(frame));
            }
        } catch (const std::exception&) { ++failures; }
    }
    Require(changed, error);
    Require(workers > 1 && !failures, "Concurrent tray inspection failed");
    Require(vision.Infer(*old_context, frame).class_name == "white_v2" && MaskId(vision.InferSeg(frame)) == 0,
            "Live methods failed to use the replacement models");
    Require(old_cls->InferEvision(frame).class_name == "white_v1" && MaskId(old_seg->InferEvision(frame)) == 1,
            "Old snapshots are no longer usable");

    const auto active_seg = vision.SegmenterSnapshot(1);
    WriteCsv(csv, 16, 16);
    CheckUpdate(vision);
    Require(vision.Infer(frame).class_name == "white_v2" && vision.SegmenterSnapshot(1) == active_seg,
            "Downgrade applied");
    WriteCsv(csv, 17, 18);
    CheckUpdate(vision); // The first tray still holds the retired segmenter.
    Require(vision.SegmenterSnapshot(1) == active_seg, "Loaded a third generation while a tray held the first");
    old_seg.reset();
    Require(!vision.ChangeModel(error) && !error.empty(), "Reload accepted a corrupt graph");
    Require(retired_seg.expired() && vision.SegmenterSnapshot(1) == active_seg && MaskId(vision.InferSeg(frame)) == 0,
            "Failed load lost the active or retained the retired model");
    const auto graph = directory / "sevision_seg_261126_18H.dvsenc";
    fs::copy_file(directory / "nonfinite.dvsenc", graph, fs::copy_options::overwrite_existing);
    Require(!vision.ChangeModel(error) && error.find("warmup") != std::string::npos &&
            vision.SegmenterSnapshot(1) == active_seg, "A shadow model with nonfinite logits passed warmup");
    fs::copy_file(directory / "repaired.dvsenc", graph, fs::copy_options::overwrite_existing);
    const auto active_cls = vision.ClassifierSnapshot(0);
    CheckUpdate(vision); // Same CSV and filename, repaired ONNX.
    Require(vision.ClassifierSnapshot(0) == active_cls && MaskId(vision.InferSeg(frame)) == 1,
            "Segmentation-only repair failed or reloaded classification");
}

void TestSegmentationOnly() {
    CSeVision vision;
    std::string error;
    CameraRoi frame;
    WriteCsv("seg-only.csv", 0, 16);
    Require(!vision.InitializeModel("seg-only.csv", "models", {}, error), "Encrypted seg opened without a key");
    Require(!vision.InitializeModel("seg-only.csv", "models", "wrong.key", error), "Encrypted seg opened with wrong key");
    WriteCsv("seg-only.csv", 0, 16, false);
    if (!vision.InitializeModel("seg-only.csv", "plain", {}, error)) throw std::runtime_error(error);
    Require(MaskId(vision.InferSeg(frame)) == 1, "Segmentation-only startup failed");
    WriteCsv("seg-only.csv", 0, 17, false);
    CheckUpdate(vision);
    Require(MaskId(vision.InferSeg(frame)) == 0, "Segmentation-only reload failed");
}
} // namespace

int main() {
    try {
        TestMixedModels();
        TestSegmentationOnly();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
