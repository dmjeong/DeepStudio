// Compile the same ex.h/ex.cpp consumed by the inspection application.
#define GRAY 73
#include "../../sample_data/ex.h"
static_assert(GRAY == 73, "The flat SDK headers must preserve the inspection application's GRAY macro");
#undef GRAY
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <sstream>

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
    operator dvs_bw8::Image() const { return {pixels.data(), GetWidth(), GetHeight(), size_t(GetRowPitch())}; }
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

void CheckUpdate(Deepstudio::Models& vision) {
    std::string error;
    if (!vision.ChangeModel(error)) throw std::runtime_error(error);
}

void CheckSegStreams(const Deepstudio::seg& model, int expected) {
    const auto count = std::to_string(expected);
    const auto runtime = model.RuntimeDetails();
    Require(runtime.find(" streams=" + count + " requested_threads=4 requests=" + count + " ") !=
            std::string::npos, "Segmentation did not apply the requested runtime settings: " + runtime);
}

void TestMixedModels() {
    const fs::path csv = "models.csv", directory = "models", key = "example-only.key";
    std::string error;
    CSeVision vision;
    WriteCsv("bad-start.csv", 16, 18);
    Require(!vision.InitializeModel("bad-start.csv", directory, key, error) && !error.empty(),
            "Startup accepted a corrupt segmentation graph");
    Require(vision.thd_classifiers.empty() && vision.thd_segmenters.empty(), "Startup published partial models");

    fs::copy_file(key, "inspection.key");
    vision.StartFromDirectory(fs::current_path());
    vision.StopWatching(); // The remaining checks trigger reloads explicitly.
    CameraRoi frame;
    auto old_cls = vision.ClassifierSnapshot(0);
    auto old_seg = vision.SegmenterSnapshot(1);
    Require(old_seg->DeviceName() == "ONNX Runtime CPU", "The shipped example did not start segmentation in ONNX Runtime");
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

void TestWatchedDeployment() {
    const fs::path csv = "watch.csv";
    auto write = [&](int hour, const std::string &key, int requests) {
        const fs::path staged = "watch.next";
        {
            std::ofstream out(staged);
            out.exceptions(std::ios::failbit | std::ios::badbit);
            out << "index,camtype,task,name,device,threads,requests,key\n"
                << "0,TOP,classify,sevision_ai_261126_" << hour << "H.dvsenc,CPU,1,2,example-only.key\n"
                << "1,TOP,segment,sevision_seg_261126_" << hour << "H.dvsenc,CPU,4," << requests << "," << key << "\n";
        }
        // The watcher runs throughout this update, including temporary file absence.
        fs::remove(csv);
        fs::rename(staged, csv);
    };
    write(16, "example-only.key", 2);
    Deepstudio::Models vision;
    std::string error;
    if (!vision.InitializeModel(csv, "models", {}, error)) throw std::runtime_error(error);
    auto tray = vision.Snapshot();
    CheckSegStreams(*tray->segmenters.at(1), 2);
    CameraRoi frame;
    write(17, "wrong.key", 1);
    Require(!vision.ChangeModel(error) && vision.Snapshot() == tray, "Invalid second slot published a partial table");
    vision.StartWatching(std::chrono::milliseconds(20));
    write(17, "example-only.key", 1);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (vision.Snapshot() == tray && std::chrono::steady_clock::now() < deadline)
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    vision.StopWatching();
    CheckSegStreams(*vision.SegmenterSnapshot(1), 1);
    CheckSegStreams(*tray->segmenters.at(1), 2);
    Require(vision.Infer(frame).class_name == "white_v2" && MaskId(vision.InferSeg(frame)) == 0,
            "CSV watcher failed to publish complete replacements");
    Require(tray->Infer(frame).class_name == "white_v1" && MaskId(tray->InferSeg(frame)) == 1,
            "Old tray used mixed generations");
    {
        std::ofstream out(csv);
        out << "index,camtype,task,name,device,requests,key\n"
            << "0,TOP,classify,sevision_ai_261126_17H.dvsenc,GPU.999,1,example-only.key\n"
            << "1,TOP,segment,sevision_seg_261126_17H.dvsenc,CPU,1,example-only.key\n";
    }
    Require(tray->ModelName(0)=="sevision_ai_261126_16H.dvsenc" && vision.Snapshot()->ModelName(0)=="sevision_ai_261126_17H.dvsenc","Incorrect tray model identity");
    tray.reset();
    const auto live=vision.Snapshot();
    Require(!vision.ChangeModel(error) && vision.Snapshot()==live && error.find("GPU.999")!=std::string::npos,
            "A GPU reload failure displaced live models");
    write(17, "example-only.key", 1);
    CheckUpdate(vision);
    Require(vision.Snapshot()==live,"Reverting to the applied CSV reloaded models");

    write(17, "example-only.key", 2);
    CheckUpdate(vision);
    Require(vision.Snapshot() != live && vision.Snapshot()->ModelName(1) == live->ModelName(1) &&
            vision.ClassifierSnapshot(0) == live->classifiers.at(0), "Stream-only update reloaded the wrong models");
    CheckSegStreams(*vision.SegmenterSnapshot(1), 2);
    CheckSegStreams(*live->segmenters.at(1), 1);
}

void TestAllTasks() {
    {
        std::ofstream out("all.csv");
        out << "index,camtype,task,name,device,requests\n"
            << "0,TOP,classify,patchcls_261126_16H.dvsenc,CPU,2\n"
            << "1,TOP,segment,sevision_seg_261126_16H.dvsenc,CPU,2\n"
            << "2,TOP,detect,objects_261126_16H.dvsenc,CPU,2\n"
            << "3,TOP,anomaly,distance_261126_16H.dvsenc,CPU,2\n"
            << "4,TOP,segment,prompt_261126_16H.dvsenc,CPU,2\n"
            << "5,TOP,detect,queries_261126_16H.dvsenc,CPU,2\n"
            << "6,TOP,anomaly,tiled_261126_16H.dvsenc,CPU,2\n"
            << "7,TOP,detect,pixels_261126_16H.dvsenc,CPU,2\n";
    }
    Deepstudio::Models models;
    std::string error;
    if (!models.InitializeModel("all.csv","models","example-only.key",error)) throw std::runtime_error(error);
    auto tray = models.Snapshot();
    for (int i=0;i<5;++i) Require(!tray->DeviceName(i).empty(),"Missing OpenVINO device name");
    struct WideRoi : CameraRoi {
        std::array<uint8_t,64*32> wide{};
        int GetWidth() const { return 64; }
        int GetRowPitch() const { return 64; }
        const uint8_t* GetImagePtr(int x, int y) const { return wide.data()+64*y+x; }
        operator dvs_bw8::Image() const { return {wide.data(), GetWidth(), GetHeight(), size_t(GetRowPitch())}; }
    } wide;
    wide.wide.back()=255;
    const auto pooled=tray->Infer(wide);
    Require(pooled.class_name=="bright" && std::abs(pooled.confidence-.731059f)<.00001f,"Patch classifier missed the last tile");
    auto tiles=tray->InferAnomaly(wide,6);
    Require(tiles.has_defect && tiles.map.back()==1.f && tiles.map.front()==0.f && tiles.score==1.f,"Anomaly tile restoration");
    auto b=tray->InferDetect(wide,7);
    Require(b.detections.size()==1 && b.class_name=="crack" && std::abs(b.detections[0].x2-28.f)<.001f &&
            std::abs(b.detections[0].y2-32.f)<.001f,"Letterbox boxes were not restored to original ROI pixels");
    int failures = 0;
#pragma omp parallel for num_threads(4) reduction(+:failures)
    for (int slot=0;slot<16;++slot) {
        try {
            CameraRoi roi;
            if (slot%2) roi.pixels.fill(0);
            auto boxes = tray->InferDetect(roi,2);
            auto native=tray->InferDetect(roi,5);
            Require(native.class_name==boxes.class_name && native.detections.size()==3,"Native DETR output order");
            auto anomaly = tray->InferAnomaly(roi,3);
            auto cls = tray->Infer(roi);
            auto seg = tray->InferSeg(roi);
            Require(boxes.has_defect && boxes.class_name=="crack" && boxes.confidence==boxes.detections.front().confidence,
                    "Wrong representative detection");
            Require(boxes.detections.size()==3 && boxes.detections[0].class_name=="crack" &&
                    boxes.detections[1].class_name=="FM" && boxes.detections[1].Area()>boxes.detections[2].Area(),
                    "Detection score/area order");
            Require(anomaly.has_defect==(slot%2==0) && anomaly.score==(slot%2 ? 0.f : 1.f) &&
                    anomaly.map.front()==anomaly.score && anomaly.map.size()==32*32, "Anomaly raw score/map");
            Require(cls.ranked_classes.front().class_id==cls.class_id && cls.ranked_classes.back().confidence<=cls.confidence,
                    "Classification ranking disagrees with probabilities");
            roi.pixels.fill(0);
            if (slot%2==0) roi.pixels[10*37+15]=255;
            auto prompt=tray->InferSeg(roi,4);
            Require(seg->model_calls == 1 && seg->roi_size.w == 32 && seg->model_input_size.w == 32,
                    "Dense segmentation workload metadata");
            Require(prompt->model_calls >= 2 && prompt->model_calls <= 257 &&
                    prompt->model_ms + prompt->request_wait_ms <= prompt->total_ms,
                    "SAM2 encoder and decoder run timing");
            Require(prompt->has_defect==(slot%2==0),"Prompt segmentation leaked data between ROIs");
            if (prompt->has_defect) {
                const auto& defect=prompt->defects.front();
                Require(defect.x==15 && defect.y==10 && defect.width==1 && defect.height==1 && defect.area==1 &&
                        defect.class_name=="foreground" && std::abs(defect.confidence-.6225f)<.0001f,"Prompt defect coordinates");
            }
            Require(cls.class_name==(slot%2 ? "dark" : "bright") && seg->has_defect==(slot%2==0), "CLS/SEG routing");
        } catch (const std::exception&) { ++failures; }
    }
    Require(!failures, "Four-task concurrent inference failed");
}

#ifdef DEEPSTUDIO_TEST_EVISION_ADAPTER
void TestDefectLoop() {
    WriteCsv("report.csv", 16, 16);
    std::string error;
    CSeVision vision;
    if (!vision.InitializeModel("report.csv", "models", "example-only.key", error)) throw std::runtime_error(error);

    std::array<uint8_t, 37 * 32> normal{}, damaged{};
    damaged[1 * 37 + 5] = 255;
    damaged[8 * 37 + 10] = damaged[8 * 37 + 11] = 255;
    Euresys::Open_eVision::EROIBW8 ok(normal.data(), 32, 32, 37), ng(damaged.data(), 32, 32, 37);

    omp_set_dynamic(0);
    omp_set_num_threads(2);
    Euresys::Open_eVision::EROIBW8 single(damaged.data(), 32, 32, 37, [] {
        Require(!omp_in_parallel(), "A single ROI started OpenMP workers");
    });
    const auto single_result = vision.InspectTray({&single});
    Require(single_result.size() == 1 && single_result.front().segmentation->defects.size() == 2,
            "Single ROI lost defects");

    const auto results = vision.InspectTray({&ok, &ng, &ng});
    Require(results.size() == 3 && !results.front().segmentation->has_defect, "Wrong OK chip");
    std::ostringstream report;
    vision.PrintDefects(results, report);
    std::istringstream lines(report.str());
    std::string line;
    for (int chip : {2, 3}) {
        for (const char* location : {"area=2px x=10 y=8 width=2 height=1", "area=1px x=5 y=1 width=1 height=1"}) {
            Require(bool(std::getline(lines, line)) && line.find("chip=" + std::to_string(chip) + " class=Class 1 score=") == 0 &&
                    line.find(location) != std::string::npos, "Missing, misordered or misattributed defect");
        }
    }
    Require(!std::getline(lines, line), "Unexpected defect line");
}
#endif

void TestSegmentationOnly() {
    CSeVision vision;
    std::string error;
    CameraRoi frame;
    WriteCsv("seg-only.csv", 0, 16);
    Require(!vision.InitializeModel("seg-only.csv", "models", {}, error), "Encrypted seg opened without a key");
    Require(!vision.InitializeModel("seg-only.csv", "models", "wrong.key", error), "Encrypted seg opened with wrong key");
    WriteCsv("seg-only.csv", 0, 16, false);
    Require(!vision.InitializeModel("seg-only.csv", "plain", {}, error), "Production accepted a plaintext model");
    WriteCsv("seg-only.csv", 0, 16);
    if (!vision.InitializeModel("seg-only.csv", "models", "example-only.key", error)) throw std::runtime_error(error);
    CheckSegStreams(*vision.SegmenterSnapshot(1), 1);
    const dvs_crypto::ScopedKey key("example-only.key");
    const Deepstudio::seg direct("models/sevision_seg_261126_16H.dvsenc", key.value, Deepstudio::seg::Device::CPU);
    CheckSegStreams(direct, 1);
    Require(MaskId(vision.InferSeg(frame)) == 1, "Segmentation-only startup failed");
    WriteCsv("seg-only.csv", 0, 17);
    CheckUpdate(vision);
    Require(MaskId(vision.InferSeg(frame)) == 0, "Segmentation-only reload failed");
}

void TestSegmentationOrt() {
    const fs::path csv = "seg-ort.csv";
    auto write = [&](const char *runtime) {
        std::ofstream out(csv);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out << "index,camtype,task,name,device,threads,requests,runtime\n"
            << "1,TOP,segment,sevision_seg_261126_16H.dvsenc,CPU,4,2," << runtime << '\n';
    };
    write("");
    CSeVision vision;
    std::string error;
    if (!vision.InitializeModel(csv, "models", "example-only.key", error)) throw std::runtime_error(error);
    const auto vino = vision.SegmenterSnapshot(1);
    CameraRoi frame;
    const auto reference = vision.InferSeg(frame);
    write("onnxruntime");
    CheckUpdate(vision);
    const auto ort = vision.SegmenterSnapshot(1);
    Require(ort != vino && ort->DeviceName() == "ONNX Runtime CPU" &&
            ort->RuntimeDetails().find("requested_threads=4 requests=2") != std::string::npos,
            "Same-file CSV update did not switch to ONNX Runtime");
    const auto actual = vision.InferSeg(frame);
    Require(MaskId(actual) == 1 && actual->storage == reference->storage &&
            actual->confidence == reference->confidence, "ONNX Runtime and OpenVINO disagree on the fixture");
    CheckUpdate(vision);
    Require(vision.SegmenterSnapshot(1) == ort, "Unchanged ONNX Runtime slot was reloaded");
}
} // namespace

int main() {
    try {
        TestMixedModels();
        TestSegmentationOnly();
        TestSegmentationOrt();
        TestWatchedDeployment();
        TestAllTasks();
#ifdef DEEPSTUDIO_TEST_EVISION_ADAPTER
        TestDefectLoop();
#endif
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
