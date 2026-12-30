#pragma once
// Included by deepstudio.h after the task-specific model types.
#if __has_include("with_evision/csv_model_manager.h")
#include "with_evision/csv_model_manager.h"
#else
#include "csv_model_manager.h"
#endif

namespace Deepstudio {
namespace model_csv = dvs_bw8::filename_csv_detail;

// One snapshot pins the set of models used by every worker inspecting a tray.
struct InspectionSet {
    std::map<int, std::string> device_names, model_names;
    std::string ModelName(int index) const { return model_names.at(index); }
    std::string DeviceName(int index) const { return device_names.at(index); }
    std::map<int, std::shared_ptr<cls>> classifiers;
    std::map<int, std::shared_ptr<seg>> segmenters;

    std::map<int, std::shared_ptr<InspectionTask>> inspection_tasks;
    DetectionResult InferDetect(dvs_bw8::Image roi, int index) const {
        return inspection_tasks.at(index)->InferDetect(roi);
    }
    AnomalyResult InferAnomaly(dvs_bw8::Image roi, int index) const {
        return inspection_tasks.at(index)->InferAnomaly(roi);
    }
    dvs_bw8::Result Infer(dvs_bw8::Image roi, int index = 0) const {
        return classifiers.at(index)->InferBW8(roi.data, roi.width, roi.height, roi.stride);
    }
    seg::Result InferSeg(dvs_bw8::Image roi, int index = 1) const {
        const auto image = PixelView(roi);
        return segmenters.at(index)->Infer(image.data, image.size.w, image.size.h, image.channels, image.pitch);
    }
#if __has_include(<Open_eVision.h>)
    dvs_bw8::Result Infer(Euresys::Open_eVision::EROIBW8 &roi, int index = 0) const {
        return Infer(Bw8View(roi), index);
    }
    seg::Result InferSeg(Euresys::Open_eVision::EROIBW8 &roi, int index = 1) const {
        return InferSeg(Bw8View(roi), index);
    }
    DetectionResult InferDetect(Euresys::Open_eVision::EROIBW8 &roi, int index) const {
        return InferDetect(Bw8View(roi), index);
    }
    AnomalyResult InferAnomaly(Euresys::Open_eVision::EROIBW8 &roi, int index) const {
        return InferAnomaly(Bw8View(roi), index);
    }
#endif

};

class Models {
    using Path = std::filesystem::path;
    std::shared_ptr<const InspectionSet> current_;
    std::mutex change_mutex_;
    Path csv_, directory_, key_;
    model_csv::Specs applied_;
    std::map<int, std::weak_ptr<void>> retired_;
    std::mutex watch_mutex_;
    std::condition_variable wake_;
    std::thread watcher_;
    bool stopping_ = false;
    std::string watch_error_;

    static void Load(InspectionSet &set, const model_csv::Spec &spec, const Path &directory,
                     const Path &default_key, const Path &csv_dir) {
        try {
            const Path key_file = spec.key.empty() ? default_key : csv_dir / std::filesystem::u8path(spec.key);
            if (key_file.empty())
                throw std::invalid_argument("A key file is required");
            const dvs_crypto::ScopedKey key(key_file);
            const Path file = directory / std::filesystem::u8path(spec.name);
            set.model_names[spec.index] = spec.name;
            if (spec.task == "segment") {
                auto model = std::make_shared<seg>(file, key.value, spec.device, spec.threads, spec.requests,
                                                    spec.runtime);
                model->Warmup();
                set.device_names[spec.index] = model->DeviceName();
                set.segmenters[spec.index] = std::move(model);
            } else {
                const dvs_crypto::Package package(file, key.value);
                if (spec.task == "classify")
                    set.classifiers[spec.index] = OpenClassifier(package, spec.device, spec.threads, spec.requests,
                                                                 set.device_names[spec.index]);
                else {
                    set.inspection_tasks[spec.index] = std::make_shared<InspectionTask>(
                        package, spec.task, spec.device, spec.threads, spec.requests);
                    set.device_names[spec.index] = set.inspection_tasks[spec.index]->DeviceName();
                }
            }
        } catch (const std::exception &ex) {
            throw std::runtime_error("index " + std::to_string(spec.index) + " (" + spec.name + ", " +
                                     spec.device + "): " + ex.what());
        }
    }

  public:
    // Kept for applications taking atomic snapshots of individual, fixed CSV slots.
    std::map<int, std::shared_ptr<cls>> thd_classifiers;
    std::map<int, std::shared_ptr<seg>> thd_segmenters;
    Models() = default;
    Models(const Models &) = delete;
    Models &operator=(const Models &) = delete;
    ~Models() { StopWatching(); }

    bool InitializeModel(const Path &csv, const Path &modelDirectory, const Path &keyFile, std::string &error) {
        const std::lock_guard<std::mutex> guard(change_mutex_);
        error.clear();
        try {
            if (std::atomic_load(&current_))
                throw std::logic_error("Models already initialized");
            csv_ = std::filesystem::absolute(csv).lexically_normal();
            directory_ = (csv_.parent_path() / modelDirectory).lexically_normal();
            key_ = keyFile.empty() ? Path{} : (csv_.parent_path() / keyFile).lexically_normal();
            auto desired = model_csv::Read(csv_, true);
            auto set = std::make_shared<InspectionSet>();
            for (const auto &row : desired)
                Load(*set, row.second, directory_, key_, csv_.parent_path());
            if (model_csv::Read(csv_, true) != desired)
                throw std::runtime_error("CSV changed while loading; retry");
            auto classifiers = set->classifiers;
            auto segmenters = set->segmenters;
            thd_classifiers.swap(classifiers);
            thd_segmenters.swap(segmenters);
            applied_.swap(desired);
            std::atomic_store(&current_, std::shared_ptr<const InspectionSet>(std::move(set)));
            return true;
        } catch (const std::exception &ex) {
            error = ex.what();
            return false;
        }
    }

    std::shared_ptr<const InspectionSet> Snapshot() const {
        auto set = std::atomic_load(&current_);
        if (!set)
            throw std::logic_error("InitializeModel must succeed first");
        return set;
    }
    std::shared_ptr<cls> ClassifierSnapshot(int index = 0) const { return Snapshot()->classifiers.at(index); }
    std::shared_ptr<seg> SegmenterSnapshot(int index = 1) const { return Snapshot()->segmenters.at(index); }
    dvs_bw8::Result Infer(dvs_bw8::Image roi, int index = 0) const {
        return Snapshot()->Infer(roi, index);
    }
    dvs_bw8::Result Infer(cls::Context &, dvs_bw8::Image roi) const { return Infer(roi); }
    seg::Result InferSeg(dvs_bw8::Image roi, int index = 1) const {
        return Snapshot()->InferSeg(roi, index);
    }

    DetectionResult InferDetect(dvs_bw8::Image roi, int index) const {
        return Snapshot()->InferDetect(roi, index);
    }
    AnomalyResult InferAnomaly(dvs_bw8::Image roi, int index) const {
        return Snapshot()->InferAnomaly(roi, index);
    }

#if __has_include(<Open_eVision.h>)
    dvs_bw8::Result Infer(Euresys::Open_eVision::EROIBW8 &roi, int index = 0) const {
        return Infer(Bw8View(roi), index);
    }
    seg::Result InferSeg(Euresys::Open_eVision::EROIBW8 &roi, int index = 1) const {
        return InferSeg(Bw8View(roi), index);
    }
    DetectionResult InferDetect(Euresys::Open_eVision::EROIBW8 &roi, int index) const {
        return InferDetect(Bw8View(roi), index);
    }
    AnomalyResult InferAnomaly(Euresys::Open_eVision::EROIBW8 &roi, int index) const {
        return InferAnomaly(Bw8View(roi), index);
    }
    dvs_bw8::Result Infer(cls::Context &, Euresys::Open_eVision::EROIBW8 &roi) const { return Infer(roi); }
#endif

    bool ChangeModel(std::string &error) {
        const std::lock_guard<std::mutex> guard(change_mutex_);
        error.clear();
        try {
            auto active = Snapshot();
            const auto csv_rows = model_csv::Read(csv_, true);
            auto desired = csv_rows;
            if (desired.size() != applied_.size())
                throw std::invalid_argument("CSV slot set changed");
            std::vector<int> updates;
            bool downgrade = false;
            for (auto &row : desired) {
                const auto old = applied_.find(row.first);
                if (old == applied_.end() || old->second.task != row.second.task ||
                    old->second.camtype != row.second.camtype)
                    throw std::invalid_argument("CSV index, camera or task changed");
                if (row.second.version < old->second.version) {
                    downgrade = true;
                    continue;
                }
                if (!(row.second == old->second))
                    updates.push_back(row.first);
            }
            if (updates.empty())
                return true;
            if (downgrade)
                throw std::invalid_argument("Mixed upgrade and downgrade in the same CSV");
            for (int i : updates)
                if (!retired_[i].expired())
                    return true; // retry after in-flight trays release the old generation
            auto next = std::make_shared<InspectionSet>(*active);
            for (int i : updates)
                Load(*next, desired.at(i), directory_, key_, csv_.parent_path());
            if (model_csv::Read(csv_, true) != csv_rows)
                throw std::runtime_error("CSV changed while loading; retry");
            std::atomic_store(&current_, std::shared_ptr<const InspectionSet>(next));
            for (int i : updates) {
                if (desired.at(i).task == "segment") {
                    retired_.at(i) = active->segmenters.at(i);
                    std::atomic_store(&thd_segmenters.at(i), next->segmenters.at(i));
                } else if (desired.at(i).task == "classify") {
                    retired_.at(i) = active->classifiers.at(i);
                    std::atomic_store(&thd_classifiers.at(i), next->classifiers.at(i));
                } else
                    retired_.at(i) = active->inspection_tasks.at(i);
            }
            applied_.swap(desired);
            return true;
        } catch (const std::exception &ex) {
            error = ex.what();
            return false;
        }
    }

    // Call Start/Stop from the owner thread. An existing CSV worker can call ChangeModel instead.
    void StartWatching(std::chrono::milliseconds interval = std::chrono::seconds(1)) {
        Snapshot();
        if (watcher_.joinable() || interval.count() <= 0)
            throw std::logic_error("Invalid watcher start");
        stopping_ = false;
        watcher_ = std::thread([this, interval] {
            std::unique_lock<std::mutex> lock(watch_mutex_);
            while (!wake_.wait_for(lock, interval, [this] { return stopping_; })) {
                lock.unlock();
                std::string error;
                ChangeModel(error);
                lock.lock();
                watch_error_ = std::move(error);
            }
        });
    }
    std::string LastReloadError() {
        const std::lock_guard<std::mutex> lock(watch_mutex_);
        return watch_error_;
    }
    void StopWatching() {
        {
            const std::lock_guard<std::mutex> lock(watch_mutex_);
            stopping_ = true;
        }
        wake_.notify_all();
        if (watcher_.joinable())
            watcher_.join();
    }
};
} // namespace Deepstudio
