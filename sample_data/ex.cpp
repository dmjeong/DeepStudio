#include "ex.h"

namespace {
namespace csv_model = dvs_bw8::filename_csv_detail;
using Path = std::filesystem::path;

struct Shadow {
    std::shared_ptr<Deepstudio::cls> classifier;
    std::shared_ptr<Deepstudio::seg> segmenter;
};

Shadow LoadShadow(const csv_model::Spec& spec, const Path& directory, const Path& key_file) {
    const Path file = directory / std::filesystem::u8path(spec.name);
    if (file.extension() == ".json") {  // CSV parser permits plain JSON for segmentation only.
        auto model = std::make_shared<Deepstudio::seg>(file.u8string().c_str(), Deepstudio::seg::Device::CPU, 4, 2);
        model->Warmup();
        return {nullptr, std::move(model)};
    }

    if (key_file.empty()) throw std::invalid_argument("A key file is required for an encrypted model");
    const dvs_crypto::ScopedKey key(key_file);
    if (spec.task == "segment") {
        auto model = std::make_shared<Deepstudio::seg>(file, key.value, Deepstudio::seg::Device::CPU, 4, 2);
        model->Warmup();
        return {nullptr, std::move(model)};
    }
    // The existing classifier decrypts the package and performs startup warmup.
    return {std::make_shared<Deepstudio::cls>(file, key.value), nullptr};
}
} // namespace

bool CSeVision::InitializeModel(const Path& csv, const Path& modelDirectory,
                                const Path& keyFile, std::string& error) {
    const std::lock_guard<std::mutex> lock(change_mutex_);
    error.clear();
    try {
        if (initialized_.load()) throw std::logic_error("Models already initialized");
        const Path csv_path = std::filesystem::absolute(csv).lexically_normal();
        const Path directory = (csv_path.parent_path() / modelDirectory).lexically_normal();
        const Path key_path = keyFile.empty() ? Path{} : (csv_path.parent_path() / keyFile).lexically_normal();
        auto desired = csv_model::Read(csv_path, true);
        decltype(thd_classifiers) classifiers;
        decltype(thd_segmenters) segmenters;
        for (const auto& row : desired) {
            try {
                auto shadow = LoadShadow(row.second, directory, key_path);
                if (shadow.segmenter) segmenters.emplace(row.first, std::move(shadow.segmenter));
                else classifiers.emplace(row.first, std::move(shadow.classifier));
            } catch (const std::exception& ex) {
                throw std::runtime_error("index " + std::to_string(row.first) + " (" + row.second.name + "): " + ex.what());
            }
        }
        if (csv_model::Read(csv_path, true) != desired)
            throw std::runtime_error("CSV changed during initial load; retry initialization");
        csv_ = csv_path;
        directory_ = directory;
        key_ = key_path;
        thd_classifiers.swap(classifiers);
        thd_segmenters.swap(segmenters);
        applied_.swap(desired);
        initialized_.store(true);
        return true;
    } catch (const std::exception& ex) {
        error = ex.what();
        return false;
    }
}

// Call on the existing model-check thread. Inference does not take change_mutex_.
bool CSeVision::ChangeModel(std::string& error) {
    const std::lock_guard<std::mutex> lock(change_mutex_);
    error.clear();
    try {
        if (!initialized_.load()) throw std::logic_error("InitializeModel must succeed first");
        for (auto it = retired_.begin(); it != retired_.end();) {
            if (it->second.use_count() == 1) it = retired_.erase(it);
            else ++it;
        }
        const auto desired = csv_model::Read(csv_, true);
        if (desired.size() != applied_.size())
            throw std::runtime_error("CSV index set changed; restart to add/remove models");
        for (const auto& row : applied_) {
            const auto found = desired.find(row.first);
            if (found == desired.end() || found->second.camtype != row.second.camtype ||
                found->second.task != row.second.task || found->second.family != row.second.family)
                throw std::runtime_error("CSV index/camtype/task/model family changed; restart required");
        }
        for (const auto& row : desired) {
            const int index = row.first;
            const auto& next = row.second;
            auto& previous = applied_.at(index);
            if (next.version <= previous.version || retired_.count(index)) continue;
            try {
                auto shadow = LoadShadow(next, directory_, key_);
                if (csv_model::Read(csv_, true) != desired)
                    throw std::runtime_error("CSV changed during load; retry next call");
                auto replacement = next;
                auto publish = [&](auto& slot, auto& fresh) {
                    // Reserve retirement storage before the atomic handoff.
                    retired_.emplace(index, std::atomic_load(&slot));
                    std::atomic_store(&slot, std::move(fresh));
                };
                if (shadow.segmenter) publish(thd_segmenters.at(index), shadow.segmenter);
                else publish(thd_classifiers.at(index), shadow.classifier);
                std::swap(previous, replacement);
            } catch (const std::exception& ex) {
                error += "index " + std::to_string(index) + " (" + next.name + "): " + ex.what() + "\n";
            }
        }
        return error.empty();
    } catch (const std::exception& ex) {
        error = ex.what();
        return false;
    }
}

std::shared_ptr<Deepstudio::cls> CSeVision::ClassifierSnapshot(int index) const {
    if (!initialized_.load()) throw std::logic_error("InitializeModel must succeed before inference");
    return std::atomic_load(&thd_classifiers.at(index));
}

std::shared_ptr<Deepstudio::seg> CSeVision::SegmenterSnapshot(int index) const {
    if (!initialized_.load()) throw std::logic_error("InitializeModel must succeed before inference");
    return std::atomic_load(&thd_segmenters.at(index));
}
