#include "ex.h"
#include <stdexcept>

namespace {
	namespace csv_model = dvs_bw8::filename_csv_detail;

	struct Shadow {
		std::shared_ptr<Deepstudio::cls> classifier;
		std::shared_ptr<Deepstudio::seg> segmenter;
	};

	Shadow LoadShadow(const csv_model::Spec& spec, const std::filesystem::path& directory,
		const std::filesystem::path& default_key, const std::filesystem::path& csv_directory) {
		const std::filesystem::path file = directory / std::filesystem::u8path(spec.name);
		if (spec.task != "classify" && spec.task != "segment")
			throw std::invalid_argument("CSeVision requires task=classify or task=segment");
		const auto key_file = spec.key.empty() ? default_key : csv_directory / std::filesystem::u8path(spec.key);
		if (key_file.empty()) throw std::invalid_argument("A key file is required for an encrypted model");
		const dvs_crypto::ScopedKey key(key_file);
		if (spec.task == "segment") {
			auto model = std::make_shared<Deepstudio::seg>(
				file, key.value, spec.device, spec.threads, spec.requests, spec.runtime);
			model->Warmup();
			return { nullptr, std::move(model) };
		}
		// The existing classifier decrypts the package and performs startup warmup.
		return { std::make_shared<Deepstudio::cls>(file, key.value), nullptr };
	}
} // namespace

bool CSeVision::InitializeModel(const std::filesystem::path& csv, const std::filesystem::path& modelDirectory, const std::filesystem::path& keyFile, std::string& error) {
	const std::lock_guard<std::mutex> lock(change_mutex_); error.clear();
	try {
		if (initialized_.load()) throw std::logic_error("Models already initialized");
		const std::filesystem::path csv_path = std::filesystem::absolute(csv).lexically_normal();
		const std::filesystem::path directory = (csv_path.parent_path() / modelDirectory).lexically_normal();
		const std::filesystem::path key_path = keyFile.empty() ? std::filesystem::path{} : (csv_path.parent_path() / keyFile).lexically_normal();
		auto desired = csv_model::Read(csv_path, true);
		decltype(thd_classifiers) classifiers;
		decltype(thd_segmenters) segmenters;
		for (const auto& row : desired) {
			try {
				auto shadow = LoadShadow(row.second, directory, key_path, csv_path.parent_path());
				if (shadow.segmenter) segmenters.emplace(row.first, std::move(shadow.segmenter));
				else classifiers.emplace(row.first, std::move(shadow.classifier));
			}
			catch (const std::exception& ex) {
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
	}
	catch (const std::exception& ex) {
		error = ex.what();
		return false;
	}
}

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
			if (next.version < previous.version || retired_.count(index)) continue;
			if (next.version == previous.version &&
				(next.name != previous.name || next.SameOptions(previous))) continue;
			try {
				auto shadow = LoadShadow(next, directory_, key_, csv_.parent_path());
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
			}
			catch (const std::exception& ex) {
				error += "index " + std::to_string(index) + " (" + next.name + "): " + ex.what() + "\n";
			}
		}
		return error.empty();
	}
	catch (const std::exception& ex) {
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
