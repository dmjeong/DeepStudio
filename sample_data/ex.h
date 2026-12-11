#pragma once
#include "deepstudio.h"
#include <Open_eVision.h>
#include <atomic>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

class CSeVision {
	using EROIBW8 = Euresys::Open_eVision::EROIBW8;

public:
	bool InitializeModel(const std::filesystem::path& csv, const std::filesystem::path& modelDirectory, const std::filesystem::path& keyFile, std::string& error);
	bool ChangeModel(std::string& error);
	//dvs_bw8::Result Infer(dvs_bw8::Classifier::Context& context, EROIBW8& roi);

	std::shared_ptr<Deepstudio::cls> ClassifierSnapshot(int index = 0) const;
	std::shared_ptr<Deepstudio::seg> SegmenterSnapshot(int index = 1) const;
	dvs_bw8::Result Infer(EROIBW8& roi, int index = 0) const {
		return ClassifierSnapshot(index)->InferEvision(roi);
	}
	dvs_bw8::Result Infer(Deepstudio::cls::Context&, EROIBW8& roi) const {
		return Infer(roi);
	}
	Deepstudio::seg::Result InferSeg(EROIBW8& roi, int index = 1) const {
		return SegmenterSnapshot(index)->InferEvision(roi);
	}
	std::map<int, std::shared_ptr<Deepstudio::cls>> thd_classifiers;
	std::map<int, std::shared_ptr<Deepstudio::seg>> thd_segmenters;

private:
	//std::map<int, std::shared_ptr<dvs_bw8::Classifier>> thd_classifiers;
	std::vector<std::unique_ptr<dvs_bw8::Classifier::Context>> contexts;

	struct EraseKey {
		dvs_crypto::Key& key;
		~EraseKey() { dvs_crypto::Wipe(key.data(), key.size()); }
	};

	std::atomic<bool> initialized_{ false };
	//bool initialized_ = false;
	std::filesystem::path csv_, directory_, key_;
	dvs_bw8::filename_csv_detail::Specs applied_;
	//std::map<int, std::shared_ptr<dvs_bw8::Classifier>> retired_;
	std::map<int, std::shared_ptr<void>> retired_;
	std::mutex change_mutex_;

};
