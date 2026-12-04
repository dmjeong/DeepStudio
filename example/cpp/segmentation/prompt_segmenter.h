#pragma once
#include "seg_pixels.h"
#include "seg_openvino.h"
#include <nlohmann/json.hpp>
#include <chrono>
#include <map>

namespace dvs_seg {
// Dual-graph automatic segmentation uses the same positive grid, rejection rules
// and covered-point optimization as the desktop predictor. Each call leases its own
// encoder + decoder requests and holds its own masks for the lifetime of the ROI.
class PromptSegmenter {
    using Json = nlohmann::json;
    Size input_, grid_map_;
    std::unique_ptr<Vino> encoder_, decoder_;
    std::map<std::string, size_t> ports_;
    std::vector<std::pair<size_t, size_t>> links_;
    size_t mask_count_ = 0, prompt_area_ = 0;
    static size_t Count(const std::vector<int64_t> &shape) {
        size_t count = 1;
        for (auto n : shape) {
            if (n < 1 || size_t(n) > SIZE_MAX / count)
                throw std::invalid_argument("Invalid prompt tensor shape");
            count *= size_t(n);
        }
        return count;
    }

  public:
    template <class Source>
    PromptSegmenter(const Json &contract, Source graph, Size input, const std::string &device, int threads,
                    int requests)
        : input_(input) {
        if (contract.at("prompt_coordinate_space") != "resized_input" ||
            contract.at("automatic_mask").at("mode") != "positive_point_grid_union")
            throw std::invalid_argument("Unsupported automatic prompt contract");
        const auto &e = contract.at("graphs").at("encoder");
        const auto &d = contract.at("graphs").at("decoder");
        const auto eo = e.at("outputs").get<std::vector<std::string>>();
        const auto output = d.at("outputs").get<std::vector<std::string>>();
        if (output != std::vector<std::string>{"low_res_mask_logits", "iou_predictions"})
            throw std::invalid_argument("Expected mask logits and predicted quality");
        encoder_ = std::make_unique<Vino>(graph(e.at("file").get<std::string>()),
                                          e.at("inputs").at("image").get<std::string>(), eo, 3, input.h, input.w,
                                          device, threads, requests);
        const auto mh = contract.at("mask_size").at(0).get<int>(), mw = contract.at("mask_size").at(1).get<int>();
        if (mh < 1 || mw < 1 || mh > 65536 || mw > 65536)
            throw std::invalid_argument("Invalid prompt mask size");
        prompt_area_ = size_t(mh) * mw;
        std::vector<Vino::InputSpec> inputs;
        const auto &mapped = d.at("inputs");
        for (auto it = mapped.begin(); it != mapped.end(); ++it) {
            const auto &key = it.key();
            const auto name = it.value().get<std::string>();
            Vino::InputSpec spec{name, {}};
            if (key == "point_coords") {
                spec.dimensions = {1, 1, 2};
                spec.dynamic_axis = 1;
            } else if (key == "point_labels") {
                spec.dimensions = {1, 1};
                spec.type = I64;
                spec.dynamic_axis = 1;
            } else if (key == "mask_input")
                spec.dimensions = {1, 1, mh, mw};
            else if (key == "has_mask_input")
                spec.dimensions = {1};
            else if (key == "orig_im_size")
                spec.dimensions = {2};
            else {
                auto found = std::find(eo.begin(), eo.end(), key);
                if (found == eo.end())
                    found = std::find(eo.begin(), eo.end(), name);
                if (found == eo.end())
                    throw std::invalid_argument("Unknown decoder input: " + key);
                const size_t index = size_t(found - eo.begin());
                spec.dimensions = encoder_->output_shapes.at(index);
                links_.emplace_back(index, inputs.size());
            }
            ports_.emplace(key, inputs.size());
            inputs.push_back(std::move(spec));
        }
        for (auto key :
             {"image_embeddings", "point_coords", "point_labels", "mask_input", "has_mask_input", "orig_im_size"})
            if (!ports_.count(key))
                throw std::invalid_argument(std::string("Missing prompt input: ") + key);
        decoder_ = std::make_unique<Vino>(graph(d.at("file").get<std::string>()), inputs, output, device, threads,
                                          requests);
        const auto &mask = decoder_->output_shapes[0];
        if (mask.size() != 4 || mask[0] != 1 || mask[1] < 1 || mask[2] < 1 || mask[2] > 65536 || mask[3] < 1 ||
            mask[3] > 65536 || decoder_->output_shapes[1] != std::vector<int64_t>{1, mask[1]})
            throw std::invalid_argument("Invalid decoder outputs");
        grid_map_ = {int(mask[3]), int(mask[2])};
        mask_count_ = size_t(mask[1]);
    }
    const std::string &DeviceName() const { return encoder_->device_name; }
    Size MaskSize() const { return grid_map_; }
    std::string RuntimeDetails() const {
        return "encoder[" + encoder_->RuntimeDetails() + "] decoder[" + decoder_->RuntimeDetails() + "]";
    }
    struct Timing {
        size_t model_calls = 0;
        double model_ms = 0;
        double request_wait_ms = 0;
    };
    Timing Predict(const std::vector<float> &image, std::vector<uint8_t> &ids, std::vector<float> &scores,
                   int grid = 16, float min_quality = .5f, float max_area_percent = 10.f) const {
        using Clock = std::chrono::steady_clock;
        using Milliseconds = std::chrono::duration<double, std::milli>;
        Timing timing;
        ids.assign(grid_map_.Area(), 0);
        scores.assign(ids.size(), 0);
        std::vector<uint8_t> covered(ids.size());
        const auto decoder_queued = Clock::now();
        auto decode = decoder_->Acquire();
        timing.request_wait_ms = Milliseconds(Clock::now() - decoder_queued).count();
        auto &d = decode.Get();
        {
            const auto encoder_queued = Clock::now();
            auto encode = encoder_->Acquire();
            timing.request_wait_ms += Milliseconds(Clock::now() - encoder_queued).count();
            auto &e = encode.Get();
            std::copy(image.begin(), image.end(), e.Input());
            const auto started = Clock::now();
            e.Run();
            timing.model_ms = Milliseconds(Clock::now() - started).count();
            ++timing.model_calls;
            for (const auto &link : links_)
                std::copy_n(e.Output(link.first), Count(encoder_->output_shapes[link.first]),
                            d.Input(link.second));
        }
        d.IntegerInput(ports_.at("point_labels"))[0] = 1;
        std::fill_n(d.Input(ports_.at("mask_input")), prompt_area_, 0.f);
        d.Input(ports_.at("has_mask_input"))[0] = 0;
        auto *size = d.Input(ports_.at("orig_im_size"));
        size[0] = float(input_.h);
        size[1] = float(input_.w);
        float *point = d.Input(ports_.at("point_coords"));
        for (int y = 0; y < grid; ++y)
            for (int x = 0; x < grid; ++x) {
                const double relative_x = (x + .5) / grid, relative_y = (y + .5) / grid;
                if (covered[int(relative_y * grid_map_.h) * size_t(grid_map_.w) + int(relative_x * grid_map_.w)])
                    continue;
                point[0] = float(relative_x * input_.w);
                point[1] = float(relative_y * input_.h);
                const auto started = Clock::now();
                const auto *masks = d.Run();
                timing.model_ms += Milliseconds(Clock::now() - started).count();
                ++timing.model_calls;
                const float *quality = d.Output(1);
                if (!std::all_of(quality, quality + mask_count_, [](float v) { return std::isfinite(v); }))
                    throw std::runtime_error("Nonfinite prompt quality");
                const auto best = std::max_element(quality, quality + mask_count_) - quality;
                const auto *logits = masks + best * ids.size();
                size_t area = 0;
                for (size_t i = 0; i < ids.size(); ++i) {
                    if (!std::isfinite(logits[i]))
                        throw std::runtime_error("Nonfinite prompt logits");
                    area += logits[i] > 0;
                }
                if (quality[best] < min_quality || !area)
                    continue;
                const bool accept = 100. * area <= max_area_percent * ids.size();
                for (size_t i = 0; i < ids.size(); ++i)
                    if (logits[i] > 0) {
                        if (accept) {
                            ids[i] = 1;
                            covered[i] = 1;
                            scores[i] = (std::max)(scores[i], 1.f / (1.f + std::exp(-logits[i])));
                        } else if (logits[i] > 1.f)
                            covered[i] = 1;
                    }
            }
        return timing;
    }
};
} // namespace dvs_seg
