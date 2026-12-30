#pragma once
#pragma push_macro("min")
#pragma push_macro("max")
#undef min
#undef max
#include "seg_openvino.h"
#include "seg_pixels.h"
#include "prompt_segmenter.h"
#if !defined(DVS_SEG_OPENVINO_ONLY) && __has_include(<onnxruntime_cxx_api.h>)
#define DVS_SEG_HAS_ONNXRUNTIME
#include "seg_onnxruntime.h"
#endif
#if __has_include("model_package.h")
#include "model_package.h"
#else
#include "../model_package.h"
#endif
#include <nlohmann/json.hpp>
#include <chrono>
#include <fstream>

class Segmenter {
    using Size = dvs_seg::Size;
    using Json = nlohmann::json;
    using Clock = std::chrono::steady_clock;
    static double Ms(Clock::time_point begin) {
        return std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    }
    static int Integer(const Json &v, int lo, int hi) {
        if (!v.is_number_integer() || v.get<double>() < lo || v.get<double>() > hi)
            throw std::invalid_argument("Invalid segmentation JSON integer: " + v.dump());
        return v.get<int>();
    }
    static Size Pair(const Json &v) {
        if (!v.is_array() || v.size() != 2)
            throw std::invalid_argument("Expected a pair of dimensions");
        return {Integer(v.at(0), 1, 65536), Integer(v.at(1), 1, 65536)};
    }
    static bool Area(const Json &options) {
        const auto name = options.value("interpolation", std::string("INTER_LINEAR_EXACT"));
        if (name == "INTER_AREA")
            return true;
        if (name == "INTER_LINEAR_EXACT")
            return false;
        throw std::invalid_argument("Unknown resize interpolation: " + name);
    }
    static dvs_seg::Rule ReadRule(const Json &row, dvs_seg::Rule rule) {
        if (!row.is_object())
            throw std::invalid_argument("Invalid defect rule");
        if (row.contains("min_area"))
            rule.min_area = Integer(row.at("min_area"), 1, (std::numeric_limits<int>::max)());
        rule.min_score = row.value("min_score", rule.min_score);
        if (!(rule.min_score >= 0 && rule.min_score <= 1))
            throw std::invalid_argument("min_score outside [0,1]");
        return rule;
    }
    Size input_, crop_, whole_, scaled_, logits_;
    int channels_ = 0, classes_ = 0, tile_ = 0, overlap_ = 0;
    bool area_ = false, native_ = false;
    double scale_ = 1;
    dvs_seg::Lookup lut_{};
    std::vector<dvs_seg::Rule> rules_;
    std::vector<std::string> class_names_;
    std::unique_ptr<dvs_seg::Vino> net_;
#ifdef DVS_SEG_HAS_ONNXRUNTIME
    std::unique_ptr<dvs_seg::OrtSemantic> ort_;
#endif
    std::unique_ptr<dvs_seg::PromptSegmenter> prompt_;

    template<class Use>
    void WithRequest(Use use) const {
#ifdef DVS_SEG_HAS_ONNXRUNTIME
        if (ort_) {
            auto lease = ort_->Acquire();
            use(lease.Get());
            return;
        }
#endif
        auto lease = net_->Acquire();
        use(lease.Get());
    }

  public:
    enum class Device { CPU, GPU };
    using Defect = dvs_seg::Defect;
    struct Output {
        bool has_defect = false;
        int class_id = 0;
        std::string class_name;
        float confidence = 0; // Strongest accepted defect's mean pixel score; zero for OK.
        std::vector<Defect> defects;
        int mask_width, mask_height, mask_stride_bytes, mask_classes;
        std::vector<uint8_t> storage;
        uint8_t *const mask;
        Size roi_size, model_input_size;
        size_t model_calls = 0;
        double request_wait_ms = 0, preprocess_ms = 0, model_ms = 0, postprocess_ms = 0, total_ms = 0;
        Output(Size size, int classes)
            : mask_width(size.w), mask_height(size.h), mask_stride_bytes(size.w), mask_classes(classes),
              storage(size.Area()), mask(storage.data()) {}
        Output(const Output &) = delete;
        Output &operator=(const Output &) = delete;
    };
    using Result = std::unique_ptr<Output>;

    Segmenter(const char *json_path_utf8, Device device, int cpu_threads = 4, int parallel_requests = 1,
              const std::string &runtime = "openvino") {
        if (!json_path_utf8)
            throw std::invalid_argument("Invalid segmentation JSON path");
        const auto path = std::filesystem::u8path(json_path_utf8);
        std::ifstream stream(path);
        if (!stream)
            throw std::runtime_error("Cannot open " + path.u8string());
        const auto doc = Json::parse(stream);
        Initialize(doc, path.parent_path() / std::filesystem::u8path(doc.at("model_path").get<std::string>()),
                   device == Device::GPU ? "GPU" : "CPU", cpu_threads, parallel_requests, runtime);
    }

    Segmenter(const std::filesystem::path &package_path, const dvs_crypto::Key &key, Device device,
              int cpu_threads = 4, int parallel_requests = 1, const std::string &runtime = "openvino") {
        LoadPackage(package_path, key, device == Device::GPU ? "GPU" : "CPU", cpu_threads, parallel_requests, runtime);
    }
    Segmenter(const std::filesystem::path &package_path, const dvs_crypto::Key &key, const std::string &device,
              int cpu_threads, int parallel_requests, const std::string &runtime = "openvino") {
        LoadPackage(package_path, key, device, cpu_threads, parallel_requests, runtime);
    }
  private:
    void LoadPackage(const std::filesystem::path &package_path, const dvs_crypto::Key &key, const std::string &device,
                     int cpu_threads, int parallel_requests, const std::string &runtime) {
        const dvs_crypto::ModelPackage package(package_path, key);
        const auto &doc = package.Config();
        Initialize(doc, package.Graph(doc.at("model_path").get<std::string>()), device, cpu_threads, parallel_requests,
                   runtime, &package);
    }

  private:
    void Initialize(const Json &doc, const dvs_seg::Vino::Source &source, const std::string &device,
                    int cpu_threads, int parallel_requests, const std::string &runtime,
                    const dvs_crypto::ModelPackage *package = nullptr) {
        const bool prompted = doc.value("backend", std::string()) == "sam2";
        if (runtime != "openvino" && runtime != "onnxruntime")
            throw std::invalid_argument("Segmentation runtime must be openvino or onnxruntime");
        if (runtime == "onnxruntime" && (device != "CPU" || prompted))
            throw std::invalid_argument("This ONNX Runtime path requires CPU and a semantic segmentation model");
        if (cpu_threads < -1)
            throw std::invalid_argument("Invalid segmentation thread count");
        const int version = Integer(doc.at("schema_version"), 5, 8);
        if (doc.at("task") != "segment" || !doc.value("cpp_supported", false) ||
            (!prompted && doc.at("backend") != "builtin" && doc.at("backend") != "custom") || doc.contains("patches"))
            throw std::invalid_argument("Expected a DeepStudio semantic segmentation export");
        input_ = {Integer(doc.at("input_width"), 1, 65536), Integer(doc.at("input_height"), 1, 65536)};
        classes_ = Integer(doc.at("num_classes"), 1, 256);
        if (prompted) {
            if (version != 5 || classes_ != 1 || doc.at("input_channels") != 3)
                throw std::invalid_argument("Invalid binary prompt model");
            classes_ = 2;
        }
        const auto names = doc.find("class_names");
        for (int id = 0; id < classes_; ++id) {
            std::string name;
            if (names != doc.end() && names->is_array() && id < static_cast<int>(names->size())
                && (*names)[id].is_string())
                name = (*names)[id].get<std::string>();
            if (name.empty()) name = id == 0 ? "background" : prompted ? "foreground" : "Class " + std::to_string(id);
            class_names_.push_back(std::move(name));
        }
        channels_ = Integer(doc.at("input_channels"), 1, 3);
        const auto &prep = doc.at("preprocessing");
        if (channels_ == 2 || prep.at("resize_implementation") != "opencv_linear_exact_v1" ||
            prep.at("interpolation") != "INTER_LINEAR_EXACT" || prep.at("antialias") != false ||
            prep.value("layout", std::string("NCHW")) != "NCHW" ||
            prep.value("resize", std::string("bilinear")) != "bilinear" ||
            prep.value("resize_mode", std::string("stretch")) != "stretch" ||
            prep.value("value_scale", 255.) != 255. || prep.value("in_channels", channels_) != channels_ ||
            prep.at("color_order") != (channels_ == 1 ? "GRAY" : "RGB"))
            throw std::invalid_argument("Unsupported segmentation input contract");
        const auto means = doc.at("normalize_mean").get<std::vector<float>>(),
                   stds = doc.at("normalize_std").get<std::vector<float>>();
        if (means.size() != static_cast<size_t>(channels_) || stds.size() != means.size())
            throw std::invalid_argument("Wrong normalization channel count");
        for (int c = 0; c < channels_; ++c) {
            if (!std::isfinite(means[c]) || !std::isfinite(stds[c]) || stds[c] <= 0)
                throw std::invalid_argument("Invalid normalization");
            for (int v = 0; v < 256; ++v)
                lut_[c][v] = (v / 255.f - means[c]) / stds[c];
        }
        if (prep.contains("center_crop") && !prep.at("center_crop").is_null()) {
            const auto &crop = prep.at("center_crop");
            crop_ = {Integer(crop.at("width"), 1, 65536), Integer(crop.at("height"), 1, 65536)};
        }
        if (prep.contains("whole_image") && !prep.at("whole_image").is_null()) {
            const auto &options = prep.at("whole_image");
            whole_ = Pair(options.at("region"));
            scaled_ = Pair(options.at("scaled"));
            area_ = Area(options);
            // Export writes [height, width]; keep accepting older hand-authored [width, height].
            const auto declared = Pair(options.at("input"));
            const bool matches_input = Size{declared.h, declared.w} == input_ || declared == input_;
            if (!matches_input || scaled_.w > input_.w || scaled_.h > input_.h ||
                (crop_.w && !(crop_ == whole_)) || options.at("pad") != "zero_after_normalize")
                throw std::invalid_argument("Inconsistent whole-image segmentation dimensions");
        } else if (prep.contains("tiling") && !prep.at("tiling").is_null()) {
            const auto &options = prep.at("tiling");
            tile_ = Integer(options.at("tile"), 32, 4096);
            overlap_ = Integer(options.at("overlap"), 0, tile_ - 1);
            scale_ = options.value("scale", 1.0);
            area_ = Area(options);
            if (version != 8 || !(scale_ > 0 && scale_ <= 1) || tile_ != input_.h || tile_ != input_.w ||
                options.at("blend") != "center_weighted_softmax")
                throw std::invalid_argument("Invalid tile contract");
        }
        if (prep.contains("original_size_region")) {
            native_ = true;
            if (!(Pair(prep.at("original_size_region")) == input_) || tile_ || (crop_.w && !(crop_ == input_)))
                throw std::invalid_argument("Invalid native region");
        }
        rules_.resize(classes_);
        if (doc.contains("postprocessing") && doc.at("postprocessing").contains("defect_rules")) {
            const auto &rules = doc.at("postprocessing").at("defect_rules");
            auto defaults = ReadRule(rules, {});
            rules_.assign(classes_, defaults);
            if (rules.contains("classes"))
                for (const auto &r : rules.at("classes"))
                    rules_[Integer(r.at("class_id"), 1, classes_ - 1)] = ReadRule(r, defaults);
        }
        if (prompted) {
            if (tile_ || whole_.w) throw std::invalid_argument("Unsupported prompt model resize policy");
            auto graph = [&](const std::string& name) -> dvs_seg::Vino::Source {
                if (package) return package->Graph(name);
                const auto leaf = std::filesystem::u8path(dvs_crypto::SafeName(name));
                return std::get<std::filesystem::path>(source).parent_path() / leaf;
            };
            prompt_ = std::make_unique<dvs_seg::PromptSegmenter>(doc.at("contracts"), graph, input_, device,
                                                                  cpu_threads, parallel_requests);
            return;
        }
        const auto name_in = doc.at("input_name").get<std::string>(),
                   name_out = doc.at("output_name").get<std::string>();
        const int threads = cpu_threads == -1 ? doc.value("num_threads", 0) : cpu_threads;
        if (runtime == "onnxruntime") {
#ifdef DVS_SEG_HAS_ONNXRUNTIME
            ort_ = std::make_unique<dvs_seg::OrtSemantic>(source, name_in, name_out, channels_, input_.h, input_.w,
                                                         classes_, threads, parallel_requests, doc);
            logits_ = {ort_->out_w, ort_->out_h};
#else
            throw std::invalid_argument("Build with the ONNX Runtime SDK to use onnxruntime");
#endif
        } else {
            net_ = std::make_unique<dvs_seg::Vino>(source, name_in, name_out, channels_, input_.h, input_.w,
                                                  classes_, device, threads, parallel_requests);
            logits_ = {net_->out_w, net_->out_h};
        }
        if (tile_ && (logits_.w != tile_ || logits_.h != tile_))
            throw std::invalid_argument("Tile model must output full-resolution logits");
    }

  public:
    // Run one model-sized BW8-equivalent mid-gray input before a shadow model goes live.
    // This also works for exports that expect a specific camera crop or full-size tray.
    const std::string& DeviceName() const {
#ifdef DVS_SEG_HAS_ONNXRUNTIME
        if (ort_) return ort_->device_name;
#endif
        return prompt_ ? prompt_->DeviceName() : net_->device_name;
    }
    std::string RuntimeDetails() const {
#ifdef DVS_SEG_HAS_ONNXRUNTIME
        if (ort_) return ort_->RuntimeDetails();
#endif
        return prompt_ ? prompt_->RuntimeDetails() : net_->RuntimeDetails();
    }
    void Warmup() const {
        if (prompt_) {
            std::vector<float> input(3*input_.Area());
            for (int c=0;c<3;++c) std::fill_n(input.data()+c*input_.Area(),input_.Area(),lut_[c][128]);
            std::vector<uint8_t> ids;
            std::vector<float> scores;
            prompt_->Predict(input,ids,scores,1);
            return;
        }
        WithRequest([&](auto &request) {
            float *input = request.Input();
            const size_t plane = input_.Area();
            for (int c = 0; c < channels_; ++c)
                std::fill_n(input + c * plane, plane, lut_[c][128]);
            const float *output = request.Run();
            const size_t count = logits_.Area() * classes_;
            if (!std::all_of(output, output + count, [](float value) { return std::isfinite(value); }))
                throw std::runtime_error("Nonfinite segmentation output during warmup");
        });
    }

    template<class BW8Image> Result InferEvision(BW8Image &roi) const {
        if (roi.GetBitsPerPixel() != 8 || roi.GetColPitch() != 1)
            throw std::invalid_argument("InferEvision requires BW8");
        return Infer(static_cast<const uint8_t *>(roi.GetImagePtr(0, 0)), roi.GetWidth(), roi.GetHeight(),
                     1, roi.GetRowPitch());
    }

    Result Infer(const uint8_t *pixels, int width, int height, int channels, int row_pitch) const {
        const auto started = Clock::now();
        if (!pixels || width <= 0 || height <= 0 || (channels != 1 && channels != 3 && channels != 4) ||
            static_cast<int64_t>(width) * channels > (std::numeric_limits<int>::max)())
            throw std::invalid_argument("Invalid uint8 camera buffer");
        if (!row_pitch)
            row_pitch = width * channels;
        if (row_pitch < width * channels)
            throw std::invalid_argument("Row pitch smaller than the pixel row");
        const Size source{width, height}, roi = crop_.w ? crop_ : source;
        if (roi.w > width || roi.h > height || (whole_.w && !(whole_ == roi)) || (native_ && !(input_ == roi)))
            throw std::invalid_argument("Camera ROI dimensions disagree with the export");
        const int left = (width - roi.w) / 2, top = (height - roi.h) / 2;
        auto result = std::make_unique<Output>(source, classes_);
        result->class_name = class_names_.front();
        result->roi_size = roi;
        result->model_input_size = input_;
        if (prompt_) {
            auto input = dvs_seg::Prepare({pixels + size_t(top)*row_pitch + size_t(left)*channels, roi, channels, row_pitch},
                                          channels_, input_,input_, false,lut_);
            result->preprocess_ms=Ms(started);
            std::vector<uint8_t> ids;
            std::vector<float> scores;
            const auto timing = prompt_->Predict(input, ids, scores);
            result->model_calls = timing.model_calls;
            result->model_ms = timing.model_ms;
            result->request_wait_ms = timing.request_wait_ms;
            FinishMask(*result, roi, left, top, prompt_->MaskSize(), std::move(ids), std::move(scores));
            result->total_ms = Ms(started);
            result->postprocess_ms = result->total_ms - result->request_wait_ms - result->model_ms - result->preprocess_ms;
            return result;
        }
        Size scaled = whole_.w ? scaled_ : input_;
        if (tile_)
            scaled = {std::max(1, static_cast<int>(std::nearbyint(roi.w * scale_))),
                      std::max(1, static_cast<int>(std::nearbyint(roi.h * scale_)))};
        const Size padded{std::max(input_.w, scaled.w), std::max(input_.h, scaled.h)};
        const Size grid = tile_ ? scaled : logits_;
        Size valid = whole_.w ? Size{std::min(scaled.w, grid.w), std::min(scaled.h, grid.h)} : grid;
        std::vector<uint8_t> ids(valid.Area());
        std::vector<float> scores;
        const auto queued = Clock::now();
        WithRequest([&](auto &request) {
            result->request_wait_ms = Ms(queued);
            auto image =
                dvs_seg::Prepare({pixels + static_cast<size_t>(top) * row_pitch + static_cast<size_t>(left) * channels,
                                  roi, channels, row_pitch},
                                 channels_, scaled, padded, area_, lut_);
            result->preprocess_ms = Ms(started) - result->request_wait_ms;
            std::vector<float> merged;
            const float *data = nullptr;
            if (tile_) {
                merged = Tiles(request, image, scaled, padded, *result);
                data = merged.data();
            } else {
                const auto copy_begin = Clock::now();
                std::copy(image.begin(), image.end(), request.Input());
                result->preprocess_ms += Ms(copy_begin);
                const auto begin = Clock::now();
                data = request.Run();
                result->model_ms = Ms(begin);
                result->model_calls = 1;
            }
            for (int y = 0; y < valid.h; ++y)
                for (int x = 0; x < valid.w; ++x) {
                    const float *p = data + static_cast<size_t>(y) * grid.w + x;
                    const auto i = static_cast<size_t>(y) * valid.w + x;
                    int best = 0;
                    for (int c = 0; c < classes_; ++c) {
                        const float v = p[c * grid.Area()];
                        if (!std::isfinite(v))
                            throw std::runtime_error("Nonfinite model output");
                        if (v > p[best * grid.Area()])
                            best = c;
                    }
                    ids[i] = static_cast<uint8_t>(best);
                    if (best != 0) {
                        if (scores.empty()) scores.resize(valid.Area());
                        if (tile_)
                            scores[i] = p[best * grid.Area()];
                        else {
                            double sum = 0;
                            for (int c = 0; c < classes_; ++c)
                                sum += std::exp(static_cast<double>(p[c * grid.Area()] - p[best * grid.Area()]));
                            scores[i] = static_cast<float>(1 / sum);
                        }
                    }
                }
        });
        if (!scores.empty()) FinishMask(*result, roi, left, top, valid, std::move(ids), std::move(scores));
        result->total_ms = Ms(started);
        result->postprocess_ms = result->total_ms - result->request_wait_ms - result->preprocess_ms - result->model_ms;
        return result;
    }

  private:
    void FinishMask(Output &result, Size roi, int left, int top, Size valid,
                    std::vector<uint8_t> ids, std::vector<float> scores) const {
        if (!(roi == valid)) {
            const auto xs = dvs_seg::Nearest(valid.w, roi.w), ys = dvs_seg::Nearest(valid.h, roi.h);
            std::vector<uint8_t> mapped(roi.Area());
            std::vector<float> confidence(roi.Area());
            for (int y = 0; y < roi.h; ++y)
                for (int x = 0; x < roi.w; ++x) {
                    const auto i = static_cast<size_t>(y) * roi.w + x,
                               j = static_cast<size_t>(ys[y]) * valid.w + xs[x];
                    mapped[i] = ids[j];
                    confidence[i] = scores[j];
                }
            ids.swap(mapped);
            scores.swap(confidence);
        }
        dvs_seg::Filter(ids, roi, scores, rules_, &result.defects);
        if (result.defects.empty()) return;

        for (auto &defect : result.defects) {
            defect.class_name = class_names_[defect.class_id];
            defect.x += left; defect.y += top;
        }
        std::stable_sort(result.defects.begin(), result.defects.end(), [](const Defect &a, const Defect &b) {
            if (a.confidence != b.confidence) return a.confidence > b.confidence;
            return a.area > b.area;
        });
        const auto &best = result.defects.front();
        result.has_defect = true;
        result.class_id = best.class_id;
        result.class_name = best.class_name;
        result.confidence = best.confidence;
        for (int y = 0; y < roi.h; ++y)
            std::copy_n(ids.data() + static_cast<size_t>(y) * roi.w, roi.w,
                        result.mask + static_cast<size_t>(top + y) * result.mask_stride_bytes + left);
    }

    std::vector<int> Origins(int length) const {
        std::vector<int> out{0};
        while (out.back() < length - tile_)
            out.push_back(std::min(length - tile_, out.back() + tile_ - overlap_));
        return out;
    }
    template<class Request>
    std::vector<float> Tiles(Request &request, const std::vector<float> &image, Size scaled, Size padded, Output &timing) const {
        std::vector<float> sum(classes_ * scaled.Area()), weight(scaled.Area()), prob(classes_);
        const int margin = overlap_ / 2;
        const auto origins_x = Origins(padded.w), origins_y = Origins(padded.h);
        timing.model_calls = origins_x.size() * origins_y.size();
        for (int y : origins_y)
            for (int x : origins_x) {
                auto begin = Clock::now();
                float *input = request.Input();
                for (int c = 0; c < channels_; ++c)
                    for (int h = 0; h < tile_; ++h)
                        std::copy_n(image.data() + c * padded.Area() + static_cast<size_t>(y + h) * padded.w + x,
                                    tile_, input + c * input_.Area() + static_cast<size_t>(h) * tile_);
                timing.preprocess_ms += Ms(begin);
                begin = Clock::now();
                const float *logits = request.Run();
                timing.model_ms += Ms(begin);
                for (int h = 0; h < std::min(tile_, scaled.h - y); ++h)
                    for (int w = 0; w < std::min(tile_, scaled.w - x); ++w) {
                        size_t i = static_cast<size_t>(h) * tile_ + w,
                               p = static_cast<size_t>(y + h) * scaled.w + x + w;
                        float maxval = -std::numeric_limits<float>::infinity();
                        for (int c = 0; c < classes_; ++c) {
                            float v = logits[c * input_.Area() + i];
                            if (!std::isfinite(v))
                                throw std::runtime_error("Nonfinite tile logits");
                            maxval = std::max(maxval, v);
                        }
                        float total = 0;
                        for (int c = 0; c < classes_; ++c) {
                            prob[c] = std::exp(logits[c * input_.Area() + i] - maxval);
                            total += prob[c];
                        }
                        float wx =
                            ((x > 0 && w < margin) || (x + tile_ < padded.w && w >= tile_ - margin)) ? 1e-4f : 1.f;
                        float wy =
                            ((y > 0 && h < margin) || (y + tile_ < padded.h && h >= tile_ - margin)) ? 1e-4f : 1.f;
                        weight[p] += wx * wy;
                        for (int c = 0; c < classes_; ++c)
                            sum[c * scaled.Area() + p] += wx * wy * prob[c] / total;
                    }
            }
        for (int c = 0; c < classes_; ++c)
            for (size_t i = 0; i < weight.size(); ++i)
                sum[c * scaled.Area() + i] /= weight[i];
        return sum;
    }
};

#undef DVS_SEG_HAS_ONNXRUNTIME
#pragma pop_macro("max")
#pragma pop_macro("min")
