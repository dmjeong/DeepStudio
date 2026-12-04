#pragma once
#if defined(_MSC_VER)
// Manual VS projects must also add the SDK lib folder to the library search path.
#pragma comment(lib, "onnxruntime.lib")
#if _MSC_VER < 1916
#error Use Visual Studio 2017 15.9 (v141 14.16) or newer.
#endif
#if !defined(_MSVC_LANG) || _MSVC_LANG < 201703L
#error Enable C++17: Project Properties > C/C++ > Language > /std:c++17.
#endif
#if !defined(__cpp_noexcept_function_type)
#error Enable /Zc:noexceptTypes and remove /Zc:noexceptTypes- before including ONNX Runtime.
#endif
#endif
#include "bw8_preprocess.h"
#include "model_crypto.h"
#include <onnxruntime_cxx_api.h>
#include <nlohmann/json.hpp>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace dvs_bw8 {
struct ClassScore { int class_id; std::string class_name; float confidence; };
struct Result {
    int class_id;
    std::string class_name;
    float confidence;
    std::vector<float> probabilities;
    double preprocess_ms, model_ms, postprocess_ms, inference_ms;
    std::vector<ClassScore> ranked_classes;
};

// No OpenCV, Python, or application SDK dependency. An EImageBW8 remains owned
// by the caller. Keep its pixels alive and unchanged until InferBW8 returns.
// Create once at startup. Default calls borrow independent reusable scratch;
// concurrent callers automatically grow the workspace pool as needed. No worker
// count or thread ID is required. Join callers before destroying the Classifier;
// image/ROI pixels must remain stable during the call.
class Classifier {
public:
    class Context {
    public:
        ~Context() = default;
        Context(const Context&) = delete;
        Context& operator=(const Context&) = delete;
    private:
        friend class Classifier;
        Context(const Classifier* owner, const Preprocessor& processor,
                int width, int height, int channels, int classes)
            : owner_(owner), preprocess_(processor),
              input_(static_cast<size_t>(width) * height * channels), output_(classes) {
            if (owner_->run_) return; // OpenVINO requests already own their tensors.
            const std::array<int64_t, 4> shape{1, channels, height, width};
            const std::array<int64_t, 2> result_shape{1, classes};
            const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            input_tensor_ = Ort::Value::CreateTensor<float>(memory, input_.data(), input_.size(), shape.data(), 4);
            output_tensor_ = Ort::Value::CreateTensor<float>(memory, output_.data(), output_.size(), result_shape.data(), 2);
        }
        const Classifier* owner_;
        Preprocessor preprocess_;
        std::vector<float> input_, output_;
        Ort::Value input_tensor_{nullptr}, output_tensor_{nullptr};
        std::mutex mutex_;
    };

private:
    struct Workspace {
        explicit Workspace(std::unique_ptr<Context> value) : context(std::move(value)) {}
        std::unique_ptr<Context> context;
        bool busy = false; // Access only under pool_mutex_.
    };
    class WorkspaceLease {
    public:
        WorkspaceLease(Classifier& owner, Workspace& workspace) noexcept
            : owner_(owner), workspace_(workspace) {}
        ~WorkspaceLease() {
            const std::lock_guard<std::mutex> lock(owner_.pool_mutex_);
            workspace_.busy = false;
        }
        WorkspaceLease(const WorkspaceLease&) = delete;
        WorkspaceLease& operator=(const WorkspaceLease&) = delete;
    private:
        Classifier& owner_;
        Workspace& workspace_;
    };
    Workspace& BorrowWorkspace() {
        const std::lock_guard<std::mutex> lock(pool_mutex_);
        for (auto& workspace : workspaces_) {
            if (!workspace->busy) {
                workspace->busy = true;
                return *workspace;
            }
        }
        // A busy workspace is never reused. Grow only when all are in use;
        // heap-owned Workspace/Context addresses survive vector reallocation.
        auto workspace = std::make_unique<Workspace>(CreateContext());
        workspace->busy = true;
        workspaces_.push_back(std::move(workspace));
        return *workspaces_.back();
    }

public:

    using Runner = std::function<void(const std::vector<float>&, std::vector<float>&)>;
    using VisitTiles = std::function<void(Image, const std::function<void(Image)>&)>;
    Classifier(const dvs_crypto::Package& package, Runner run, VisitTiles tiles)
        : run_(std::move(run)), tiles_(std::move(tiles)) {
        if (!run_) throw std::invalid_argument("Missing inference runner");
        Initialize(package.Config(), {}, &package, {nullptr, 0, 0, 0});
    }

    Classifier(const Classifier&) = delete;
    Classifier& operator=(const Classifier&) = delete;
    Classifier(Classifier&&) = delete;
    Classifier& operator=(Classifier&&) = delete;

    explicit Classifier(const std::filesystem::path& json_path,
                        Image startup_image = {nullptr, 0, 0, 0}) {
        Initialize(ReadJson(json_path), json_path, nullptr, startup_image);
    }
    explicit Classifier(const dvs_crypto::Package& package, Image startup_image = {nullptr, 0, 0, 0}) {
        Initialize(package.Config(), {}, &package, startup_image);
    }
    Classifier(const std::filesystem::path& encrypted_path, const dvs_crypto::Key& key,
               Image startup_image = {nullptr, 0, 0, 0})
        : Classifier(dvs_crypto::Package(encrypted_path, key), startup_image) {}
private:
    static nlohmann::json ReadJson(const std::filesystem::path& path) {
        std::ifstream file(path);
        if (!file) throw std::runtime_error("Cannot open model JSON: " + path.u8string());
        return nlohmann::json::parse(file);
    }
    void Initialize(const nlohmann::json& doc, const std::filesystem::path& json_path,
                    const dvs_crypto::Package* package, Image startup_image) {
        auto integer = [&](const char* name) {
            const auto& v = doc.at(name);
            if (!v.is_number_integer() || v.get<double>() < 0 || v.get<double>() > INT32_MAX)
                throw std::invalid_argument(std::string("Invalid integer: ") + name);
            return v.get<int>();
        };
        const int schema = integer("schema_version");
        model_version_ = doc.value("model_version", std::string());
        if ((schema != 5 && schema != 6 && !(schema == 7 && tiles_)) || doc.at("task") != "classify")
            throw std::invalid_argument("Unsupported classification export schema");
        width_ = integer("input_width"); height_ = integer("input_height");
        const int channels = integer("input_channels"), classes = integer("num_classes");
        if (width_ < 1 || height_ < 1 || width_ > 65536 || height_ > 65536 ||
            (channels != 1 && channels != 3) || classes < 1)
            throw std::invalid_argument("Invalid model dimensions");
        channels_ = channels; classes_ = classes;
        const auto& prep = doc.at("preprocessing");
        if (prep.at("resize_implementation") != "opencv_linear_exact_v1" ||
            prep.at("interpolation") != "INTER_LINEAR_EXACT" || prep.at("antialias") != false ||
            prep.value("layout", std::string("NCHW")) != "NCHW" ||
            prep.value("value_scale", 255.0) != 255.0 ||
            prep.value("resize", std::string("bilinear")) != "bilinear" ||
            prep.value("color_order", channels == 1 ? std::string("GRAY") : std::string("RGB")) !=
                (channels == 1 ? "GRAY" : "RGB"))
            throw std::invalid_argument("Unsupported preprocessing contract; re-export from Studio");
        if (doc.contains("postprocessing") && doc.at("postprocessing").value("output", std::string("logits")) != "logits")
            throw std::invalid_argument("Expected classification logits");
        int crop_width = 0, crop_height = 0;
        if (prep.contains("center_crop") && !prep.at("center_crop").is_null()) {
            const auto& crop = prep.at("center_crop");
            if (!crop.at("width").is_number_integer() || !crop.at("height").is_number_integer() ||
                crop.at("width").get<double>() < 1 || crop.at("width").get<double>() > 65536 ||
                crop.at("height").get<double>() < 1 || crop.at("height").get<double>() > 65536)
                throw std::invalid_argument("Invalid center crop");
            crop_width = crop.at("width").get<int>(); crop_height = crop.at("height").get<int>();
        }
        auto mean = doc.at("normalize_mean").get<std::vector<float>>();
        auto stddev = doc.at("normalize_std").get<std::vector<float>>();
        if (mean.size() != static_cast<size_t>(channels)) throw std::invalid_argument("Wrong normalization channels");
        const bool native = prep.contains("original_size_region");
        if (native && (prep.at("original_size_region") != nlohmann::json::array({width_, height_}) ||
                       !prep.at("original_size_region").at(0).is_number_integer() ||
                       !prep.at("original_size_region").at(1).is_number_integer() ||
                       (crop_width && (crop_width != width_ || crop_height != height_))))
            throw std::invalid_argument("Native region must match model width and height");
        preprocess_ = std::make_unique<Preprocessor>(width_, height_, mean, stddev, tiles_ ? 0 : crop_width, tiles_ ? 0 : crop_height, native);
        names_ = doc.value("class_names", std::vector<std::string>{});
        if (!names_.empty() && names_.size() != static_cast<size_t>(classes))
            throw std::invalid_argument("Wrong class names count");
        input_name_ = doc.at("input_name").get<std::string>();
        output_name_ = doc.at("output_name").get<std::string>();
        if (!run_) InitializeOrt(doc, json_path, package, doc.contains("num_threads") ? integer("num_threads") : 0);
        std::vector<uint8_t> zero;
        if (!startup_image.data && startup_image.width == 0 && startup_image.height == 0 && startup_image.stride == 0) {
            const int w = (std::max)(width_, crop_width), h = (std::max)(height_, crop_height);
            zero.resize(static_cast<size_t>(w) * h);
            startup_image = {zero.data(), w, h, static_cast<size_t>(w)};
        }
        warmup_ms_ = InferBW8(startup_image.data, startup_image.width, startup_image.height, startup_image.stride).inference_ms;
    }

    void InitializeOrt(const nlohmann::json& doc, const std::filesystem::path& json_path,
                       const dvs_crypto::Package* package, int num_threads) {
        Ort::SessionOptions options;
        const auto tuning = doc.value("onnxruntime", nlohmann::json::object());
        if (doc.at("schema_version") == 6 && (!tuning.contains("graph_optimization_level") || !doc.contains("num_threads")))
            throw std::invalid_argument("Missing verified ONNX Runtime settings");
        const auto level = tuning.value("graph_optimization_level", std::string("all"));
        if (level != "all" && level != "basic" && level != "disabled")
            throw std::invalid_argument("Unsupported graph optimization level");
        options.SetGraphOptimizationLevel(level == "all" ? ORT_ENABLE_ALL : level == "basic" ? ORT_ENABLE_BASIC : ORT_DISABLE_ALL);
        options.SetExecutionMode(ORT_SEQUENTIAL);
        const int threads = num_threads;
        if (threads) options.SetIntraOpNumThreads(threads);
        if (tuning.contains("allow_spinning"))
            options.AddConfigEntry("session.intra_op.allow_spinning", tuning.at("allow_spinning").get<bool>() ? "1" : "0");
        if (tuning.contains("dynamic_block_base")) {
            const auto& v = tuning.at("dynamic_block_base");
            if (!v.is_number_integer() || v.get<double>() < 0 || v.get<double>() > INT32_MAX)
                throw std::invalid_argument("Invalid dynamic block base");
            options.AddConfigEntry("session.dynamic_block_base", std::to_string(v.get<int>()).c_str());
        }
        auto model_path = std::filesystem::u8path(doc.at("model_path").get<std::string>());
        if (model_path.is_relative()) model_path = json_path.parent_path() / model_path;
        session_ = package ? package->Session(env_, doc.at("model_path").get<std::string>(), options)
                           : std::make_unique<Ort::Session>(env_, model_path.c_str(), options);
        if (session_->GetInputCount() != 1 || session_->GetOutputCount() != 1)
            throw std::invalid_argument("Expected one input and one output");
        Ort::AllocatorWithDefaultOptions allocator;
        if (input_name_ != session_->GetInputNameAllocated(0, allocator).get() ||
            output_name_ != session_->GetOutputNameAllocated(0, allocator).get())
            throw std::invalid_argument("Tensor names do not match JSON");
        const auto input_type = session_->GetInputTypeInfo(0), output_type = session_->GetOutputTypeInfo(0);
        const auto input_info = input_type.GetTensorTypeAndShapeInfo(), output_info = output_type.GetTensorTypeAndShapeInfo();
        const auto shape = input_info.GetShape(), output_shape = output_info.GetShape();
        if (input_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            output_info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            shape.size() != 4 || (shape[0] > 0 && shape[0] != 1) || shape[1] != channels_ ||
            (shape[2] > 0 && shape[2] != height_) || (shape[3] > 0 && shape[3] != width_) ||
            output_shape.size() != 2 || (output_shape[0] > 0 && output_shape[0] != 1) ||
            (output_shape[1] > 0 && output_shape[1] != classes_))
            throw std::invalid_argument("Tensor shape/type does not match JSON");
    }

public:
    Result InferBW8(const void* pixels, int width, int height, size_t row_pitch) {
        auto& workspace = BorrowWorkspace();
        const WorkspaceLease lease(*this, workspace);
        return InferBW8(*workspace.context, pixels, width, height, row_pitch);
    }

    // Allocate reusable buffers once per OpenMP/std::thread worker. This does
    // not load/decrypt another model or change its verified runtime settings.
    std::unique_ptr<Context> CreateContext() {
        // Immutable prototype: only the Context's private copy is ever Run.
        return std::unique_ptr<Context>(new Context(this, *preprocess_, width_, height_, channels_, classes_));
    }

    Result InferBW8(Context& context, const void* pixels, int width, int height, size_t row_pitch) {
        if (context.owner_ != this) throw std::invalid_argument("Context belongs to another Classifier");
        const std::lock_guard<std::mutex> lock(context.mutex_);
        return InferBuffers(context.preprocess_, context.input_, context.output_,
                            context.input_tensor_, context.output_tensor_, {pixels, width, height, row_pitch});
    }

private:
    Result InferBuffers(Preprocessor& processor, std::vector<float>& input, std::vector<float>& output,
                        Ort::Value& input_tensor, Ort::Value& output_tensor, Image image) {
        const auto start = Clock::now();
        double model_ms = 0;
        auto one = [&](Image view) {
            processor.Run(view, input);
            const auto prepared = Clock::now();
            const char* input_names[] = {input_name_.c_str()};
            const char* output_names[] = {output_name_.c_str()};
            if (run_) run_(input, output);
            else session_->Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, &output_tensor, 1);
            model_ms += Milliseconds(Clock::now() - prepared);
            for (float value : output) if (!std::isfinite(value)) throw std::runtime_error("Non-finite model output");
        };
        if (tiles_) {
            std::vector<float> maxima(output.size(), -(std::numeric_limits<float>::infinity)());
            tiles_(image, [&](Image tile) {
                one(tile);
                for (size_t i = 0; i < maxima.size(); ++i) maxima[i] = (std::max)(maxima[i], output[i]);
            });
            std::copy(maxima.begin(), maxima.end(), output.begin());
        } else one(image);
        const auto inferred = Clock::now();
        Result result{};
        result.class_id = static_cast<int>(std::max_element(output.begin(), output.end()) - output.begin());
        result.class_name = names_.empty() ? "class_" + std::to_string(result.class_id) : names_[result.class_id];
        result.probabilities.resize(output.size());
        float sum = 0;
        for (size_t i = 0; i < output.size(); ++i) {
            result.probabilities[i] = std::exp(output[i] - output[result.class_id]);
            sum += result.probabilities[i];
        }
        for (auto& value : result.probabilities) value /= sum;
        result.confidence = result.probabilities[result.class_id];
        result.ranked_classes.reserve(output.size());
        for (size_t i=0;i<output.size();++i)
            result.ranked_classes.push_back({int(i), names_.empty() ? "class_"+std::to_string(i) : names_[i], result.probabilities[i]});
        std::stable_sort(result.ranked_classes.begin(),result.ranked_classes.end(),[](const ClassScore& a,const ClassScore& b) {
            return a.confidence>b.confidence;
        });
        const auto end = Clock::now();
        result.preprocess_ms = Milliseconds(inferred - start) - model_ms;
        result.model_ms = model_ms;
        result.postprocess_ms = Milliseconds(end - inferred);
        result.inference_ms = Milliseconds(end - start);
        return result;
    }

public:
    // Instantiated in the user's eVision project; accepts EImageBW8/EROIBW8.
    template<class BW8Image> Result InferEvision(BW8Image& image) {
        if (image.GetBitsPerPixel() != 8 || image.GetColPitch() != 1)
            throw std::invalid_argument("InferEvision requires BW8, not a color or BW16 image");
        return InferBW8(image.GetImagePtr(0, 0), image.GetWidth(), image.GetHeight(), image.GetRowPitch());
    }
    template<class BW8Image> Result InferEvision(Context& context, BW8Image& image) {
        if (image.GetBitsPerPixel() != 8 || image.GetColPitch() != 1)
            throw std::invalid_argument("InferEvision requires BW8, not a color or BW16 image");
        return InferBW8(context, image.GetImagePtr(0, 0), image.GetWidth(), image.GetHeight(), image.GetRowPitch());
    }
    double WarmupMilliseconds() const { return warmup_ms_; }
    // Copied at initialization; no disk I/O, decryption, or session creation.
    const std::string& ModelVersion() const noexcept { return model_version_; }
private:
    using Clock = std::chrono::steady_clock;
    static double Milliseconds(Clock::duration duration) { return std::chrono::duration<double, std::milli>(duration).count(); }
    Runner run_;
    VisitTiles tiles_;
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "BW8"};
    std::unique_ptr<Ort::Session> session_;
    std::unique_ptr<const Preprocessor> preprocess_; // Immutable prototype for new workspaces.
    int width_ = 0, height_ = 0, channels_ = 0, classes_ = 0;
    std::string input_name_, output_name_, model_version_;
    std::vector<std::string> names_;
    double warmup_ms_ = 0;
    std::mutex pool_mutex_;
    std::vector<std::unique_ptr<Workspace>> workspaces_;
};
} // namespace dvs_bw8
