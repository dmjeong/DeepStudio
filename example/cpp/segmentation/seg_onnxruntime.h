#pragma once
#include <onnxruntime_cxx_api.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <condition_variable>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace dvs_seg {
// One CPU session, with private input and output tensors per concurrent ROI.
class OrtSemantic {
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "DeepStudio.Segmenter"};
    Ort::MemoryInfo memory_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::unique_ptr<Ort::Session> session_;
    std::string input_name_, output_name_;
    std::vector<int64_t> input_shape_, output_shape_;
    int threads_, request_count_;
    std::string optimization_;

    static size_t Elements(const std::vector<int64_t> &shape) {
        size_t count = 1;
        for (const auto dimension : shape) {
            if (dimension <= 0 || static_cast<uint64_t>(dimension) > (std::numeric_limits<size_t>::max)() / count)
                throw std::invalid_argument("Invalid ONNX segmentation tensor dimensions");
            count *= static_cast<size_t>(dimension);
        }
        return count;
    }

  public:
    using Source = std::variant<std::filesystem::path, std::string_view>;

    class Request {
        OrtSemantic &owner_;
        std::vector<float> input_, output_;
        Ort::Value input_tensor_, output_tensor_;

      public:
        explicit Request(OrtSemantic &owner)
            : owner_(owner), input_(Elements(owner.input_shape_)), output_(Elements(owner.output_shape_)),
              input_tensor_(Ort::Value::CreateTensor<float>(owner.memory_, input_.data(), input_.size(),
                                                            owner.input_shape_.data(), owner.input_shape_.size())),
              output_tensor_(Ort::Value::CreateTensor<float>(owner.memory_, output_.data(), output_.size(),
                                                             owner.output_shape_.data(), owner.output_shape_.size())) {}
        Request(const Request &) = delete;
        Request &operator=(const Request &) = delete;

        float *Input() { return input_.data(); }
        const float *Run() {
            const char *inputs[]{owner_.input_name_.c_str()}, *outputs[]{owner_.output_name_.c_str()};
            owner_.session_->Run(Ort::RunOptions{nullptr}, inputs, &input_tensor_, 1, outputs, &output_tensor_, 1);
            return output_.data();
        }
    };

  private:
    std::mutex mutex_;
    std::condition_variable available_;
    std::vector<std::unique_ptr<Request>> idle_;

  public:
    class Lease {
        friend class OrtSemantic;
        OrtSemantic &owner_;
        std::unique_ptr<Request> request_;
        Lease(OrtSemantic &owner, std::unique_ptr<Request> request)
            : owner_(owner), request_(std::move(request)) {}

      public:
        Lease(const Lease &) = delete;
        Lease &operator=(const Lease &) = delete;
        Lease(Lease &&) noexcept = default;
        Request &Get() const { return *request_; }
        ~Lease() {
            if (!request_)
                return;
            {
                const std::lock_guard<std::mutex> lock(owner_.mutex_);
                owner_.idle_.push_back(std::move(request_));
            }
            owner_.available_.notify_one();
        }
    };

    Lease Acquire() {
        std::unique_lock<std::mutex> lock(mutex_);
        available_.wait(lock, [this] { return !idle_.empty(); });
        auto request = std::move(idle_.back());
        idle_.pop_back();
        return Lease(*this, std::move(request));
    }

    int out_w = 0, out_h = 0;
    const std::string device_name = "ONNX Runtime CPU";

    OrtSemantic(const Source &source, const std::string &input_name, const std::string &output_name,
                int channels, int height, int width, int classes, int threads, int parallel_requests,
                const nlohmann::json &doc)
        : input_name_(input_name), output_name_(output_name), input_shape_{1, channels, height, width},
          threads_(threads), request_count_(parallel_requests) {
        if (threads < 0 || parallel_requests < 1)
            throw std::invalid_argument("Invalid ONNX Runtime threads or parallel requests");
        const auto tuning = doc.value("onnxruntime", nlohmann::json::object());
        optimization_ = tuning.value("graph_optimization_level", std::string("all"));
        if (optimization_ != "all" && optimization_ != "basic" && optimization_ != "disabled")
            throw std::invalid_argument("Unsupported ONNX Runtime graph optimization level");
        Ort::SessionOptions options;
        options.SetGraphOptimizationLevel(optimization_ == "all" ? ORT_ENABLE_ALL :
                                          optimization_ == "basic" ? ORT_ENABLE_BASIC : ORT_DISABLE_ALL);
        options.SetExecutionMode(ORT_SEQUENTIAL);
        if (threads > 0)
            options.SetIntraOpNumThreads(threads);
        if (tuning.contains("allow_spinning"))
            options.AddConfigEntry("session.intra_op.allow_spinning", tuning.at("allow_spinning").get<bool>() ? "1" : "0");
        if (tuning.contains("dynamic_block_base")) {
            const auto &block = tuning.at("dynamic_block_base");
            if (!block.is_number_integer() || block.get<double>() < 0 ||
                block.get<double>() > (std::numeric_limits<int>::max)())
                throw std::invalid_argument("Invalid ONNX Runtime dynamic block base");
            if (block.get<int>() != 0)
                options.AddConfigEntry("session.dynamic_block_base", std::to_string(block.get<int>()).c_str());
        }
        if (const auto *file = std::get_if<std::filesystem::path>(&source)) {
            session_ = std::make_unique<Ort::Session>(env_, file->c_str(), options);
        } else {
            const auto bytes = std::get<std::string_view>(source);
            session_ = std::make_unique<Ort::Session>(env_, bytes.data(), bytes.size(), options);
        }
        ValidateContract(classes);
        idle_.reserve(static_cast<size_t>(request_count_));
        for (int i = 0; i < request_count_; ++i)
            idle_.push_back(std::make_unique<Request>(*this));
    }

    std::string RuntimeDetails() const {
        return std::string("runtime=onnxruntime ort_version=") + OrtGetApiBase()->GetVersionString() +
               " device=CPU requested_threads=" + std::to_string(threads_) +
               " requests=" + std::to_string(request_count_) + " graph_optimization=" + optimization_;
    }

  private:
    void ValidateContract(int classes) {
        Ort::AllocatorWithDefaultOptions allocator;
        if (session_->GetInputCount() != 1 || session_->GetOutputCount() != 1 ||
            input_name_ != session_->GetInputNameAllocated(0, allocator).get() ||
            output_name_ != session_->GetOutputNameAllocated(0, allocator).get())
            throw std::invalid_argument("ONNX segmentation tensor names disagree with JSON");

        const auto input_type = session_->GetInputTypeInfo(0), output_type = session_->GetOutputTypeInfo(0);
        const auto input = input_type.GetTensorTypeAndShapeInfo(), output = output_type.GetTensorTypeAndShapeInfo();
        const auto shape = input.GetShape();
        output_shape_ = output.GetShape();
        if (input.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            output.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT || shape.size() != 4 ||
            (shape[0] != 1 && shape[0] != -1) || shape[1] != input_shape_[1] ||
            shape[2] != input_shape_[2] || shape[3] != input_shape_[3])
            throw std::invalid_argument("ONNX segmentation input dimensions or tensor types disagree with JSON");

        if (output_shape_.size() != 4 || (output_shape_[0] != 1 && output_shape_[0] != -1) ||
            (output_shape_[1] != classes && output_shape_[1] != -1))
            throw std::invalid_argument("Expected FP32 NCHW segmentation logits matching JSON");
        if (std::find(output_shape_.begin(), output_shape_.end(), -1) != output_shape_.end()) {
            // Some exporters leave the fixed-input logit dimensions symbolic.
            std::vector<float> pixels(Elements(input_shape_));
            auto tensor = Ort::Value::CreateTensor<float>(memory_, pixels.data(), pixels.size(),
                                                          input_shape_.data(), input_shape_.size());
            const char *inputs[]{input_name_.c_str()}, *outputs[]{output_name_.c_str()};
            const auto logits = session_->Run(Ort::RunOptions{nullptr}, inputs, &tensor, 1, outputs, 1);
            output_shape_ = logits.front().GetTensorTypeAndShapeInfo().GetShape();
        }
        if (output_shape_.size() != 4 || output_shape_[0] != 1 || output_shape_[1] != classes ||
            output_shape_[2] < 1 || output_shape_[2] > 65536 || output_shape_[3] < 1 || output_shape_[3] > 65536)
            throw std::invalid_argument("Expected FP32 NCHW segmentation logits matching JSON");
        out_h = static_cast<int>(output_shape_[2]);
        out_w = static_cast<int>(output_shape_[3]);
    }
};
} // namespace dvs_seg
