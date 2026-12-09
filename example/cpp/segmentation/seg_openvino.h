#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
// Match the element-type spelling used by Intel's umbrella header without importing
// its preprocessing color enum (GRAY can already belong to the host application).
#pragma push_macro("BOOLEAN")
#undef BOOLEAN
#define BOOLEAN OV_BOOLEAN
#include <openvino/c/ov_core.h>
#pragma pop_macro("BOOLEAN")
#include <algorithm>
#include <array>
#include <condition_variable>
#include <filesystem>
#include <memory>
#include <mutex>
#include <vector>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>

namespace dvs_seg {
// Use the vendor C ABI, including when the host is built with VS2017.
// Windows resolves these functions at runtime; no OpenVINO import library is linked.
class Vino {
#ifdef _WIN32
    struct Module {
        HMODULE handle;
        Module() {
            const wchar_t *dir = _wgetenv(L"DVS_OPENVINO_BIN");
            if (dir && *dir) {
                const auto file = std::filesystem::absolute(dir) / L"openvino_c.dll";
                handle = LoadLibraryExW(file.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
            } else {
                handle = LoadLibraryExW(L"openvino_c.dll", nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
            }
            if (!handle)
                throw std::runtime_error("Cannot load openvino_c.dll. Check the x64 runtime and TBB DLLs beside "
                                         "the EXE or DVS_OPENVINO_BIN. Windows error " +
                                         std::to_string(GetLastError()));
        }
        ~Module() { FreeLibrary(handle); }
        template <class F> F Resolve(const char *symbol) const {
            auto p = GetProcAddress(handle, symbol);
            if (!p)
                throw std::runtime_error(std::string("OpenVINO C runtime is missing ") + symbol);
            return reinterpret_cast<F>(p);
        }
    } module_;
#define DVS_OV_BIND(name) decltype(&::name) name = module_.Resolve<decltype(&::name)>(#name)
#else
#define DVS_OV_BIND(name) decltype(&::name) name = &::name
#endif
    DVS_OV_BIND(ov_core_create);
    DVS_OV_BIND(ov_core_free);
#ifdef _WIN32
    DVS_OV_BIND(ov_core_read_model_unicode);
#else
    DVS_OV_BIND(ov_core_read_model);
#endif
    DVS_OV_BIND(ov_model_free);
    DVS_OV_BIND(ov_model_inputs_size);
    DVS_OV_BIND(ov_model_outputs_size);
    DVS_OV_BIND(ov_model_const_input_by_name);
    DVS_OV_BIND(ov_model_const_output_by_name);
    DVS_OV_BIND(ov_output_const_port_free);
    DVS_OV_BIND(ov_port_get_partial_shape);
    DVS_OV_BIND(ov_partial_shape_free);
    DVS_OV_BIND(ov_model_reshape);
    DVS_OV_BIND(ov_core_get_property);
    DVS_OV_BIND(ov_core_compile_model);
    DVS_OV_BIND(ov_compiled_model_free);
    DVS_OV_BIND(ov_compiled_model_create_infer_request);
    DVS_OV_BIND(ov_infer_request_free);
    DVS_OV_BIND(ov_infer_request_get_tensor);
    DVS_OV_BIND(ov_infer_request_infer);
    DVS_OV_BIND(ov_tensor_data);
    DVS_OV_BIND(ov_tensor_get_shape);
    DVS_OV_BIND(ov_tensor_get_element_type);
    DVS_OV_BIND(ov_shape_free);
    DVS_OV_BIND(ov_tensor_free);
    DVS_OV_BIND(ov_free);
    DVS_OV_BIND(ov_get_error_info);
    DVS_OV_BIND(ov_get_last_err_msg);
#undef DVS_OV_BIND

    template <class T> struct Owned {
        void (*release)(T *);
        T *p = nullptr;
        ~Owned() {
            if (p)
                release(p);
        }
    };
    Owned<ov_core_t> core_{ov_core_free};
    Owned<ov_compiled_model_t> compiled_{ov_compiled_model_free};

    void Check(ov_status_e s) const {
        if (s == OK)
            return;
        std::unique_ptr<const char, decltype(ov_free)> detail(ov_get_last_err_msg(), ov_free);
        throw std::runtime_error(std::string("OpenVINO: ") + (detail && *detail ? detail.get() : ov_get_error_info(s)));
    }
    std::vector<int64_t> Shape(ov_tensor_t *tensor, ov_element_type_e expected = F32) const {
        ov_element_type_e type{};
        Check(ov_tensor_get_element_type(tensor, &type));
        if (type != expected) throw std::invalid_argument("Unexpected OpenVINO tensor element type");
        ov_shape_t shape{};
        Check(ov_tensor_get_shape(tensor, &shape));
        std::vector<int64_t> dims(shape.dims, shape.dims + shape.rank);
        Check(ov_shape_free(&shape));
        return dims;
    }
  public:
    struct InputSpec {
        std::string name;
        std::vector<int64_t> dimensions;
        ov_element_type_e type = F32;
        int dynamic_axis = -1;
    };
    std::string device_name;
  private:
    std::vector<InputSpec> inputs_;
    std::vector<std::string> output_names_;

  public:
    // A request owns both tensors. Keep it checked out until its logits have been consumed.
    class Request {
        friend class Vino;
        Vino &owner_;
        Owned<ov_infer_request_t> request_;
        std::vector<std::unique_ptr<Owned<ov_tensor_t>>> inputs_;
        std::vector<std::unique_ptr<Owned<ov_tensor_t>>> outputs_;
      public:
        explicit Request(Vino &owner) : owner_(owner), request_{owner.ov_infer_request_free} {
            owner.Check(owner.ov_compiled_model_create_infer_request(owner.compiled_.p, &request_.p));
            for (const auto &spec : owner.inputs_) {
                auto input = std::make_unique<Owned<ov_tensor_t>>();
                input->release = owner.ov_tensor_free;
                owner.Check(owner.ov_infer_request_get_tensor(request_.p, spec.name.c_str(), &input->p));
                inputs_.push_back(std::move(input));
            }
            for (const auto &name : owner.output_names_) {
                auto out = std::make_unique<Owned<ov_tensor_t>>();
                out->release = owner.ov_tensor_free;
                owner.Check(owner.ov_infer_request_get_tensor(request_.p, name.c_str(), &out->p));
                outputs_.push_back(std::move(out));
            }
        }
        Request(const Request &) = delete;
        Request &operator=(const Request &) = delete;
        int64_t *IntegerInput(size_t index) {
            if (owner_.inputs_.at(index).type != I64) throw std::logic_error("Expected int64 input");
            void *ptr = nullptr;
            owner_.Check(owner_.ov_tensor_data(inputs_.at(index)->p, &ptr));
            return static_cast<int64_t *>(ptr);
        }
        float *Input(size_t index = 0) {
            if (owner_.inputs_.at(index).type != F32) throw std::logic_error("Expected float input");
            void *ptr = nullptr;
            owner_.Check(owner_.ov_tensor_data(inputs_.at(index)->p, &ptr));
            return static_cast<float *>(ptr);
        }
        const float *Run() {
            owner_.Check(owner_.ov_infer_request_infer(request_.p));
            return Output(0);
        }
        const float *Output(size_t index) const {
            void *ptr = nullptr;
            owner_.Check(owner_.ov_tensor_data(outputs_.at(index)->p, &ptr));
            return static_cast<const float *>(ptr);
        }
    };

  private:
    std::mutex mutex_;
    std::condition_variable available_;
    std::vector<std::unique_ptr<Request>> idle_;
    int requested_threads_ = 0, request_count_ = 0;

  public:
    class Lease {
        friend class Vino;
        Vino &owner_;
        std::unique_ptr<Request> request_;
        Lease(Vino &owner, std::unique_ptr<Request> request) : owner_(owner), request_(std::move(request)) {}
      public:
        Lease(const Lease &) = delete;
        Lease &operator=(const Lease &) = delete;
        Request &Get() const { return *request_; }
        ~Lease() {
            {
                std::lock_guard<std::mutex> lock(owner_.mutex_);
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

    // Query the compiled model on demand. Keep diagnostic queries off the ROI path.
    std::string RuntimeDetails() const {
#ifdef _WIN32
        auto get_version = module_.Resolve<decltype(&::ov_get_openvino_version)>("ov_get_openvino_version");
        auto free_version = module_.Resolve<decltype(&::ov_version_free)>("ov_version_free");
        auto get_property = module_.Resolve<decltype(&::ov_compiled_model_get_property)>(
            "ov_compiled_model_get_property");
#else
        auto get_version = &::ov_get_openvino_version;
        auto free_version = &::ov_version_free;
        auto get_property = &::ov_compiled_model_get_property;
#endif
        ov_version_t version{};
        const std::unique_ptr<ov_version_t, decltype(free_version)> release_version(&version, free_version);
        const auto status = get_version(&version);
        const char *build = status == OK && version.buildNumber ? version.buildNumber : "unavailable";
        const auto property = [&](const char *key) -> std::string {
            char *value = nullptr;
            const auto code = get_property(compiled_.p, key, &value);
            const std::unique_ptr<const char, decltype(ov_free)> release_value(value, ov_free);
            return code == OK && value ? value : "unavailable";
        };
        return std::string("ov_build=") + build + " threads=" + property("INFERENCE_NUM_THREADS") +
            " streams=" + property("NUM_STREAMS") + " requested_threads=" + std::to_string(requested_threads_) +
            " requests=" + std::to_string(request_count_) + " cpu_pinning=" + property("ENABLE_CPU_PINNING");
    }

    Vino(const Vino &) = delete;
    Vino &operator=(const Vino &) = delete;
    int out_w = 0, out_h = 0;
    std::vector<std::vector<int64_t>> output_shapes;
    using Source = std::variant<std::filesystem::path, std::string_view>;
    Vino(const Source &source, const std::string &input_name, const std::string &output_name, int c,
         int h, int w, int classes, bool gpu, int threads, int parallel_requests)
        : Vino(source, input_name, output_name, c, h, w, classes, std::string(gpu ? "GPU" : "CPU"),
               threads, parallel_requests) {}
    Vino(const Source &source, const std::string &input_name, const std::string &output_name, int c,
         int h, int w, int classes, const std::string &device, int threads, int parallel_requests) {
        Initialize(source, {{input_name, {1,c,h,w}, F32, 0}}, {output_name}, device, threads, parallel_requests);
        const auto &output = output_shapes.front();
        if (output.size() != 4 || output[0] != 1 || output[1] != classes || output[2] < 1 ||
            output[2] > 65536 || output[3] < 1 || output[3] > 65536)
            throw std::runtime_error("Expected FP32 NCHW segmentation logits matching JSON");
        out_h = static_cast<int>(output[2]);
        out_w = static_cast<int>(output[3]);
    }

    Vino(const Source &source, const std::string &input_name, const std::vector<std::string> &output_names,
         int c, int h, int w, const std::string &device, int threads, int parallel_requests) {
        Initialize(source, {{input_name, {1,c,h,w}, F32, 0}}, output_names, device, threads, parallel_requests);
    }

    Vino(const Source &source, const std::vector<InputSpec> &inputs, const std::vector<std::string> &outputs,
         const std::string &device, int threads, int requests) {
        Initialize(source, inputs, outputs, device, threads, requests);
    }
  private:
    void Initialize(const Source &source, const std::vector<InputSpec> &specs, const std::vector<std::string> &output_names,
                    const std::string &device, int threads, int parallel_requests) {
        inputs_ = specs;
        output_names_ = output_names;
        if (parallel_requests < 1)
            throw std::invalid_argument("parallel_requests must be at least 1");
        requested_threads_ = threads;
        request_count_ = parallel_requests;
        Check(ov_core_create(&core_.p));
        Owned<ov_model_t> model{ov_model_free};
        if (const auto *file = std::get_if<std::filesystem::path>(&source)) {
#ifdef _WIN32
            Check(ov_core_read_model_unicode(core_.p, file->c_str(), L"", &model.p));
#else
            Check(ov_core_read_model(core_.p, file->c_str(), "", &model.p));
#endif
        } else {
            const auto bytes = std::get<std::string_view>(source);
            // Embedded ONNX weights; pass the exact byte count (the protobuf contains NULs).
#ifdef _WIN32
            // Older runtimes can still open plain JSON/ONNX without this entry point.
            auto read_buffer = module_.Resolve<decltype(&::ov_core_read_model_from_memory_buffer)>(
                "ov_core_read_model_from_memory_buffer");
#else
            auto read_buffer = &ov_core_read_model_from_memory_buffer;
#endif
            Check(read_buffer(core_.p, bytes.data(), bytes.size(), nullptr, &model.p));
        }
        size_t inputs = 0, outputs = 0;
        Check(ov_model_inputs_size(model.p, &inputs));
        Check(ov_model_outputs_size(model.p, &outputs));
        if (inputs != specs.size() || inputs == 0 || outputs != output_names.size() || outputs == 0)
            throw std::runtime_error("Input/output count does not match the export");
        for (const auto &name : output_names) {
            Owned<ov_output_const_port_t> out{ov_output_const_port_free};
            Check(ov_model_const_output_by_name(model.p, name.c_str(), &out.p));
        }
        std::vector<const char*> names;
        std::vector<std::vector<ov_dimension_t>> dimensions;
        std::vector<ov_partial_shape_t> fixed;
        for (const auto &spec : specs) {
            Owned<ov_output_const_port_t> in{ov_output_const_port_free};
            Check(ov_model_const_input_by_name(model.p, spec.name.c_str(), &in.p));
            ov_partial_shape_t shape{};
            Check(ov_port_get_partial_shape(in.p, &shape));
            const auto rank = static_cast<int64_t>(spec.dimensions.size());
            bool valid = shape.rank.min == rank && shape.rank.max == rank;
            bool reshape = false;
            for (int64_t i = 0; valid && i < rank; ++i) {
                auto d = shape.dims[i];
                const auto n = spec.dimensions[i];
                if (d.min == n && d.max == n) continue;
                valid = i == spec.dynamic_axis && d.min <= n && (d.max < 0 || d.max >= n);
                reshape = true;
            }
            ov_partial_shape_free(&shape);
            if (!valid) throw std::invalid_argument("Input dimensions disagree with export: " + spec.name);
            if (reshape) {
                names.push_back(spec.name.c_str());
                dimensions.emplace_back();
                for (auto n : spec.dimensions) dimensions.back().push_back({n,n});
                fixed.push_back({{rank,rank},dimensions.back().data()});
            }
        }
        if (!fixed.empty()) Check(ov_model_reshape(model.p, names.data(), fixed.data(), fixed.size()));
        const std::string count = std::to_string(threads);
        const std::string streams = std::to_string(parallel_requests);
        if (device == "CPU" && threads > 0)
            Check(ov_core_compile_model(core_.p, model.p, "CPU", 8, &compiled_.p, "PERFORMANCE_HINT", "LATENCY",
                                        "INFERENCE_PRECISION_HINT", "f32", "NUM_STREAMS", streams.c_str(),
                                        "INFERENCE_NUM_THREADS", count.c_str()));
        else
            Check(ov_core_compile_model(core_.p, model.p, device.c_str(), 6, &compiled_.p, "PERFORMANCE_HINT",
                                        "LATENCY", "INFERENCE_PRECISION_HINT", "f32", "NUM_STREAMS", streams.c_str()));
        idle_.reserve(parallel_requests);
        for (int i = 0; i < parallel_requests; ++i)
            idle_.push_back(std::make_unique<Request>(*this));
        const auto &request = *idle_.front();
        for (size_t i = 0; i < specs.size(); ++i)
            if (Shape(request.inputs_[i]->p, specs[i].type) != specs[i].dimensions)
                throw std::invalid_argument("Compiled input dimensions disagree with export");
        char *full_name = nullptr;
        Check(ov_core_get_property(core_.p, device.c_str(), "FULL_DEVICE_NAME", &full_name));
        const std::unique_ptr<char, decltype(ov_free)> name(full_name, ov_free);
        device_name = full_name ? full_name : device;
        for (const auto &out : request.outputs_) output_shapes.push_back(Shape(out->p));
    }
};
} // namespace dvs_seg
