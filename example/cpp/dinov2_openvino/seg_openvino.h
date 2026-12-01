#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#pragma push_macro("BOOLEAN")
#include <openvino/c/openvino.h>
#pragma pop_macro("BOOLEAN")
#include <algorithm>
#include <array>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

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
    DVS_OV_BIND(ov_model_reshape_single_input);
    DVS_OV_BIND(ov_core_compile_model);
    DVS_OV_BIND(ov_compiled_model_free);
    DVS_OV_BIND(ov_compiled_model_create_infer_request);
    DVS_OV_BIND(ov_infer_request_free);
    DVS_OV_BIND(ov_infer_request_get_input_tensor);
    DVS_OV_BIND(ov_infer_request_get_output_tensor);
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
    Owned<ov_infer_request_t> request_{ov_infer_request_free};
    Owned<ov_tensor_t> input_{ov_tensor_free}, output_{ov_tensor_free};

    void Check(ov_status_e s) const {
        if (s == OK)
            return;
        std::unique_ptr<const char, decltype(ov_free)> detail(ov_get_last_err_msg(), ov_free);
        throw std::runtime_error(std::string("OpenVINO: ") + (detail && *detail ? detail.get() : ov_get_error_info(s)));
    }
    std::array<int64_t, 4> Shape(ov_tensor_t *tensor) const {
        ov_element_type_e type{};
        Check(ov_tensor_get_element_type(tensor, &type));
        ov_shape_t shape{};
        Check(ov_tensor_get_shape(tensor, &shape));
        std::array<int64_t, 4> result{};
        if (type == F32 && shape.rank == 4)
            std::copy_n(shape.dims, 4, result.begin());
        Check(ov_shape_free(&shape));
        return result;
    }

  public:
    Vino(const Vino &) = delete;
    Vino &operator=(const Vino &) = delete;
    int out_w, out_h;
    Vino(const std::filesystem::path &file, const std::string &input_name, const std::string &output_name, int c,
         int h, int w, int classes, bool gpu, int threads) {
        Check(ov_core_create(&core_.p));
        Owned<ov_model_t> model{ov_model_free};
#ifdef _WIN32
        Check(ov_core_read_model_unicode(core_.p, file.c_str(), L"", &model.p));
#else
        Check(ov_core_read_model(core_.p, file.c_str(), "", &model.p));
#endif
        size_t inputs = 0, outputs = 0;
        Check(ov_model_inputs_size(model.p, &inputs));
        Check(ov_model_outputs_size(model.p, &outputs));
        if (inputs != 1 || outputs != 1)
            throw std::runtime_error("Expected a single-input single-output segmentation model");
        Owned<ov_output_const_port_t> in{ov_output_const_port_free}, out{ov_output_const_port_free};
        Check(ov_model_const_input_by_name(model.p, input_name.c_str(), &in.p));
        Check(ov_model_const_output_by_name(model.p, output_name.c_str(), &out.p));
        ov_partial_shape_t shape{};
        Check(ov_port_get_partial_shape(in.p, &shape));
        const std::array<int64_t, 4> wanted{1, c, h, w};
        bool valid = shape.rank.min == 4 && shape.rank.max == 4;
        bool reshape = false;
        if (valid) {
            const auto batch = shape.dims[0];
            valid = batch.min <= 1 && (batch.max < 0 || batch.max >= 1);
            reshape = batch.min != 1 || batch.max != 1;
            for (int i = 1; i < 4; ++i)
                valid = valid && shape.dims[i].min == wanted[i] && shape.dims[i].max == wanted[i];
        }
        ov_partial_shape_free(&shape);
        if (!valid)
            throw std::runtime_error("Model input dimensions disagree with JSON");
        if (reshape) {
            ov_dimension_t dims[4] = {{1, 1}, {c, c}, {h, h}, {w, w}};
            ov_partial_shape_t fixed{{4, 4}, dims};
            Check(ov_model_reshape_single_input(model.p, fixed));
        }
        const std::string count = std::to_string(threads);
        if (!gpu && threads > 0)
            Check(ov_core_compile_model(core_.p, model.p, "CPU", 8, &compiled_.p, "PERFORMANCE_HINT", "LATENCY",
                                        "INFERENCE_PRECISION_HINT", "f32", "NUM_STREAMS", "1",
                                        "INFERENCE_NUM_THREADS", count.c_str()));
        else
            Check(ov_core_compile_model(core_.p, model.p, gpu ? "GPU" : "CPU", 6, &compiled_.p, "PERFORMANCE_HINT",
                                        "LATENCY", "INFERENCE_PRECISION_HINT", "f32", "NUM_STREAMS", "1"));
        Check(ov_compiled_model_create_infer_request(compiled_.p, &request_.p));
        Check(ov_infer_request_get_input_tensor(request_.p, &input_.p));
        Check(ov_infer_request_get_output_tensor(request_.p, &output_.p));
        auto output = Shape(output_.p);
        if (Shape(input_.p) != wanted || output[0] != 1 || output[1] != classes || output[2] < 1 ||
            output[2] > 65536 || output[3] < 1 || output[3] > 65536)
            throw std::runtime_error("Expected FP32 NCHW segmentation logits matching JSON");
        out_h = static_cast<int>(output[2]);
        out_w = static_cast<int>(output[3]);
    }
    float *Input() {
        void *ptr = nullptr;
        Check(ov_tensor_data(input_.p, &ptr));
        return static_cast<float *>(ptr);
    }
    const float *Run() {
        Check(ov_infer_request_infer(request_.p));
        void *ptr = nullptr;
        Check(ov_tensor_data(output_.p, &ptr));
        return static_cast<const float *>(ptr);
    }
};
} // namespace dvs_seg
