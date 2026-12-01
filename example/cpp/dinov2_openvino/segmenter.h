#pragma once
#include "vision_runtime_c.h"
#include <memory>
#include <stdexcept>

// Keep one Segmenter alive for the inspection run. Input is borrowed until Infer returns.
class Segmenter {
public:
    enum class Device { CPU, GPU };
    using Result = std::unique_ptr<dv_result, decltype(&dv_release_result)>;

    Segmenter(const char* json_path_utf8, Device device, int cpu_threads = 4) {
        const char* backend = device == Device::GPU ? "openvino:GPU" : "openvino:CPU";
        dv_session_options opts{sizeof(opts), DV_ABI_VERSION, backend, cpu_threads};
        dv_session* session = nullptr;
        if (dv_create_session(json_path_utf8, &opts, &session) != DV_STATUS_OK)
            throw std::runtime_error(dv_last_error(nullptr));
        session_.reset(session);
    }

    // 1 = BW8, 3 = BGR8, 4 = BGRA8. Row pitch is in bytes, including ROI padding.
    Result Infer(const uint8_t* pixels, int width, int height, int channels, int row_pitch) const {
        dv_image_view view{sizeof(view), DV_ABI_VERSION, pixels, width, height, channels, row_pitch};
        dv_result* raw = nullptr;
        if (dv_infer(session_.get(), &view, &raw) != DV_STATUS_OK)
            throw std::runtime_error(dv_last_error(session_.get()));
        Result result(raw, dv_release_result);
        if (!result || result->kind != DV_RESULT_SEGMENTATION || !result->mask)
            throw std::runtime_error("Expected a segmentation class-ID mask. Check model.json.");
        return result;
    }

private:
    std::unique_ptr<dv_session, decltype(&dv_close_session)> session_{nullptr, dv_close_session};
};
