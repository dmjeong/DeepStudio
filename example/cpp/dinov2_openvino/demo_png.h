#pragma once
// Only used by the file-based demonstration. A camera host supplies its own buffer.
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <vector>
#include <cstdint>
#ifdef _WIN32
#include <windows.h>
#include <wincodec.h>
#include <wrl/client.h>
#else
#include <fstream>
#include <iterator>
#include <opencv2/imgcodecs.hpp>
#endif

namespace demo {
struct Frame {
    int width, height;
    std::vector<uint8_t> bgr;
};
#ifdef _WIN32
using Microsoft::WRL::ComPtr;
class Png {
    struct Apartment {
        HRESULT status = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
        Apartment() {
            if (FAILED(status) && status != RPC_E_CHANGED_MODE)
                throw std::runtime_error("COM initialization failed");
        }
        ~Apartment() {
            if (SUCCEEDED(status))
                CoUninitialize();
        }
    } apartment_;
    ComPtr<IWICImagingFactory> factory_;
    static void Check(HRESULT hr) {
        if (FAILED(hr))
            throw std::runtime_error("Windows image codec failed: HRESULT " + std::to_string(hr));
    }

  public:
    Png() {
        Check(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                               IID_PPV_ARGS(factory_.GetAddressOf())));
    }
    Frame Read(const std::filesystem::path &path) const {
        ComPtr<IWICBitmapDecoder> decoder;
        Check(factory_->CreateDecoderFromFilename(path.c_str(), nullptr, GENERIC_READ,
                                                  WICDecodeMetadataCacheOnLoad, &decoder));
        ComPtr<IWICBitmapFrameDecode> frame;
        Check(decoder->GetFrame(0, &frame));
        ComPtr<IWICFormatConverter> bgr;
        Check(factory_->CreateFormatConverter(&bgr));
        Check(bgr->Initialize(frame.Get(), GUID_WICPixelFormat24bppBGR, WICBitmapDitherTypeNone, nullptr, 0,
                              WICBitmapPaletteTypeCustom));
        UINT w, h;
        Check(bgr->GetSize(&w, &h));
        if (!w || !h || w > INT32_MAX / 3 || h > INT32_MAX || uint64_t(w) * h > UINT32_MAX / 3)
            throw std::runtime_error("Invalid PNG dimensions");
        Frame result{static_cast<int>(w), static_cast<int>(h),
                     std::vector<uint8_t>(static_cast<size_t>(w) * h * 3)};
        Check(bgr->CopyPixels(nullptr, 3 * w, static_cast<UINT>(result.bgr.size()), result.bgr.data()));
        return result;
    }
    void Write(const std::filesystem::path &path, int w, int h, int channels, uint8_t *pixels) const {
        ComPtr<IWICStream> stream;
        Check(factory_->CreateStream(&stream));
        Check(stream->InitializeFromFilename(path.c_str(), GENERIC_WRITE));
        ComPtr<IWICBitmapEncoder> encoder;
        Check(factory_->CreateEncoder(GUID_ContainerFormatPng, nullptr, &encoder));
        Check(encoder->Initialize(stream.Get(), WICBitmapEncoderNoCache));
        ComPtr<IWICBitmapFrameEncode> frame;
        Check(encoder->CreateNewFrame(&frame, nullptr));
        Check(frame->Initialize(nullptr));
        Check(frame->SetSize(w, h));
        auto wanted = channels == 1 ? GUID_WICPixelFormat8bppGray : GUID_WICPixelFormat24bppBGR;
        auto format = wanted;
        Check(frame->SetPixelFormat(&format));
        if (!IsEqualGUID(format, wanted))
            throw std::runtime_error("PNG pixel format unavailable");
        Check(frame->WritePixels(h, w * channels, static_cast<UINT>(uint64_t(w) * h * channels), pixels));
        Check(frame->Commit());
        Check(encoder->Commit());
    }
};
#else
class Png {
  public:
    Frame Read(const std::filesystem::path &path) const {
        std::ifstream file(path, std::ios::binary);
        if (!file)
            throw std::runtime_error("Cannot open " + path.u8string());
        const std::vector<uint8_t> bytes(std::istreambuf_iterator<char>(file), {});
        auto decoded = cv::imdecode(bytes, cv::IMREAD_COLOR);
        if (decoded.empty())
            throw std::runtime_error("Cannot decode " + path.u8string());
        return {decoded.cols, decoded.rows, {decoded.datastart, decoded.dataend}};
    }
    void Write(const std::filesystem::path &path, int w, int h, int channels, uint8_t *pixels) const {
        cv::Mat view(h, w, CV_MAKETYPE(CV_8U, channels), pixels);
        std::vector<uint8_t> bytes;
        if (!cv::imencode(".png", view, bytes))
            throw std::runtime_error("Cannot encode PNG");
        std::ofstream file(path, std::ios::binary);
        if (!file.write(reinterpret_cast<const char *>(bytes.data()), bytes.size()))
            throw std::runtime_error("Cannot write " + path.u8string());
    }
};
#endif
} // namespace demo
