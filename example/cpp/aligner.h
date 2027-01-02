#pragma once
// Single target, no OpenCV. Construct once, share across callers. All run buffers are local.
#ifdef _MSC_VER
#pragma comment(lib, "onnxruntime.lib")
#endif
#include "model_crypto.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>

namespace Deepstudio {
struct Landmark {
    double x = 0, y = 0, score = 0, residual = -1;
    bool inlier = false;
};
struct AlignmentResult {
    bool accepted = false;
    double score = 0, dx = 0, dy = 0, angle = 0, rmse = 0;
    std::vector<Landmark> points;
    // Row-major 2x3; pixel centers (0.5, 0.5), x right, y down. Use only when accepted.
    std::array<double, 6> matrix{}, inverse{};
};

class Aligner {
    using Mask = std::vector<size_t>;
    struct Fit { double c = 1, s = 0, tx = 0, ty = 0; };
    std::vector<Landmark> reference_;
    int width_ = 0, height_ = 0, side_ = 0;
    double score_ = 0, tolerance_ = 0;
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "alignment"};
    std::unique_ptr<Ort::Session> session_;
    void Read(const nlohmann::json& cfg, Ort::SessionOptions& options) {
        const auto level = cfg.value("optimization", std::string("all"));
        if (level == "all") options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
        else if (level == "extended") options.SetGraphOptimizationLevel(ORT_ENABLE_EXTENDED);
        else if (level == "basic") options.SetGraphOptimizationLevel(ORT_ENABLE_BASIC);
        else if (level == "disabled") options.SetGraphOptimizationLevel(ORT_DISABLE_ALL);
        else throw std::invalid_argument("Invalid alignment graph optimization");
        if (cfg.at("format") != "deepstudio-keypoint-v1" || cfg.at("task") != "keypoint" ||
            cfg.at("input_name") != "images" || cfg.at("output_name") != "locations")
            throw std::invalid_argument("Expected a DeepStudio alignment export");
        width_ = cfg.at("width").get<int>();
        height_ = cfg.at("height").get<int>();
        side_ = cfg.at("input_size").get<int>();
        score_ = cfg.at("score").get<double>();
        tolerance_ = cfg.at("tolerance").get<double>();
        auto& points = cfg.at("reference");
        if (!points.is_array() || points.size() < 3 || points.size() > 12 ||
            width_ < 1 || height_ < 1 || side_ < 144 || side_ > 960 || side_ % 24 ||
            !(score_ >= 0 && score_ <= 1 && tolerance_ > 0 && tolerance_ <= 10000))
            throw std::invalid_argument("Invalid geometry or thresholds");
        for (const auto& p : points) {
            double x = p.at(0).get<double>(), y = p.at(1).get<double>();
            if (!(x >= 0 && y >= 0 && x <= width_ && y <= height_))
                throw std::invalid_argument("Invalid reference point");
            reference_.push_back({x, y});
        }
    }
    bool Estimate(const Mask& ids, const std::vector<Landmark>& points, Fit& fit) const {
        double x = 0, y = 0, u = 0, v = 0;
        const double n = static_cast<double>(ids.size());
        for (auto i : ids) {
            x += reference_[i].x / n; y += reference_[i].y / n;
            u += points[i].x / n; v += points[i].y / n;
        }
        double dot = 0, cross = 0, xx = 0, yy = 0, xy = 0;
        for (auto i : ids) {
            double a = reference_[i].x - x, b = reference_[i].y - y;
            double p = points[i].x - u, q = points[i].y - v;
            dot += a*p + b*q; cross += a*q - b*p;
            xx += a*a; yy += b*b; xy += a*b;
        }
        if (ids.size() >= 3 && (xx + yy - std::hypot(xx-yy, 2*xy)) * .5 < 1) return false;
        double norm = std::hypot(dot, cross);
        if (norm < 1e-9) return false;
        fit.c = dot/norm; fit.s = cross/norm;
        fit.tx = u - fit.c*x + fit.s*y; fit.ty = v - fit.s*x - fit.c*y;
        return true;
    }
    double Error(size_t i, const Landmark& b, const Fit& f) const {
        auto& a = reference_[i];
        return std::hypot(f.c*a.x - f.s*a.y + f.tx - b.x, f.s*a.x + f.c*a.y + f.ty - b.y);
    }
    AlignmentResult Decode(const float* values) const {
        const auto n = reference_.size(), stride = 1 + 3*n;
        const float* row = values;
        for (int i = 0; i < 100; ++i) {
            const auto* candidate = values + i*stride;
            for (size_t k = 0; k < stride; ++k) if (!std::isfinite(candidate[k]))
                throw std::runtime_error("Nonfinite landmark output");
            if (candidate[0] > row[0]) row = candidate;
        }
        AlignmentResult result;
        result.score = row[0];
        Mask valid, best;
        for (size_t i = 0; i < n; ++i) {
            double x = row[1+3*i], y = row[2+3*i], s = row[3+3*i];
            result.points.push_back({x*width_, y*height_, s});
            if (s >= score_ && x >= 0 && x <= 1 && y >= 0 && y <= 1) valid.push_back(i);
        }
        if (result.score < score_) return result;
        double lowest = 0;
        for (auto i : valid) for (auto j : valid) {
            Fit f;
            if (i >= j || !Estimate({i, j}, result.points, f)) continue;
            Mask keep;
            double cost = 0;
            for (auto k : valid) {
                double d = Error(k, result.points[k], f);
                if (d <= tolerance_) { keep.push_back(k); cost += d*d; }
            }
            if (keep.size() > best.size() || (keep.size() == best.size() && cost < lowest)) {
                best = keep; lowest = cost;
            }
        }
        Fit f;
        if (best.size() < 3 || 4*best.size() < 3*n || !Estimate(best, result.points, f)) return result;
        double cost = 0, x = 0, y = 0;
        for (auto i : best) {
            double d = Error(i, result.points[i], f);
            if (d > tolerance_) return result;
            cost += d*d;
        }
        for (size_t i = 0; i < n; ++i) {
            result.points[i].residual = Error(i, result.points[i], f);
            result.points[i].inlier = std::find(best.begin(), best.end(), i) != best.end();
            x += reference_[i].x / n; y += reference_[i].y / n;
        }
        result.dx = f.c*x - f.s*y + f.tx - x;
        result.dy = f.s*x + f.c*y + f.ty - y;
        result.angle = std::atan2(f.s, f.c)*180/std::acos(-1.);
        result.rmse = std::sqrt(cost / best.size());
        result.matrix = {f.c, -f.s, f.tx, f.s, f.c, f.ty};
        result.inverse = {f.c, f.s, -f.c*f.tx-f.s*f.ty, -f.s, f.c, f.s*f.tx-f.c*f.ty};
        result.accepted = true;
        return result;
    }
    AlignmentResult Run(std::vector<float>& pixels) const {
        int64_t shape[] = {1, 3, side_, side_};
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto tensor = Ort::Value::CreateTensor<float>(memory, pixels.data(), pixels.size(), shape, 4);
        const char* in[] = {"images"};
        const char* out[] = {"locations"};
        auto y = session_->Run(Ort::RunOptions{nullptr}, in, &tensor, 1, out, 1);
        auto info = y[0].GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ||
            info.GetShape() != std::vector<int64_t>{1,100,1 + 3*static_cast<int64_t>(reference_.size())})
            throw std::runtime_error("Invalid alignment output");
        return Decode(y[0].GetTensorData<float>());
    }
    AlignmentResult Infer(const uint8_t* src, int w, int h, ptrdiff_t pitch, int channels) const {
        if (!src || w != width_ || h != height_ || pitch < static_cast<ptrdiff_t>(w)*channels)
            throw std::invalid_argument("Expected the training ROI size and positive byte pitch");
        const float mean[] = {.485f,.456f,.406f}, dev[] = {.229f,.224f,.225f};
        // Exact half-pixel weights, identical to runtime/point_alignment.py.
        // Max numerator is 255 * (2 * 960)^2, within signed 32-bit range.
        const int d = 2 * side_;
        struct Tap { int first, last, weight; };
        auto tap = [&](int idx, int length) {
            const auto pos = std::clamp<int64_t>((2LL*idx+1)*length-side_, 0, int64_t(length-1)*d);
            int first = static_cast<int>(pos/d);
            return Tap{first, first+1 < length ? first+1 : first, static_cast<int>(pos%d)};
        };
        std::vector<Tap> columns(side_);
        for (int i = 0; i < side_; ++i) columns[i] = tap(i, w);
        std::vector<float> data(3*side_*side_);
        for (int j = 0; j < side_; ++j) {
            auto y = tap(j, h);
            auto a = src + y.first*pitch;
            auto b = src + y.last*pitch;
            for (int i = 0; i < side_; ++i) {
                const auto& x = columns[i];
                for (int c = 0; c < 3; ++c) {
                    int channel = channels == 3 ? 2-c : 0;
                    ptrdiff_t l = ptrdiff_t(x.first)*channels + channel;
                    ptrdiff_t r = ptrdiff_t(x.last)*channels + channel;
                    int upper = a[l]*(d-x.weight) + a[r]*x.weight;
                    int lower = b[l]*(d-x.weight) + b[r]*x.weight;
                    float value = static_cast<float>(upper*(d-y.weight) + lower*y.weight) / (d*d);
                    data[(c*side_+j)*side_+i] = (value/255.f - mean[c])/dev[c];
                }
            }
        }
        return Run(data);
    }
public:
    // Pass the .json alongside its .onnx, or the .dvsenc and 32-byte .key.
    explicit Aligner(const std::filesystem::path& model, const std::filesystem::path& key = {}, int threads = 1) {
        if (threads < 1) throw std::invalid_argument("Expected at least one ORT thread");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(threads);
        if (!key.empty()) {
            dvs_crypto::ScopedKey secret(key);
            dvs_crypto::Package package(model, secret.value);
            Read(package.Config(), options);
            session_ = package.Session(env_, package.Config().at("model_path").get<std::string>(), options);
        } else {
            std::ifstream file(model);
            if (!file) throw std::runtime_error("Cannot open alignment JSON");
            nlohmann::json cfg;
            file >> cfg;
            Read(cfg, options);
            auto name = std::filesystem::u8path(cfg.at("model_path").get<std::string>());
            if (name.empty() || name != name.filename() || name.extension() != ".onnx")
                throw std::invalid_argument("Expected an adjacent ONNX file");
            session_ = std::make_unique<Ort::Session>(env_, (model.parent_path()/name).c_str(), options);
        }
        std::vector<float> warmup(3*side_*side_);
        Run(warmup);
    }
    AlignmentResult InferBW8(const uint8_t* pixels, int width, int height, ptrdiff_t pitch) const {
        return Infer(pixels, width, height, pitch, 1);
    }
    AlignmentResult InferBGR(const uint8_t* pixels, int width, int height, ptrdiff_t pitch) const {
        return Infer(pixels, width, height, pitch, 3);
    }
};
} // namespace Deepstudio
