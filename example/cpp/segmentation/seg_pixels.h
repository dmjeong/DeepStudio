#pragma once
#if __has_include("../with_evision/bw8_preprocess.h")
#include "../with_evision/bw8_preprocess.h"
#else
#include "bw8_preprocess.h"
#endif
#include <algorithm>
#include <limits>
#include <string>

namespace dvs_seg {
struct Size {
    int w = 0, h = 0;
    size_t Area() const { return static_cast<size_t>(w) * h; }
    bool operator==(Size other) const { return w == other.w && h == other.h; }
};

struct View {
    const uint8_t *data;
    Size size;
    int channels, pitch;
    uint8_t Pixel(int x, int y, int c, int output_channels) const {
        const auto *p = data + static_cast<size_t>(y) * pitch + static_cast<size_t>(x) * channels;
        if (channels == 1)
            return *p;
        if (output_channels == 1)
            return static_cast<uint8_t>((3735 * p[0] + 19235 * p[1] + 9798 * p[2] + 16384) >> 15);
        return p[2 - c]; // BGR/BGRA to RGB; skip alpha
    }
};
using Lookup = std::array<std::array<float, 256>, 3>;

struct Tap {
    int src;
    float weight;
};
inline std::vector<std::vector<Tap>> Coverage(int src, int dst) {
    std::vector<std::vector<Tap>> result(dst);
    const double scale = 1.0 / (static_cast<double>(dst) / src);
    for (int i = 0; i < dst; ++i) {
        const double left = i * scale, right = std::min(left + scale, static_cast<double>(src));
        for (int j = static_cast<int>(std::floor(left)); j < std::ceil(right); ++j) {
            const double width = std::min(right, j + 1.0) - std::max(left, static_cast<double>(j));
            if (width > 0.001)
                result[i].push_back({j, static_cast<float>(width / (right - left))});
        }
    }
    return result;
}

// Resize uint8 before normalization. Zero padding is applied after normalization.
inline std::vector<float> Prepare(View src, int channels, Size scaled, Size padded, bool area, const Lookup &lut) {
    std::vector<float> out(padded.Area() * channels, 0.f);
    const auto plane = padded.Area();
    if (src.size == scaled) {
        for (int c = 0; c < channels; ++c)
            for (int y = 0; y < scaled.h; ++y) {
                float *row = out.data() + plane * c + static_cast<size_t>(y) * padded.w;
                for (int x = 0; x < scaled.w; ++x)
                    row[x] = lut[c][src.Pixel(x, y, c, channels)];
            }
        return out;
    }
    if (!area) {
        const auto xs = dvs_bw8::MakeAxis(src.size.w, scaled.w), ys = dvs_bw8::MakeAxis(src.size.h, scaled.h);
        for (int y = 0; y < scaled.h; ++y)
            for (int x = 0; x < scaled.w; ++x) {
                const auto ax = xs[x], ay = ys[y];
                for (int c = 0; c < channels; ++c) {
                    const int a = src.Pixel(ax.first, ay.first, c, channels) * (256 - ax.weight) +
                                  src.Pixel(ax.second, ay.first, c, channels) * ax.weight;
                    const int b = src.Pixel(ax.first, ay.second, c, channels) * (256 - ax.weight) +
                                  src.Pixel(ax.second, ay.second, c, channels) * ax.weight;
                    const int v = (a * (256 - ay.weight) + b * ay.weight + 32768) >> 16;
                    out[c * plane + static_cast<size_t>(y) * padded.w + x] = lut[c][v];
                }
            }
        return out;
    }
    if (scaled.w > src.size.w || scaled.h > src.size.h)
        throw std::invalid_argument("Area scaling requires downsampling");
    const bool integer = src.size.w % scaled.w == 0 && src.size.h % scaled.h == 0;
    const int sx = src.size.w / scaled.w, sy = src.size.h / scaled.h;
    const auto xs = Coverage(src.size.w, scaled.w), ys = Coverage(src.size.h, scaled.h);
    for (int c = 0; c < channels; ++c)
        for (int y = 0; y < scaled.h; ++y)
            for (int x = 0; x < scaled.w; ++x) {
                int v;
                if (integer) {
                    int64_t sum = 0;
                    for (int j = 0; j < sy; ++j)
                        for (int i = 0; i < sx; ++i)
                            sum += src.Pixel(x * sx + i, y * sy + j, c, channels);
                    const auto count = static_cast<int64_t>(sx) * sy;
                    v = sx == 2 && sy == 2
                            ? static_cast<int>((sum + 2) / 4)
                            : static_cast<int>(std::nearbyint(static_cast<float>(sum) * (1.f / count)));
                } else {
                    float value = 0;
                    for (const auto &ty : ys[y]) {
                        float row = 0;
                        for (const auto &tx : xs[x])
                            row += src.Pixel(tx.src, ty.src, c, channels) * tx.weight;
                        value += row * ty.weight;
                    }
                    v = static_cast<int>(std::nearbyint(value));
                }
                out[c * plane + static_cast<size_t>(y) * padded.w + x] = lut[c][std::clamp(v, 0, 255)];
            }
    return out;
}

inline std::vector<int> Nearest(int source, int target) {
    const double step = static_cast<double>(source) / target;
    volatile double pos = 0.5 * step; // same sequential rounding as Pillow NEAREST
    std::vector<int> match(target);
    for (int i = 0; i < target; ++i) {
        match[i] = std::min(source - 1, static_cast<int>(pos));
        pos = pos + step;
    }
    return match;
}

struct Rule {
    int min_area = 1;
    float min_score = 0;
};
struct Defect {
    int class_id;
    size_t area;
    float confidence;
    std::string class_name;
    int x, y, width, height; // Bounds in original ROI pixels.
};
// Filtering after nearest expansion gives each component its original-image area.
inline void Filter(std::vector<uint8_t> &ids, Size size, const std::vector<float> &scores,
                   const std::vector<Rule> &rules, std::vector<Defect> *kept = nullptr) {
    std::vector<uint8_t> seen(ids.size());
    struct Span { int y, left, right; };
    std::vector<Span> spans;
    for (size_t start = 0; start < ids.size(); ++start) {
        const auto label = ids[start];
        if (!label || seen[start])
            continue;
        const Rule rule = rules[label];
        if (!kept && rule.min_area == 1 && rule.min_score == 0)
            continue;
        spans.clear();
        size_t area = 0;
        int x0=size.w, x1=0, y0=size.h, y1=0;
        double sum = 0;
        // Mark a whole run at discovery. On adjacent rows one pixel beyond either
        // end also touches the run (8-connectivity).
        auto add_run = [&](int y, int x) {
            const size_t row = static_cast<size_t>(y) * size.w;
            int left = x, right = x;
            while (left > 0 && ids[row + left - 1] == label) --left;
            while (right + 1 < size.w && ids[row + right + 1] == label) ++right;
            for (int col = left; col <= right; ++col) {
                seen[row + col] = 1;
                sum += scores[row + col];
            }
            x0=std::min(x0,left); x1=std::max(x1,right);
            y0=std::min(y0,y); y1=std::max(y1,y);
            area += right - left + 1;
            spans.push_back({y, left, right});
            return right;
        };
        add_run(static_cast<int>(start / size.w), static_cast<int>(start % size.w));
        for (size_t i = 0; i < spans.size(); ++i) {
            const Span span = spans[i];
            for (int y : {span.y - 1, span.y + 1}) {
                if (y < 0 || y >= size.h) continue;
                const size_t row = static_cast<size_t>(y) * size.w;
                for (int x = std::max(0, span.left - 1); x <= std::min(size.w - 1, span.right + 1); ++x) {
                    if (ids[row + x] == label && !seen[row + x]) x = add_run(y, x);
                }
            }
        }
        const float score = static_cast<float>(std::round(sum / area * 1e4) / 1e4);
        if (area < static_cast<size_t>(rule.min_area) || score < rule.min_score) {
            for (const auto &span : spans)
                std::fill_n(ids.data() + static_cast<size_t>(span.y) * size.w + span.left,
                            span.right - span.left + 1, uint8_t{0});
        } else if (kept) {
            kept->push_back({label, area, score, {}, x0,y0,x1-x0+1,y1-y0+1});
        }
    }
}
} // namespace dvs_seg
