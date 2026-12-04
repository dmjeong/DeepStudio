#pragma once
// Detection and anomaly ONNX contracts used by the encrypted inspection runtime.
// Reuses the segmentation kit's OpenVINO request pool and exact BW8 resize.
namespace Deepstudio {
struct Box {
    int class_id;
    std::string class_name;
    float confidence, x1, y1, x2, y2;
    float Area() const { return (x2 - x1) * (y2 - y1); }
};
struct DetectionResult {
    std::vector<Box> detections; // score descending, then area descending, ROI coordinates
    bool has_defect = false;
    int class_id = -1;
    std::string class_name;
    float confidence = 0;
};
struct AnomalyResult {
    bool has_defect = false;
    float score = 0, threshold = 0; // Raw metric in the model's calibrated units.
    int width = 0, height = 0;
    std::vector<float> map;
};

class InspectionTask {
    using Json = nlohmann::json;
    using Size = dvs_seg::Size;
    using View = dvs_seg::View;
    Size input_, crop_;
    int channels_, classes_, tile_ = 0, overlap_ = 0, limit_ = 300;
    double scale_ = 1;
    bool dense_ = false, area_ = false, native_ = false, letterbox_ = false;
    bool detr_ = false, reversed_ = false, yolo9_ = false, xywh_ = true, topk_ = false, softmax_ = false;
    bool score_map_ = false;
    std::string task_;
    std::vector<std::string> names_;
    float threshold_, iou_ = .5f;
    dvs_seg::Lookup lut_{};
    std::unique_ptr<dvs_seg::Vino> net_;

    static int Dimension(const Json &value) {
        if (!value.is_number_integer() || value.get<double>() < 1 || value.get<double>() > 65536)
            throw std::invalid_argument("Invalid image dimension");
        return value.get<int>();
    }
    static std::vector<int> Origins(int length, int tile, int overlap) {
        std::vector<int> result{0};
        while (result.back() + tile < length)
            result.push_back((std::min)(length - tile, result.back() + tile - overlap));
        return result;
    }
    static float Sigmoid(float v) { return 1.f / (1.f + std::exp(-v)); }
    static float IoU(const Box &a, const Box &b) {
        const float w = (std::max)(0.f, (std::min)(a.x2, b.x2) - (std::max)(a.x1, b.x1));
        const float h = (std::max)(0.f, (std::min)(a.y2, b.y2) - (std::max)(a.y1, b.y1));
        return w * h / (a.Area() + b.Area() - w * h);
    }
    void Select(std::vector<Box> &boxes, bool suppress) const {
        std::stable_sort(boxes.begin(), boxes.end(), [](const Box &a, const Box &b) {
            return a.confidence != b.confidence ? a.confidence > b.confidence : a.Area() > b.Area();
        });
        std::vector<Box> selected;
        for (auto &box : boxes) {
            if (suppress && std::any_of(selected.begin(), selected.end(), [&](const Box &prior) {
                    return prior.class_id == box.class_id && IoU(prior, box) > iou_;
                }))
                continue;
            selected.push_back(std::move(box));
            if (static_cast<int>(selected.size()) == limit_)
                break;
        }
        boxes.swap(selected);
    }

    template <class BW8> View Region(BW8 &roi, int &x, int &y) const {
        Size source{roi.GetWidth(), roi.GetHeight()};
        const Size size = crop_.w ? crop_ : source;
        const int pitch = roi.GetRowPitch();
        if (roi.GetBitsPerPixel() != 8 || roi.GetColPitch() != 1 || source.w < 1 || source.h < 1 ||
            pitch < source.w || size.w > source.w || size.h > source.h || (native_ && !(size == input_)))
            throw std::invalid_argument("Camera ROI does not match exported input");
        x = (source.w - size.w) / 2;
        y = (source.h - size.h) / 2;
        const auto *pixels = static_cast<const uint8_t *>(static_cast<const void *>(roi.GetImagePtr(0, 0)));
        if (!pixels)
            throw std::invalid_argument("Null ROI pixels");
        return {pixels + static_cast<size_t>(y) * pitch + x, size, 1, pitch};
    }

    void ValidateOutputs(dvs_seg::Vino::Request &request) const {
        for (size_t n = 0; n < net_->output_shapes.size(); ++n) {
            const auto *data = request.Output(n);
            size_t count = 1;
            for (auto v : net_->output_shapes[n])
                count *= static_cast<size_t>(v);
            if (!std::all_of(data, data + count, [](float v) { return std::isfinite(v); }))
                throw std::runtime_error("Non-finite OpenVINO output");
        }
    }
    void ValidateShapes() const {
        const auto &shapes = net_->output_shapes;
        const auto &a = shapes.front();
        if (task_ == "detect") {
            if (detr_ && shapes.size() == 2) {
                const auto &boxes = shapes[reversed_ ? 1 : 0], &scores = shapes[reversed_ ? 0 : 1];
                if (boxes.size() == 3 && boxes[0] == 1 && boxes[1] > 0 && boxes[2] == 4 &&
                    scores == std::vector<int64_t>{1, boxes[1], classes_})
                    return;
            } else if (!detr_ && shapes.size() == 1 && a.size() == 3 && a[0] == 1 &&
                       (yolo9_ ? a[1] == 4 + classes_ && a[2] > 0 : a[1] > 0 && a[2] == 5 + classes_))
                return;
        } else if (score_map_) {
            if (shapes.size() == 2 && a == std::vector<int64_t>{1}) {
                const auto &m = shapes[1];
                if (m.size() == 4 && m[0] == 1 && m[1] == 1 && m[2] > 0 && m[2] <= 65536 && m[3] > 0 &&
                    m[3] <= 65536 && (!dense_ || (m[2] == tile_ && m[3] == tile_)))
                    return;
            }
        } else if (shapes.size() == 1 && a == std::vector<int64_t>{1, channels_, input_.h, input_.w})
            return;
        throw std::invalid_argument("OpenVINO output dimensions disagree with task metadata");
    }

  public:
    const std::string &DeviceName() const { return net_->device_name; }
    InspectionTask(const dvs_crypto::ModelPackage &package, const std::string &task, const std::string &device,
                   int threads, int requests)
        : task_(task), threshold_(0) {
        const auto &doc = package.Config();
        if (doc.at("task") != task || (task != "detect" && task != "anomaly") ||
            !doc.value("cpp_supported", false))
            throw std::invalid_argument("Wrong inspection task or unsupported model contract");
        int schema = doc.at("schema_version");
        if (schema < 5 || schema > 8)
            throw std::invalid_argument("Unsupported model schema");
        input_ = {Dimension(doc.at("input_width")), Dimension(doc.at("input_height"))};
        channels_ = Dimension(doc.at("input_channels"));
        classes_ = Dimension(doc.at("num_classes"));
        const auto &prep = doc.at("preprocessing");
        if ((channels_ != 1 && channels_ != 3) || prep.at("resize_implementation") != "opencv_linear_exact_v1" ||
            prep.at("interpolation") != "INTER_LINEAR_EXACT" || prep.at("antialias") != false ||
            prep.value("layout", std::string("NCHW")) != "NCHW" || prep.value("value_scale", 255.) != 255. ||
            prep.at("color_order") != (channels_ == 1 ? "GRAY" : "RGB"))
            throw std::invalid_argument("Unsupported preprocessing contract");
        const auto mean = doc.at("normalize_mean").get<std::vector<float>>();
        const auto sd = doc.at("normalize_std").get<std::vector<float>>();
        if (mean.size() != size_t(channels_) || sd.size() != mean.size())
            throw std::invalid_argument("Invalid normalization");
        for (int c = 0; c < channels_; ++c) {
            if (!std::isfinite(mean[c]) || !std::isfinite(sd[c]) || sd[c] <= 0)
                throw std::invalid_argument("Invalid normalization");
            for (int v = 0; v < 256; ++v)
                lut_[c][v] = (v / 255.f - mean[c]) / sd[c];
        }
        if (prep.contains("center_crop") && !prep.at("center_crop").is_null()) {
            const auto &crop = prep.at("center_crop");
            crop_ = {Dimension(crop.at("width")), Dimension(crop.at("height"))};
        }
        if (!prep.value("whole_image", Json(nullptr)).is_null())
            throw std::invalid_argument("whole_image requires segmentation");
        native_ = prep.contains("original_size_region");
        if (native_ && prep.at("original_size_region") != Json::array({input_.w, input_.h}))
            throw std::invalid_argument("Invalid native size");
        const auto backend = doc.at("backend").get<std::string>();
        const auto &post = doc.at("postprocessing");
        if (task == "detect") {
            reversed_ = backend == "libreyolo_rtdetrv4" || backend == "libreyolo_dfine";
            detr_ = reversed_ || backend == "redetr_v4";
            yolo9_ = backend == "libreyolo_yolo9";
            if (!detr_ && !yolo9_ && backend != "custom" && backend != "builtin")
                throw std::invalid_argument("Unknown detection backend");
            auto format = post.value("box_format", std::string("normalized_cxcywh"));
            xywh_ = format == "normalized_cxcywh";
            if ((yolo9_ && format != "pixel_xyxy") || (!yolo9_ && !xywh_ && format != "normalized_xyxy"))
                throw std::invalid_argument("Unsupported box format");
            auto scoring = post.value("class_scores", std::string("sigmoid"));
            softmax_ = scoring == "softmax";
            auto selection = post.value("selection", std::string("query_argmax_nms"));
            topk_ = selection == "query_class_topk";
            if ((topk_ && (!reversed_ || schema != 7)) || (!topk_ && selection != "query_argmax_nms") ||
                (yolo9_ ? scoring != "probabilities" : scoring != "sigmoid" && !(detr_ && softmax_)))
                throw std::invalid_argument("Unsupported detection scores or selection");
            const std::string objectness = (detr_ || yolo9_) ? "none" : "sigmoid";
            if (post.value("objectness", objectness) != objectness ||
                post.value("class_aware_nms", !topk_) == topk_)
                throw std::invalid_argument("Unsupported detection scoring or suppression contract");
            threshold_ = post.value("confidence_threshold", .25f);
            iou_ = post.value("iou_threshold", .5f);
            limit_ = post.value("max_detections", 300);
            if (!(threshold_ >= 0 && threshold_ <= 1 && iou_ >= 0 && iou_ <= 1) || limit_ < 1 ||
                threshold_ < post.value("validated_confidence_floor", 0.f))
                throw std::invalid_argument("Invalid detection thresholds");
        } else {
            score_map_ = backend == "patchcore" || backend == "dinomaly";
            if (!score_map_ && backend != "custom" && backend != "builtin")
                throw std::invalid_argument("Unknown anomaly backend");
            if (backend == "patchcore" &&
                (prep.value("value_range", std::string()) != "uint8_0_255_or_uint16_0_65535" ||
                 prep.value("implementation", std::string()) != "opencv_full_range_v2"))
                throw std::invalid_argument("Expected the full-range PatchCore preprocessing contract");
            if (backend == "dinomaly" &&
                (schema != 8 || post.value("score", std::string()) != "dinomaly_cosine_map_max_v1"))
                throw std::invalid_argument("Expected the calibrated raw anomaly score");
            threshold_ = post.at("threshold");
            if (!std::isfinite(threshold_) || (score_map_ && threshold_ <= 0))
                throw std::invalid_argument("Invalid anomaly threshold");
        }
        auto resize = prep.value("resize_mode", std::string("stretch"));
        letterbox_ = yolo9_ && resize == "letterbox_top_left";
        if (!letterbox_ && resize != "stretch")
            throw std::invalid_argument("Unsupported resize mode");
        names_ = doc.value("class_names", std::vector<std::string>{});
        if (!names_.empty() && names_.size() != size_t(classes_))
            throw std::invalid_argument("Wrong class names count");
        if (doc.contains("patches")) {
            const auto &p = doc.at("patches");
            if (task != "detect" || schema != 7 || p.at("task") != task ||
                p.at("aggregation") != "class_aware_nms" || p.at("version") != 1 ||
                p.at("evaluation_unit") != "patch" || p.at("overlap").get<int>() != Dimension(p.at("size")) / 4 ||
                p.at("scale").get<double>() < .1)
                throw std::invalid_argument("Unsupported detection patches");
            tile_ = Dimension(p.at("size"));
            overlap_ = p.at("overlap");
            scale_ = p.at("scale");
            area_ = true;
        }
        if (prep.contains("tiling") && !prep.at("tiling").is_null()) {
            const auto &p = prep.at("tiling");
            if (!score_map_ || task != "anomaly" || schema != 8 || p.at("blend") != "center_weighted_map")
                throw std::invalid_argument("Unsupported dense tiles");
            dense_ = true;
            tile_ = Dimension(p.at("tile"));
            overlap_ = p.at("overlap");
            scale_ = p.value("scale", 1.);
            auto interp = p.value("interpolation", std::string("INTER_LINEAR_EXACT"));
            if (interp != "INTER_LINEAR_EXACT" && interp != "INTER_AREA")
                throw std::invalid_argument("Unsupported tile resize");
            area_ = interp == "INTER_AREA";
        }
        if (tile_ && (native_ || tile_ != input_.w || tile_ != input_.h || tile_ < 32 || tile_ > 4096 ||
                      overlap_ < 0 || overlap_ >= tile_ || !(scale_ > 0 && scale_ <= 1)))
            throw std::invalid_argument("Invalid tile dimensions");
        auto outputs =
            doc.value("output_names", std::vector<std::string>{doc.at("output_name").get<std::string>()});
        net_ = std::make_unique<dvs_seg::Vino>(package.Graph(doc.at("model_path").get<std::string>()),
                                               doc.at("input_name"), outputs, channels_, input_.h, input_.w,
                                               device, threads, requests);
        ValidateShapes();
        auto lease = net_->Acquire();
        std::fill_n(lease.Get().Input(), input_.Area() * channels_, 0.f);
        lease.Get().Run();
        ValidateOutputs(lease.Get());
    }

  private:
    std::vector<Box> Decode(dvs_seg::Vino::Request &request, Size region) const {
        const size_t box_output = reversed_ ? 1 : 0;
        const auto &shape = net_->output_shapes[box_output];
        const size_t queries = static_cast<size_t>(shape[yolo9_ ? 2 : 1]);
        const float *boxes = request.Output(box_output);
        const float *scores = detr_ ? request.Output(reversed_ ? 0 : 1) : nullptr;
        std::vector<Box> found;
        for (size_t q = 0; q < queries; ++q) {
            const float *row = yolo9_ ? nullptr : boxes + q * (detr_ ? 4 : 5 + classes_);
            const float objectness = detr_ || yolo9_ ? 1.f : Sigmoid(row[4]);
            const float *logits = detr_ ? scores + q * classes_ : yolo9_ ? nullptr : row + 5;
            float peak = 0, sum = 0;
            if (softmax_) {
                peak = *std::max_element(logits, logits + classes_);
                for (int c = 0; c < classes_; ++c)
                    sum += std::exp(logits[c] - peak);
            }
            auto probability = [&](int c) {
                if (yolo9_)
                    return boxes[(4 + c) * queries + q];
                return softmax_ ? std::exp(logits[c] - peak) / sum : Sigmoid(logits[c]);
            };
            int best = 0;
            if (!topk_)
                for (int c = 1; c < classes_; ++c)
                    if (yolo9_ ? boxes[(4 + c) * queries + q] > boxes[(4 + best) * queries + q]
                               : logits[c] > logits[best])
                        best = c;
            for (int c = topk_ ? 0 : best; c < (topk_ ? classes_ : best + 1); ++c) {
                const float score = objectness * probability(c);
                if (score <= threshold_)
                    continue;
                float x1, y1, x2, y2;
                if (yolo9_) {
                    double ratio = (std::min)(double(input_.w) / region.w, double(input_.h) / region.h);
                    float w = letterbox_ ? float(region.w * ratio) : float(input_.w);
                    float h = letterbox_ ? float(region.h * ratio) : float(input_.h);
                    x1 = boxes[q] / w;
                    y1 = boxes[queries + q] / h;
                    x2 = boxes[2 * queries + q] / w;
                    y2 = boxes[3 * queries + q] / h;
                } else if (xywh_) {
                    x1 = row[0] - .5f * row[2];
                    y1 = row[1] - .5f * row[3];
                    x2 = row[0] + .5f * row[2];
                    y2 = row[1] + .5f * row[3];
                } else {
                    x1 = row[0];
                    y1 = row[1];
                    x2 = row[2];
                    y2 = row[3];
                }
                Box box{c,
                        names_.empty() ? "Class " + std::to_string(c) : names_[c],
                        score,
                        std::clamp(x1, 0.f, 1.f) * region.w,
                        std::clamp(y1, 0.f, 1.f) * region.h,
                        std::clamp(x2, 0.f, 1.f) * region.w,
                        std::clamp(y2, 0.f, 1.f) * region.h};
                if (box.x2 > box.x1 && box.y2 > box.y1)
                    found.push_back(std::move(box));
            }
        }
        Select(found, !topk_);
        return found;
    }

    struct Prepared {
        Size scaled, padded;
        std::vector<float> data;
    };
    Prepared Prepare(View view) const {
        Size scaled = input_;
        if (tile_) {
            auto scale = [&](int v) {
                return (std::max)(1, static_cast<int>(dense_ ? std::nearbyint(v * scale_)
                                                             : std::floor(v * scale_ + .5)));
            };
            scaled = {scale(view.size.w), scale(view.size.h)};
        } else if (letterbox_) {
            double ratio = (std::min)(double(input_.w) / view.size.w, double(input_.h) / view.size.h);
            scaled = {(std::max)(1, int(view.size.w * ratio)), (std::max)(1, int(view.size.h * ratio))};
        }
        Size padded{(std::max)(scaled.w, input_.w), (std::max)(scaled.h, input_.h)};
        auto data = dvs_seg::Prepare(view, channels_, scaled, padded, area_, lut_);
        if (!dense_ && !(scaled == padded)) {
            for (int c = 0; c < channels_; ++c)
                for (int y = 0; y < padded.h; ++y) {
                    auto row = data.data() + c * padded.Area() + size_t(y) * padded.w;
                    std::fill(row + (y < scaled.h ? scaled.w : 0), row + padded.w, lut_[c][114]);
                }
        }
        return {scaled, padded, std::move(data)};
    }

    void RunTile(const Prepared &image, int x, int y, dvs_seg::Vino::Request &request) const {
        float *dest = request.Input();
        for (int c = 0; c < channels_; ++c)
            for (int row = 0; row < input_.h; ++row)
                std::copy_n(image.data.data() + c * image.padded.Area() + size_t(y + row) * image.padded.w + x,
                            input_.w, dest + c * input_.Area() + size_t(row) * input_.w);
        request.Run();
        ValidateOutputs(request);
    }

  public:
    template <class BW8> DetectionResult InferDetect(BW8 &roi) const {
        if (task_ != "detect")
            throw std::logic_error("Expected a detection slot");
        int left = 0, top = 0;
        auto region = Region(roi, left, top);
        const auto image = Prepare(region);
        auto lease = net_->Acquire();
        DetectionResult result;
        for (int y : Origins(image.padded.h, input_.h, overlap_))
            for (int x : Origins(image.padded.w, input_.w, overlap_)) {
                RunTile(image, x, y, lease.Get());
                for (auto box : Decode(lease.Get(), tile_ ? input_ : region.size)) {
                    if (tile_) {
                        auto restore = [](float p, int offset, int extent, int src) {
                            return (std::min)(p + offset, float(extent)) * src / extent;
                        };
                        box.x1 = restore(box.x1, x, image.scaled.w, region.size.w);
                        box.x2 = restore(box.x2, x, image.scaled.w, region.size.w);
                        box.y1 = restore(box.y1, y, image.scaled.h, region.size.h);
                        box.y2 = restore(box.y2, y, image.scaled.h, region.size.h);
                    }
                    box.x1 += left;
                    box.x2 += left;
                    box.y1 += top;
                    box.y2 += top;
                    if (box.x2 > box.x1 && box.y2 > box.y1)
                        result.detections.push_back(std::move(box));
                }
            }
        if (tile_)
            Select(result.detections, true);
        if (!result.detections.empty()) {
            const auto &best = result.detections.front();
            result.has_defect = true;
            result.class_id = best.class_id;
            result.class_name = best.class_name;
            result.confidence = best.confidence;
        }
        return result;
    }

    template <class BW8> AnomalyResult InferAnomaly(BW8 &roi) const {
        if (task_ != "anomaly")
            throw std::logic_error("Expected an anomaly slot");
        int left = 0, top = 0;
        const auto region = Region(roi, left, top);
        const auto image = Prepare(region);
        auto lease = net_->Acquire();
        auto &request = lease.Get();
        AnomalyResult result;
        Size map_size = image.scaled;
        std::vector<float> map;
        if (dense_) {
            map.resize(map_size.Area());
            std::vector<float> weights(map.size());
            auto edge = [&](int origin, int at, int length) {
                return (origin > 0 && at < overlap_ / 2) || (origin + tile_ < length && at >= tile_ - overlap_ / 2)
                           ? 1e-4f
                           : 1.f;
            };
            for (int y : Origins(image.padded.h, tile_, overlap_))
                for (int x : Origins(image.padded.w, tile_, overlap_)) {
                    RunTile(image, x, y, request);
                    const float *tile = request.Output(1);
                    for (int j = 0; j < tile_ && y + j < map_size.h; ++j)
                        for (int i = 0; i < tile_ && x + i < map_size.w; ++i) {
                            size_t dst = size_t(y + j) * map_size.w + x + i;
                            float weight = edge(x, i, image.padded.w) * edge(y, j, image.padded.h);
                            map[dst] += weight * tile[size_t(j) * tile_ + i];
                            weights[dst] += weight;
                        }
                }
            for (size_t i = 0; i < map.size(); ++i)
                map[i] /= weights[i];
            result.score = *std::max_element(map.begin(), map.end());
        } else {
            RunTile(image, 0, 0, request);
            const float *data = request.Output(score_map_ ? 1 : 0);
            if (score_map_) {
                const auto &shape = net_->output_shapes[1];
                map_size = {int(shape[3]), int(shape[2])};
                map.assign(data, data + map_size.Area());
                result.score = request.Output(0)[0];
            } else {
                map.assign(map_size.Area(), 0.f);
                for (int c = 0; c < channels_; ++c)
                    for (size_t i = 0; i < map.size(); ++i)
                        map[i] += std::abs(data[c * map.size() + i] - image.data[c * map.size() + i]) / channels_;
            }
        }
        result.width = roi.GetWidth();
        result.height = roi.GetHeight();
        result.map.resize(size_t(result.width) * result.height);
        for (int y = 0; y < region.size.h; ++y) {
            double sy = std::clamp((y + .5) * map_size.h / region.size.h - .5, 0., double(map_size.h - 1));
            int y0 = int(sy), y1 = (std::min)(y0 + 1, map_size.h - 1);
            for (int x = 0; x < region.size.w; ++x) {
                double sx = std::clamp((x + .5) * map_size.w / region.size.w - .5, 0., double(map_size.w - 1));
                int x0 = int(sx), x1 = (std::min)(x0 + 1, map_size.w - 1);
                auto value = [&](int row) {
                    return (1 - (sx - x0)) * map[size_t(row) * map_size.w + x0] +
                           (sx - x0) * map[size_t(row) * map_size.w + x1];
                };
                result.map[size_t(top + y) * result.width + left + x] =
                    float((1 - (sy - y0)) * value(y0) + (sy - y0) * value(y1));
            }
        }
        if (!score_map_)
            result.score = *std::max_element(result.map.begin(), result.map.end());
        result.threshold = threshold_;
        result.has_defect = result.score >= threshold_;
        return result;
    }
};
} // namespace Deepstudio
