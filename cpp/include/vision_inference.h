/**
 * @file vision_inference.h
 * @brief Vision ONNX Runtime CPU 추론 엔진
 *
 * 아키텍처 개요:
 * ┌────────────────────────────────────────────────────────────────┐
 * │                   Vision C++ 추론 시스템                       │
 * ├────────────────────────────────────────────────────────────────┤
 * │                                                                │
 * │  ┌───────────┐    ┌───────────────┐    ┌──────────────────┐   │
 * │  │ 이미지     │───►│ 전처리         │───►│ ONNX Runtime     │   │
 * │  │ (OpenCV)  │    │ (리사이즈+정규화)│    │ (CPU 추론)      │   │
 * │  └───────────┘    └───────────────┘    └────────┬─────────┘   │
 * │                                                  │             │
 * │                    ┌─────────────────────────────┼─────────┐   │
 * │                    │                             │         │   │
 * │              ┌─────▼─────┐              ┌───────▼───────┐ │   │
 * │              │ Classify  │              │ Segmentation  │ │   │
 * │              │ Result    │              │ Mask          │ │   │
 * │              │ (클래스명) │              │ (마스크맵)    │ │   │
 * │              └───────────┘              └───────────────┘ │   │
 * │                    │                             │         │   │
 * │                    └─────────────────────────────┘         │   │
 * │                              결과 반환                     │   │
 * └────────────────────────────────────────────────────────────────┘
 *
 * 의존성:
 * - ONNX Runtime (CPU): https://github.com/microsoft/onnxruntime
 * - OpenCV: 이미지 I/O 및 전처리
 * - nlohmann/json: 설정 파일 파싱
 */

#pragma once

#include "model_crypto.h"
#include <string>
#include <vector>
#include <memory>
#include <mutex>
#include <chrono>

// ONNX Runtime 헤더
#include <onnxruntime_cxx_api.h>

// OpenCV 헤더
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>


// ═══════════════════════════════════════════════════
//  추론 설정 구조체
// ═══════════════════════════════════════════════════

/**
 * @brief ONNX 모델 추론에 필요한 설정값
 *
 * JSON 설정 파일(inference_config.json)에서 로드하거나
 * 코드에서 직접 생성 가능
 */
struct InferenceConfig
{
    // ── 모델 설정 ──
    std::string model_path;       ///< ONNX 모델 파일 경로
    std::string task;             ///< "classify" 또는 "segment"
    int num_classes = 10;         ///< 클래스 수

    // ── 입력 설정 ──
    int input_channels = 1;      ///< 입력 채널 (1: 그레이, 3: RGB)
    int input_height = 224;       ///< 입력 높이
    int input_width = 224;        ///< 입력 너비
    int crop_width = 0;           ///< Original-pixel center crop, both zero disables
    int crop_height = 0;

    // ── ONNX 텐서 이름 ──
    std::string input_name = "input_image";     ///< 입력 텐서 이름
    std::string output_name = "class_logits";   ///< 출력 텐서 이름
    std::vector<std::string> output_names;       ///< multi-output contracts (PatchCore, Re-DETR v4)

    // ── 정규화 파라미터 (학습 시 사용한 값과 동일해야 함!) ──
    std::vector<float> normalize_mean = {0.449f};
    std::vector<float> normalize_std  = {0.226f};

    // ── 클래스 이름 매핑 ──
    std::vector<std::string> class_names;

    // ── 추론 옵션 ──
    int num_threads = 0;          ///< CPU 스레드 수 (0: 자동)
    std::string runtime = "onnxruntime"; ///< onnxruntime or optional openvino (classification / semantic segmentation)
    std::string ort_graph_optimization_level = "all"; ///< all, basic, disabled; loaded from deployment JSON
    int ort_allow_spinning = -1;  ///< -1: SDK default, 0: sleep, 1: spin
    int ort_dynamic_block_base = 0; ///< 0: SDK default; e.g. 4: dynamic work partitioning
    bool enable_profiling = false; ///< 프로파일링 활성화
    std::string backend = "custom"; ///< 배포 모델 구현
    int model_implementation_version = 0; ///< 0: 구형 JSON 또는 직접 설정으로 내부 구조 미상
    int stem_in_channels = 0;
    std::string input_adapter = "unspecified";
    int patch_size = 0; // schema 7; 0 means full-frame
    int patch_overlap = 0;
    double patch_scale = 1.0;
    std::string resize_mode = "stretch";
    std::vector<int> resize_size; ///< Native classification Resize argument: [short] or [H,W]
    std::string classification_output = "logits"; ///< logits or probabilities
    std::string detection_box_encoding = "normalized_cxcywh";
    std::string detection_objectness = "sigmoid";
    std::string detection_class_scores = "sigmoid";
    float detection_confidence_threshold = 0.25f;
    float detection_iou_threshold = 0.5f;
    int detection_max_detections = 300;
    bool detection_query_class_topk = false;
    float anomaly_threshold = 0.0f;
    bool reconstruction_mse = false;  ///< Schema 9: compare reconstructed pixels to the unnormalized input.
    std::string input_value_range = "uint8_0_255"; ///< uint8 or full-range uint8/uint16 input contract

    // ── 패치 학습 분할 모델 (preprocessing.whole_image): 판정 영역 전체를 한 번에 넣는다 ──
    // 판정 영역(크롭 뒤 영상)이 region 크기여야 한다. scaled 크기로 줄여(학습과 같은 보간) 입력 텐서의
    // 왼쪽 위에 넣고 나머지는 0(정규화 뒤 0)으로 채운다. 출력은 같은 영역만 잘라 판정 영역 크기로 확대한다.
    int region_width = 0;         ///< 0이면 일반 모델 (영상 전체를 입력 크기로 리사이즈)
    int region_height = 0;
    int scaled_width = 0;
    int scaled_height = 0;
    int region_interpolation = 0; ///< cv::INTER_AREA 또는 cv::INTER_LINEAR_EXACT

    // Schema 8: fixed training-size tiles for global-context models.
    int dense_tile = 0;
    int dense_overlap = 0;
    double dense_scale = 1.0;
    int dense_interpolation = 1;

    // ── 분할 판정 기준 (postprocessing.defect_rules) ──
    // 클래스 번호별 (최소 면적 px, 최소 점수). 점수 = 덩어리 픽셀의 그 클래스 softmax 평균.
    // 기준 미달 덩어리는 마스크에서 배경(0)으로 지운다 → 설비 코드는 마스크·픽셀 수를 그대로 쓰면 된다.
    struct DefectRule { int min_area = 1; float min_score = 0.0f; };
    std::vector<DefectRule> defect_rules; ///< 비어 있으면 마스크를 그대로 둔다
    bool native_input = false;    ///< Require the post-crop image to match the model input.
};


// ═══════════════════════════════════════════════════
//  추론 결과 구조체
// ═══════════════════════════════════════════════════

/**
 * @brief Classification 추론 결과
 */
struct ClassifyResult
{
    int class_id = -1;             ///< 예측 클래스 인덱스
    std::string class_name;        ///< 예측 클래스 이름
    float confidence = 0.0f;       ///< 신뢰도 (softmax 확률)
    std::vector<float> probabilities; ///< 전체 클래스 확률 분포
    double inference_ms = 0.0;     ///< 추론 소요 시간 (밀리초)
    double preprocess_ms = 0.0;
    double model_ms = 0.0;         ///< CPU runtime inference only
    double postprocess_ms = 0.0;
};

/**
 * @brief Segmentation 추론 결과
 */
struct SegmentResult
{
    cv::Mat valid_mask;            ///< Inspected pixels (255), outside ROI (0)
    cv::Mat mask;                  ///< 세그멘테이션 마스크 (H×W, CV_8UC1)
    cv::Mat color_mask;            ///< 컬러 마스크 (시각화용, H×W, CV_8UC3)
    int num_classes = 0;           ///< 클래스 수
    std::vector<int> pixel_counts; ///< 클래스별 픽셀 수
    double inference_ms = 0.0;     ///< 추론 소요 시간
    /// 판정 기준(defect_rules)이 있는 모델: 기준을 통과한 결함 (원본 영상 좌표). 비어 있으면 OK.
    struct Defect { int class_id = 0; cv::Rect box; int area = 0; float score = 0.0f; };
    std::vector<Defect> defects;
    int removed_defects = 0;       ///< 기준 미달이라 마스크에서 지운 덩어리 수
    // Adjacent steady_clock intervals in ms. Rebuild SDK AND callers together.
    double preprocess_ms = 0.0;    ///< ROI, conversion, resize, normalization, input tensor setup
    double model_ms = 0.0;         ///< ONNX Runtime Session::Run
    double validation_ms = 0.0;    ///< Output shape/type and all-element NaN/Inf checks
    double decode_ms = 0.0;        ///< Per-pixel argmax and (when needed) softmax
    double rules_ms = 0.0;         ///< Connected components, defect thresholds, coordinates
    double render_ms = 0.0;        ///< Resize/copy masks, color mask, pixel counts
    double postprocess_ms = 0.0;   ///< validation + decode + rules + render (not an extra stage)
};

struct Detection
{
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    int class_id = -1;
    float confidence = 0.0f;
};

struct DetectResult
{
    std::vector<Detection> detections;
    double inference_ms = 0.0;
    double preprocess_ms = 0.0;
    double model_ms = 0.0;
    double postprocess_ms = 0.0;
};

struct AnomalyResult
{
    cv::Mat anomaly_map;            ///< 원본 이미지 크기의 CV_32FC1 map
    float score = 0.0f;
    float threshold = 0.0f;
    bool anomalous = false;
    double inference_ms = 0.0;
    double preprocess_ms = 0.0;
    double model_ms = 0.0;
    double postprocess_ms = 0.0;
};


// ═══════════════════════════════════════════════════
//  Vision 추론 엔진
// ═══════════════════════════════════════════════════

/**
 * @brief Vision ONNX Runtime 기반 추론 클래스
 *
 * 사용법:
 * @code
 *   // 1. Load exported EfficientNet or Custom model metadata.
 *   VisionInference engine;
 *   if (!engine.InitializeFromJson("model.json")) { // 에러 처리 }
 *
 *   // 2. 추론 실행
 *   cv::Mat image = cv::imread("test.png", cv::IMREAD_ANYCOLOR | cv::IMREAD_IGNORE_ORIENTATION);
 *   ClassifyResult result = engine.Classify(image);
 *   std::cout << "클래스: " << result.class_name
 *             << " (" << result.confidence << ")" << std::endl;
 * @endcode
 */
class VisionInference
{
public:
    VisionInference();
    ~VisionInference();

    // ── 초기화 ──
    /**
     * @brief 모델 로드 및 ONNX Runtime 세션 초기화
     * @param config 추론 설정
     * @return 성공 여부
     */
    bool Initialize(const InferenceConfig& config);
    bool InitializeFromPackage(const dvs_crypto::Package& package,
                               const std::string& runtime = "onnxruntime", int num_threads = -1);

    /**
     * @brief JSON 설정 파일에서 초기화
     * @param config_path inference_config.json 경로
     * @return 성공 여부
     */
    bool InitializeFromJson(const std::string& config_path,
                            const std::string& runtime = "", int num_threads = -1);

    /**
     * @brief 리소스 해제
     */
    void Release();

    /**
     * @brief 초기화 상태 확인
     */
    bool IsReady() const { return m_bInitialized; }
    const std::string& LastInitializationError() const { return m_init_error; }
    const InferenceConfig& GetConfig() const { return m_config; }

    // ── 추론 ──
    /**
     * @brief Classification 추론
     * @param image 입력 이미지 (GRAY, BGR 또는 BGRA, OpenCV)
     * @return 분류 결과
     */
    // Concurrent Classify calls are serialized while reusable input/output
    // buffers are in use. Initialize before starting workers; join them before
    // reinitializing, releasing, or destroying this instance.
    ClassifyResult Classify(const cv::Mat& image);

    /**
     * @brief Segmentation 추론
     * @param image 입력 이미지 (GRAY, BGR 또는 BGRA, OpenCV)
     * @return 세그멘테이션 결과
     */
    SegmentResult Segment(const cv::Mat& image);
    DetectResult Detect(const cv::Mat& image);
    AnomalyResult Anomaly(const cv::Mat& image);

    /**
     * @brief 파일 경로로 Classification
     * @param image_path 이미지 파일 경로
     * @return 분류 결과
     */
    ClassifyResult ClassifyFile(const std::string& image_path);

    /**
     * @brief 파일 경로로 Segmentation
     * @param image_path 이미지 파일 경로
     * @return 세그멘테이션 결과
     */
    SegmentResult SegmentFile(const std::string& image_path);
    DetectResult DetectFile(const std::string& image_path);
    AnomalyResult AnomalyFile(const std::string& image_path);

    // ── 정보 조회 ──
    /**
     * @brief 모델 정보 출력
     */
    void PrintModelInfo() const;

private:
    Ort::Value RunDenseTensor(Ort::Value& input, const char* output_name);
    bool InitializeModel(const InferenceConfig& config, const dvs_crypto::Package* package);
    bool InitializeDocument(const nlohmann::json& doc, const std::string& config_path,
                            const std::string& runtime, int num_threads, const dvs_crypto::Package* package);

    // ── 전처리 ──
    /**
     * @brief OpenCV 이미지 → ONNX 입력 텐서 변환
     *
     * 전처리 순서:
     * 1. BGR → RGB 변환
     * 2. 리사이즈 (input_height × input_width)
     * 3. [0, 255] → [0, 1] 스케일링
     * 4. ImageNet 정규화 (mean, std)
     * 5. HWC → CHW 레이아웃 변환 (ONNX 표준)
     * 6. 배치 차원 추가 (BCHW)
     */
    ClassifyResult ClassifySingle(const cv::Mat& image, bool apply_crop, std::vector<float>* raw_logits = nullptr);
    DetectResult DetectSingle(const cv::Mat& image, bool apply_crop);
    cv::Mat PatchRegion(const cv::Mat& image, cv::Rect& roi) const;
    std::vector<float> Preprocess(const cv::Mat& image, bool apply_crop = true);
    std::vector<float> PreprocessWholeRegion(const cv::Mat& region);
    void ApplyDefectRules(cv::Mat& mask, const cv::Mat& scores, const cv::Size& output_size,
                          SegmentResult& result) const;
    void PreprocessInto(const cv::Mat& image, float* data, size_t count,
                        cv::Mat& converted, cv::Mat& resized, bool apply_crop = true);

    /**
     * @brief Softmax 계산 (Classification 후처리)
     */
    std::vector<float> Softmax(const std::vector<float>& logits);

    /**
     * @brief Argmax 마스크 생성 (Segmentation 후처리)
     */
    cv::Mat ArgmaxMask(const float* output_data, int num_classes,
                       int height, int width);

    /**
     * @brief 클래스별 컬러 마스크 생성 (시각화)
     */
    cv::Mat ColorizeMask(const cv::Mat& mask, int num_classes);
    static float Sigmoid(float value);
    static float IntersectionOverUnion(const Detection& left, const Detection& right);

    // ── 멤버 변수 ──
    std::string m_init_error;
    InferenceConfig m_config;            ///< 추론 설정
    bool m_bInitialized = false;         ///< 초기화 상태

    // ONNX Runtime 객체
    Ort::Env m_env;                      ///< ONNX Runtime 환경
    std::unique_ptr<Ort::Session> m_session;  ///< 추론 세션
    struct ClassificationState;
    std::unique_ptr<ClassificationState> m_classification;
    std::mutex m_classification_mutex;
    struct OpenVINOState;
    std::unique_ptr<OpenVINOState> m_openvino;
    Ort::AllocatorWithDefaultOptions m_allocator; ///< 메모리 할당기
};
