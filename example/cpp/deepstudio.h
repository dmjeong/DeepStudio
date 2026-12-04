#pragma once
// The source tree also has an OpenCV classifier.h. Prefer the explicit BW8 path there.
#if __has_include("with_evision/classifier.h")
#include "with_evision/classifier.h"
#elif __has_include("onnx/include/classifier.h")
#include "onnx/include/classifier.h"
#else
#include "classifier.h"
#endif

#if __has_include("segmentation/segmenter.h")
#include "segmentation/segmenter.h"
#else
#include "segmenter.h"
#endif

// BW8 camera buffers can be passed to either model with InferEvision(roi).
namespace Deepstudio {
using cls = ::dvs_bw8::Classifier;
using seg = ::Segmenter;
}

#if __has_include(<Open_eVision.h>)
#if __has_include("segmentation/evision_inspection.h")
#include "segmentation/evision_inspection.h"
#elif __has_include("evision_inspection.h")
#include "evision_inspection.h"
#endif
#endif
