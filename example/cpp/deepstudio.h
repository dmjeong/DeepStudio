#pragma once
#include "with_evision/classifier.h"
#include "dinov2_openvino/segmenter.h"

// BW8 camera buffers can be passed to either model with InferEvision(roi).
namespace Deepstudio {
using cls = ::dvs_bw8::Classifier;
using seg = ::Segmenter;
}

#if __has_include(<Open_eVision.h>)
#include "dinov2_openvino/evision_inspection.h"
#endif
