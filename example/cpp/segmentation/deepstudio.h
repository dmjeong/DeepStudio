#pragma once
// Compatibility for projects with the segmentation example directory on their include path.
#if __has_include(<onnxruntime_cxx_api.h>)
#include "../deepstudio.h"
#else
#include "segmenter.h"
namespace Deepstudio { using seg = ::Segmenter; }
#if __has_include(<Open_eVision.h>)
#include "evision_inspection.h"
#endif
#endif
