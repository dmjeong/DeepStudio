#pragma once
#ifndef DVS_MODEL_CRYPTO_H_INCLUDED
#define DVS_MODEL_CRYPTO_H_INCLUDED
#include "model_package.h"
#include <onnxruntime_cxx_api.h>

namespace dvs_crypto {
class Package : public ModelPackage {
public:
    using ModelPackage::ModelPackage;
    std::unique_ptr<Ort::Session> Session(const Ort::Env& env, const std::string& name,
                                         const Ort::SessionOptions& options) const {
        const auto graph = Graph(name);
        return std::make_unique<Ort::Session>(env, graph.data(), graph.size(), options);
    }
};
} // namespace dvs_crypto
#endif
