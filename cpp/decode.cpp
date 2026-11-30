#include <onnxruntime_cxx_api.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

using Clock = std::chrono::steady_clock;

void unpack(std::span<const std::uint8_t> bytes, std::span<float> features) {
    for (std::size_t i = 0; i < features.size(); ++i)
        features[i] = static_cast<float>((bytes[i / 8] >> (i % 8)) & 1u);
}

struct Reading {
    float logit;
    std::int64_t nanoseconds;
};

int run(const std::filesystem::path& directory) {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "qec");
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(1);
    options.SetInterOpNumThreads(1);
    Ort::Session session(env, (directory / "decoder.onnx").c_str(), options);
    const auto shape = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 2 || shape[0] != 1 || shape[1] <= 0)
        throw std::runtime_error("Expected fixed [1, detector_count] input");
    std::vector<float> features(static_cast<std::size_t>(shape[1]));
    const auto stride = (features.size() + 7) / 8;
    const auto path = directory / "detectors.bin";
    const auto size = std::filesystem::file_size(path);
    if (size == 0 || size % stride != 0)
        throw std::runtime_error("Invalid packed shot file length");
    std::vector<std::uint8_t> bytes(size);
    std::ifstream source(path, std::ios::binary);
    if (!source.read(reinterpret_cast<char*>(bytes.data()), bytes.size()))
        throw std::runtime_error("Could not read all packed shots");
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto input = Ort::Value::CreateTensor<float>(memory, features.data(), features.size(), shape.data(), 2);
    float score{};
    const std::array<int64_t, 2> output_shape{1, 1};
    auto output = Ort::Value::CreateTensor<float>(memory, &score, 1, output_shape.data(), 2);
    const char* inputs[] = {"detectors"};
    const char* outputs[] = {"logit"};
    Ort::RunOptions run_options;
    auto decode = [&](std::size_t shot) {
        unpack(std::span(bytes).subspan(shot * stride, stride), features);
        session.Run(run_options, inputs, &input, 1, outputs, &output, 1);
        return score;
    };
    const auto shots = size / stride;
    std::vector<Reading> readings(shots);
    for (std::size_t i = 0; i < 256; ++i) decode(i % shots);
    for (std::size_t i = 0; i < shots; ++i) {
        const auto start = Clock::now();
        const float logit = decode(i);
        const auto elapsed = Clock::now() - start;
        readings[i] = {logit, std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count()};
    }
    std::ofstream csv(directory / "native.csv");
    csv.exceptions(std::ios::badbit | std::ios::failbit);
    csv << "logit,decode_ns\n" << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (const auto& sample : readings) csv << sample.logit << ',' << sample.nanoseconds << '\n';
    csv.close();
    std::cout << "Decoded " << shots << " complete memory shots. Results in native.csv\n";
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 2) { std::cerr << "Usage: qec_decode RUN_DIRECTORY\n"; return 2; }
    try { return run(argv[1]); }
    catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
