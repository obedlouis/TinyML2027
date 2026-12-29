#pragma once
constexpr char kModelVersion[] = "vibrations-v1";
constexpr int kNumClasses = 3;
constexpr int kWindowSize = 256;
constexpr int kHop = 128;
constexpr float kSamplingHz = 120.4f;
constexpr float kMinConfidence = 0.60f;
constexpr float kMinRmsMg = 1.0f;
const char* const kLabels[kNumClasses] = {"son1", "son2", "son3"};
const float kMean[4] = {6.461418827e+00f, 3.550392177e+01f, 3.722451172e+01f, 3.433658895e+01f};
const float kStd[4] = {3.466566587e+00f, 1.408702187e+01f, 3.513708450e+01f, 3.402629555e+01f};
