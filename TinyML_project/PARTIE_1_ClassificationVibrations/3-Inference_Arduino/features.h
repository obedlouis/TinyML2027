#pragma once

#include <math.h>
#include <stdint.h>
#include "model_params.h"

#include "third_party/kissfft/kiss_fft.h"
#include "third_party/kissfft/tools/kiss_fftr.h"

struct Features {
    float rms_mg;
    float dominant_hz;
    float energie20_35;
    float energie40_55;
};

class Extractor {
public:

    bool begin() {

        sum_w2 = 0.0f;

        for (int n = 0; n < kWindowSize; n++) {
            window[n] = 0.5f - 0.5f *
                cosf(2.0f * 3.14159265359f * n / (kWindowSize - 1));

            sum_w2 += window[n] * window[n];
        }

        size_t len = sizeof(fft_mem);
        cfg = kiss_fftr_alloc(kWindowSize, 0, fft_mem, &len);

        return cfg != nullptr;
    }

    Features compute(const float* z) {

        Features result{};

        float mean = 0.0f;

        for (int n = 0; n < kWindowSize; n++)
            mean += z[n];

        mean /= kWindowSize;

        float sum2 = 0.0f;

        for (int n = 0; n < kWindowSize; n++) {
            float x = z[n] - mean;

            sum2 += x * x;
            xw[n] = x * window[n];
        }

        result.rms_mg = 1000.0f * sqrtf(sum2 / kWindowSize);

        kiss_fftr(cfg, xw, spectrum);

        float total = 0.0f;
        float band1 = 0.0f;
        float band2 = 0.0f;
        float max_power = -1.0f;

        for (int k = 1; k <= kWindowSize / 2; k++) {

            float f = k * kSamplingHz / kWindowSize;

            if (f < 0.5f)
                continue;

            float re = spectrum[k].r;
            float im = spectrum[k].i;

            float p = (re * re + im * im) /
                      (kSamplingHz * sum_w2);

            if (k != kWindowSize / 2)
                p *= 2.0f;

            total += p;

            if (f >= 20.0f && f < 35.0f)
                band1 += p;

            if (f >= 40.0f && f < 55.0f)
                band2 += p;

            if (p > max_power) {
                max_power = p;
                result.dominant_hz = f;
            }
        }

        if (total > 0.0f) {
            result.energie20_35 = 100.0f * band1 / total;
            result.energie40_55 = 100.0f * band2 / total;
        } else {
            result.dominant_hz = 0.0f;
        }

        return result;
    }

private:

    float window[kWindowSize];
    float xw[kWindowSize];
    float sum_w2;

    kiss_fft_cpx spectrum[kWindowSize / 2 + 1];

    alignas(8) uint8_t fft_mem[3072];
    kiss_fftr_cfg cfg = nullptr;
};
