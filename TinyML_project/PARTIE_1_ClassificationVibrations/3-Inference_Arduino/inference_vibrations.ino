#include <Arduino_LSM9DS1.h>
#include <TensorFlowLite.h>

#include "features.h"
#include "model_data.h"
#include "model_params.h"
#include "golden.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

constexpr int kArenaSize = 8192;

alignas(16) uint8_t tensor_arena[kArenaSize];

tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

Extractor extractor;

Features feat;
float scores[kNumClasses];

int8_t xq[4];
int8_t yq[kNumClasses];

int bestClass = 0;
uint32_t feat_us = 0;
uint32_t invoke_us = 0;

float ringZ[kWindowSize];
uint32_t ringT[kWindowSize];
float windowZ[kWindowSize];

int pos = 0;
int count = 0;
int sinceLast = 0;

uint32_t lastTime = 0;

bool live = false;
bool ready = false;

// Initialisation TensorFlow Lite Micro

bool initModel() {

    const tflite::Model* model = tflite::GetModel(g_model);

    if (model->version() != TFLITE_SCHEMA_VERSION)
        return false;

    static tflite::MicroMutableOpResolver<2> resolver;

    if (resolver.AddFullyConnected() != kTfLiteOk)
        return false;

    if (resolver.AddSoftmax() != kTfLiteOk)
        return false;

    static tflite::MicroInterpreter engine(
        model, resolver, tensor_arena, kArenaSize
    );

    interpreter = &engine;

    if (interpreter->AllocateTensors() != kTfLiteOk)
        return false;

    input = interpreter->input(0);
    output = interpreter->output(0);

    return input->type == kTfLiteInt8 &&
           output->type == kTfLiteInt8;
}

// Classification

bool classify(const float* z) {

    uint32_t t0 = micros();

    feat = extractor.compute(z);

    float raw[4] = {
        feat.rms_mg,
        feat.dominant_hz,
        feat.energie20_35,
        feat.energie40_55
    };

    for (int i = 0; i < 4; i++) {

        float standard = (raw[i] - kMean[i]) / kStd[i];

        float q = roundf(standard / input->params.scale)
                  + input->params.zero_point;

        q = constrain(q, -128.0f, 127.0f);

        xq[i] = static_cast<int8_t>(q);
        input->data.int8[i] = xq[i];
    }

    feat_us = micros() - t0;
    t0 = micros();

    if (interpreter->Invoke() != kTfLiteOk)
        return false;

    invoke_us = micros() - t0;

    bestClass = 0;

    for (int i = 0; i < kNumClasses; i++) {

        yq[i] = output->data.int8[i];

        scores[i] = (yq[i] - output->params.zero_point)
                    * output->params.scale;

        if (scores[i] > scores[bestClass])
            bestClass = i;
    }

    return true;
}

// Rejeu des fenetres de reference

void replay() {

    int passed = 0;

    for (int g = 0; g < kNumGolden; g++) {

        bool ok = classify(kGoldenZ[g]);

        float raw[4] = {
            feat.rms_mg,
            feat.dominant_hz,
            feat.energie20_35,
            feat.energie40_55
        };

        int expectedClass = 0;

        for (int i = 0; i < 4; i++) {

            float tolerance = 0.005f +
                              0.001f * fabsf(kGoldenFeat[g][i]);

            if (fabsf(raw[i] - kGoldenFeat[g][i]) > tolerance)
                ok = false;

            if (abs(xq[i] - kGoldenXq[g][i]) > 1)
                ok = false;
        }

        for (int i = 0; i < kNumClasses; i++) {

            if (abs(yq[i] - kGoldenYq[g][i]) > 2)
                ok = false;

            if (kGoldenYq[g][i] > kGoldenYq[g][expectedClass])
                expectedClass = i;
        }

        ok = ok && (bestClass == expectedClass);

        if (ok) passed++;

        Serial.print(kGoldenNames[g]);
        Serial.print(" -> ");
        Serial.print(kLabels[bestClass]);
        Serial.print(" | attendu=");
        Serial.print(kLabels[expectedClass]);
        Serial.print(" | ");
        Serial.println(ok ? "OK" : "ECART");
    }

    Serial.print("REPLAY : ");
    Serial.print(passed);
    Serial.print("/");
    Serial.println(kNumGolden);
}

// Affichage serie

void printPrediction() {

    bool accepted =
        feat.rms_mg >= kMinRmsMg &&
        scores[bestClass] >= kMinConfidence;

    Serial.print("LIVE ");
    Serial.print(accepted ? kLabels[bestClass] : "inconnu");

    Serial.print(" | confiance=");
    Serial.print(scores[bestClass] * 100.0f, 1);
    Serial.print("%");

    for (int i = 0; i < kNumClasses; i++) {
        Serial.print(" | ");
        Serial.print(kLabels[i]);
        Serial.print("=");
        Serial.print(scores[i] * 100.0f, 1);
        Serial.print("%");
    }

    Serial.print(" | RMS=");
    Serial.print(feat.rms_mg, 3);

    Serial.print(" mg | f=");
    Serial.print(feat.dominant_hz, 2);

    Serial.print(" Hz | FFT=");
    Serial.print(feat_us);

    Serial.print(" us | inference=");
    Serial.print(invoke_us);
    Serial.println(" us");
}

void resetWindow() {

    pos = 0;
    count = 0;
    sinceLast = 0;
    lastTime = 0;
}

// Acquisition en continu

void liveStep() {

    if (!IMU.accelerationAvailable())
        return;

    float x, y, z;

    if (!IMU.readAcceleration(x, y, z))
        return;

    uint32_t now = micros();

    if (!isfinite(z) || fabsf(z) >= 4.0f) {
        resetWindow();
        return;
    }

    if (lastTime != 0 &&
        now - lastTime > 1500000.0f / kSamplingHz) {

        resetWindow();
        Serial.println("Fenetre invalide : lacune");
    }

    lastTime = now;

    ringZ[pos] = z;
    ringT[pos] = now;

    pos = (pos + 1) % kWindowSize;

    if (count < kWindowSize)
        count++;

    sinceLast++;

    if (count < kWindowSize || sinceLast < kHop)
        return;

    sinceLast = 0;

    for (int i = 0; i < kWindowSize; i++)
        windowZ[i] = ringZ[(pos + i) % kWindowSize];

    if (classify(windowZ))
        printPrediction();
    else
        Serial.println("ERREUR inference");
}

void setup() {

    Serial.begin(115200);

    uint32_t start = millis();

    while (!Serial && millis() - start < 3000) {}

    bool imuOk = IMU.begin();
    bool fftOk = extractor.begin();
    bool modelOk = initModel();

    ready = imuOk && fftOk && modelOk;

    Serial.println("TinyML - Classification vibrations");
    Serial.println("R : REPLAY | L : LIVE");

    if (!ready) {
        Serial.println("ERREUR initialisation");
        return;
    }

    Serial.println("Initialisation OK");
    replay();
}

void loop() {

    while (Serial.available()) {

        char c = Serial.read();

        if (!ready) {
            Serial.println("ERREUR initialisation");
            continue;
        }

        if (c == 'R' || c == 'r') {

            live = false;
            resetWindow();
            replay();

        } else if (c == 'L' || c == 'l') {

            live = !live;
            resetWindow();

            Serial.println(live ? "LIVE debut" : "LIVE fin");
        }
    }

    if (ready && live && Serial)
        liveStep();
}
