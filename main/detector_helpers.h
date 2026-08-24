#pragma once

#include <Arduino.h>
#include <tensorflow/lite/c/common.h>

#include "detector_config.h"

struct DetectionBox {
    float score;
    float x1;
    float y1;
    float x2;
    float y2;
};

#define MAX_DETECTIONS 16

float boxIoU(const DetectionBox &a, const DetectionBox &b);

int decodeDetections(
    TfLiteTensor *output,
    DetectionBox *boxes,
    int maxBoxes,
    float &maxProbability
);

String detectionsToJson(
    DetectionBox *boxes,
    int count,
    int imageWidth,
    int imageHeight
);
