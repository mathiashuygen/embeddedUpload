#include "detector_helpers.h"

#include <math.h>
#include "esp_log.h"

static const char *TAG = "DETECTOR_HELPERS";

static inline float dequantizeUInt8(uint8_t value, float scale, int zeroPoint) {
  return scale * ((int)value - zeroPoint);
}

float boxIoU(const DetectionBox &a, const DetectionBox &b) {
  float x1 = max(a.x1, b.x1);
  float y1 = max(a.y1, b.y1);
  float x2 = min(a.x2, b.x2);
  float y2 = min(a.y2, b.y2);

  float w = max(0.0f, x2 - x1);
  float h = max(0.0f, y2 - y1);

  float intersection = w * h;

  if (intersection <= 0.0f) {
    return 0.0f;
  }

  float areaA = max(0.0f, a.x2 - a.x1) * max(0.0f, a.y2 - a.y1);

  float areaB = max(0.0f, b.x2 - b.x1) * max(0.0f, b.y2 - b.y1);

  float unionArea = areaA + areaB - intersection;

  if (unionArea <= 0.0f) {
    return 0.0f;
  }

  return intersection / unionArea;
}

int decodeDetections(TfLiteTensor *output, DetectionBox *boxes, int maxBoxes,
                     float &maxProbability) {
  if (!output || !boxes || maxBoxes <= 0) {
    return 0;
  }

  if (output->type != kTfLiteUInt8) {
    ESP_LOGE(TAG, "Unexpected output type: %d", output->type);

    return 0;
  }

  const float scale = output->params.scale;

  const int zeroPoint = output->params.zero_point;

  constexpr int MAX_CANDIDATES =
      DOG_DETECTOR_GRID_WIDTH * DOG_DETECTOR_GRID_HEIGHT;

  DetectionBox candidates[MAX_CANDIDATES];

  int candidateCount = 0;

  for (int gy = 0; gy < DOG_DETECTOR_GRID_HEIGHT; ++gy) {
    for (int gx = 0; gx < DOG_DETECTOR_GRID_WIDTH; ++gx) {

      const int base =
          (gy * DOG_DETECTOR_GRID_WIDTH + gx) * DOG_DETECTOR_OUTPUT_CHANNELS;

      float objectness =
          dequantizeUInt8(output->data.uint8[base + 0], scale, zeroPoint);

      if (objectness < DOG_DETECTOR_OBJECT_THRESHOLD) {
        continue;
      }

      float tx =
          dequantizeUInt8(output->data.uint8[base + 1], scale, zeroPoint);

      float ty =
          dequantizeUInt8(output->data.uint8[base + 2], scale, zeroPoint);

      float width =
          dequantizeUInt8(output->data.uint8[base + 3], scale, zeroPoint);

      float height =
          dequantizeUInt8(output->data.uint8[base + 4], scale, zeroPoint);

      tx = constrain(tx, 0.0f, 1.0f);
      ty = constrain(ty, 0.0f, 1.0f);

      width = constrain(width, 0.0f, 1.0f);

      height = constrain(height, 0.0f, 1.0f);

      float cx = (gx + tx) / (float)DOG_DETECTOR_GRID_WIDTH;

      float cy = (gy + ty) / (float)DOG_DETECTOR_GRID_HEIGHT;

      DetectionBox box;

      box.score = objectness;

      box.x1 = constrain(cx - width * 0.5f, 0.0f, 1.0f);

      box.y1 = constrain(cy - height * 0.5f, 0.0f, 1.0f);

      box.x2 = constrain(cx + width * 0.5f, 0.0f, 1.0f);

      box.y2 = constrain(cy + height * 0.5f, 0.0f, 1.0f);

      if (box.x2 <= box.x1 || box.y2 <= box.y1) {
        continue;
      }

      if (candidateCount < MAX_CANDIDATES) {
        candidates[candidateCount++] = box;
      }
    }
  }

  // Sort descending by confidence.
  for (int i = 0; i < candidateCount - 1; ++i) {
    int best = i;

    for (int j = i + 1; j < candidateCount; ++j) {
      if (candidates[j].score > candidates[best].score) {
        best = j;
      }
    }

    if (best != i) {
      DetectionBox temp = candidates[i];

      candidates[i] = candidates[best];

      candidates[best] = temp;
    }
  }

  // NMS.
  int kept = 0;

  maxProbability = 0.0f;

  for (int i = 0; i < candidateCount; ++i) {

    bool suppress = false;

    for (int j = 0; j < kept; ++j) {

      if (boxIoU(candidates[i], boxes[j]) > DOG_DETECTOR_NMS_IOU_THRESHOLD) {
        suppress = true;

        break;
      }
    }

    if (suppress) {
      continue;
    }

    boxes[kept] = candidates[i];

    if (candidates[i].score > maxProbability) {
      maxProbability = candidates[i].score;
    }

    ++kept;

    if (kept >= maxBoxes) {
      break;
    }
  }

  return kept;
}

String detectionsToJson(DetectionBox *boxes, int count, int imageWidth,
                        int imageHeight) {
  String json = "[";

  for (int i = 0; i < count; ++i) {

    if (i > 0) {
      json += ",";
    }

    int x = (int)lroundf(boxes[i].x1 * imageWidth);

    int y = (int)lroundf(boxes[i].y1 * imageHeight);

    int width = (int)lroundf((boxes[i].x2 - boxes[i].x1) * imageWidth);

    int height = (int)lroundf((boxes[i].y2 - boxes[i].y1) * imageHeight);

    json += "{\"label\":\"dog\",";

    json += "\"x\":" + String(x) + ",";

    json += "\"y\":" + String(y) + ",";

    json += "\"width\":" + String(width) + ",";

    json += "\"height\":" + String(height) + ",";

    json += "\"value\":" + String(boxes[i].score, 4);

    json += "}";
  }

  json += "]";

  return json;
}
