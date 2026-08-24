#include <Arduino.h>
#include <WiFi.h>

#include <driver/i2s.h>
#include <esp_heap_caps.h>
#include <esp_log.h>
#include <esp_timer.h>
#include <math.h>
#include <new>

#include "ardCam.h"
#include "audio.h"
#include "image_config.h"
#ifdef Bool
#undef Bool
#endif
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "detector_config.h"
#include "detector_helpers.h"
#include "dog_detector_model_data.h"

static const char *TAG = "DOG_INFERENCE";

// Functions owned by dogcam_app.cpp.
extern bool sendInferenceResult(uint8_t *buffer, uint32_t size,
                                float probability, bool isNotAllowed,
                                const String &boxesJson);
extern void markInferenceUploadComplete();

// -----------------------------------------------------------------------------
// Camera / model geometry
// -----------------------------------------------------------------------------

static constexpr int CAM_WIDTH = IMAGE_WIDTH;
static constexpr int CAM_HEIGHT = IMAGE_HEIGHT;

static constexpr int MODEL_W = DOG_DETECTOR_INPUT_WIDTH;
static constexpr int MODEL_H = DOG_DETECTOR_INPUT_HEIGHT;

// The isolated benchmark used 168220 bytes.
// 192 KiB gives useful headroom while still fitting internal SRAM on the board.
static constexpr size_t TENSOR_ARENA_SIZE = 1024 * 1024;

// -----------------------------------------------------------------------------
// Audio
// -----------------------------------------------------------------------------

#define PIN_I2S_BCLK 11
#define PIN_I2S_LRCK 10
#define PIN_I2S_DOUT 9

static const i2s_port_t I2S_PORT = I2S_NUM_0;
static const int SAMPLE_RATE = 16000;
static bool i2sReady = false;

static void i2sInit() {
  i2s_config_t cfg = {
      .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_TX),
      .sample_rate = SAMPLE_RATE,
      .bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT,
      .channel_format = I2S_CHANNEL_FMT_RIGHT_LEFT,
      .communication_format = I2S_COMM_FORMAT_STAND_I2S,
      .intr_alloc_flags = 0,
      .dma_buf_count = 8,
      .dma_buf_len = 256,
      .use_apll = false,
      .tx_desc_auto_clear = true,
      .fixed_mclk = 0,
  };

  i2s_pin_config_t pins = {
      .bck_io_num = PIN_I2S_BCLK,
      .ws_io_num = PIN_I2S_LRCK,
      .data_out_num = PIN_I2S_DOUT,
      .data_in_num = I2S_PIN_NO_CHANGE,
  };

  if (i2s_driver_install(I2S_PORT, &cfg, 0, nullptr) != ESP_OK) {
    ESP_LOGE(TAG, "I2S install failed");
    return;
  }

  if (i2s_set_pin(I2S_PORT, &pins) != ESP_OK) {
    ESP_LOGE(TAG, "I2S pin setup failed");
    return;
  }

  i2s_zero_dma_buffer(I2S_PORT);
  i2sReady = true;
  ESP_LOGI(TAG, "I2S ready");
}

void playLeaveIt() {
  if (!i2sReady) {
    return;
  }

  const int16_t *mono = reinterpret_cast<const int16_t *>(voice_raw);
  const size_t monoSamples = voice_raw_len / 2;

  int16_t stereo[256 * 2];
  size_t i = 0;

  while (i < monoSamples) {
    size_t frames = 256;
    if (i + frames > monoSamples) {
      frames = monoSamples - i;
    }

    for (size_t f = 0; f < frames; ++f) {
      stereo[2 * f] = mono[i + f];
      stereo[2 * f + 1] = mono[i + f];
    }

    size_t written = 0;
    i2s_write(I2S_PORT, stereo, frames * 2 * sizeof(int16_t), &written,
              portMAX_DELAY);

    i += frames;
  }
}

// -----------------------------------------------------------------------------
// RGB565 conversion
// -----------------------------------------------------------------------------

static inline uint16_t readRgb565(const uint8_t *src, size_t pixelIndex) {
  const size_t i = pixelIndex * 2;
  return (static_cast<uint16_t>(src[i]) << 8) | src[i + 1];
}

static inline void rgb565ToRgb888(uint16_t p, uint8_t &r, uint8_t &g,
                                  uint8_t &b) {
  const uint8_t r5 = (p >> 11) & 0x1F;
  const uint8_t g6 = (p >> 5) & 0x3F;
  const uint8_t b5 = p & 0x1F;

  r = (r5 << 3) | (r5 >> 2);
  g = (g6 << 2) | (g6 >> 4);
  b = (b5 << 3) | (b5 >> 2);
}

static inline uint8_t quantizeU8(uint8_t value, float inputScale,
                                 int inputZeroPoint) {
  int q = static_cast<int>(lroundf(static_cast<float>(value) / inputScale)) +
          inputZeroPoint;

  return static_cast<uint8_t>(constrain(q, 0, 255));
}

// -----------------------------------------------------------------------------
// RGB565 camera -> detector tensor
// -----------------------------------------------------------------------------

static bool resizeToModelInput(const uint8_t *source, uint32_t sourceSize,
                               uint8_t *dest, size_t inputBytes,
                               float inputScale, int inputZeroPoint) {
  const size_t expectedSourceBytes =
      static_cast<size_t>(IMAGE_WIDTH) * IMAGE_HEIGHT * 2;

  const size_t expectedInputBytes = static_cast<size_t>(MODEL_W) * MODEL_H * 3;

  if (!source || !dest || sourceSize != expectedSourceBytes ||
      inputBytes != expectedInputBytes || inputScale <= 0.0f) {

    ESP_LOGE(TAG,
             "Invalid input: src=%lu expected=%u tensor=%u expectedTensor=%u "
             "scale=%f",
             static_cast<unsigned long>(sourceSize),
             static_cast<unsigned>(expectedSourceBytes),
             static_cast<unsigned>(inputBytes),
             static_cast<unsigned>(expectedInputBytes), inputScale);

    return false;
  }

  uint8_t qTable[256];
  for (int value = 0; value < 256; ++value) {
    qTable[value] =
        quantizeU8(static_cast<uint8_t>(value), inputScale, inputZeroPoint);
  }

  // Fast path: camera and model are both 128x128 right now.
  // This is exactly equivalent to the old bilinear resize when dimensions
  // match, but avoids all floating-point interpolation work.
  if (IMAGE_WIDTH == MODEL_W && IMAGE_HEIGHT == MODEL_H) {
    const size_t pixels = static_cast<size_t>(IMAGE_WIDTH) * IMAGE_HEIGHT;

    for (size_t i = 0; i < pixels; ++i) {
      uint8_t r, g, b;
      rgb565ToRgb888(readRgb565(source, i), r, g, b);

      const size_t out = i * 3;
      dest[out + 0] = qTable[r];
      dest[out + 1] = qTable[g];
      dest[out + 2] = qTable[b];
    }

    return true;
  }

  // Generic bilinear resize retained for future camera/model size mismatch.
  for (int y = 0; y < MODEL_H; ++y) {
    float sourceY = ((y + 0.5f) * IMAGE_HEIGHT / MODEL_H) - 0.5f;

    int y0 = static_cast<int>(floorf(sourceY));
    float wy = sourceY - y0;

    if (y0 < 0) {
      y0 = 0;
      wy = 0.0f;
    }

    const int y1 = min(y0 + 1, IMAGE_HEIGHT - 1);

    for (int x = 0; x < MODEL_W; ++x) {
      float sourceX = ((x + 0.5f) * IMAGE_WIDTH / MODEL_W) - 0.5f;

      int x0 = static_cast<int>(floorf(sourceX));
      float wx = sourceX - x0;

      if (x0 < 0) {
        x0 = 0;
        wx = 0.0f;
      }

      const int x1 = min(x0 + 1, IMAGE_WIDTH - 1);

      uint8_t r00, g00, b00;
      uint8_t r10, g10, b10;
      uint8_t r01, g01, b01;
      uint8_t r11, g11, b11;

      rgb565ToRgb888(readRgb565(source, y0 * IMAGE_WIDTH + x0), r00, g00, b00);
      rgb565ToRgb888(readRgb565(source, y0 * IMAGE_WIDTH + x1), r10, g10, b10);
      rgb565ToRgb888(readRgb565(source, y1 * IMAGE_WIDTH + x0), r01, g01, b01);
      rgb565ToRgb888(readRgb565(source, y1 * IMAGE_WIDTH + x1), r11, g11, b11);

      const float topR = r00 + wx * (r10 - r00);
      const float topG = g00 + wx * (g10 - g00);
      const float topB = b00 + wx * (b10 - b00);

      const float botR = r01 + wx * (r11 - r01);
      const float botG = g01 + wx * (g11 - g01);
      const float botB = b01 + wx * (b11 - b01);

      const uint8_t r = static_cast<uint8_t>(constrain(
          static_cast<int>(lroundf(topR + wy * (botR - topR))), 0, 255));
      const uint8_t g = static_cast<uint8_t>(constrain(
          static_cast<int>(lroundf(topG + wy * (botG - topG))), 0, 255));
      const uint8_t b = static_cast<uint8_t>(constrain(
          static_cast<int>(lroundf(topB + wy * (botB - topB))), 0, 255));

      const size_t out = (static_cast<size_t>(y) * MODEL_W + x) * 3;

      dest[out + 0] = qTable[r];
      dest[out + 1] = qTable[g];
      dest[out + 2] = qTable[b];
    }
  }

  return true;
}

// -----------------------------------------------------------------------------
// TFLite Micro state
// -----------------------------------------------------------------------------

static uint8_t *tensorArena = nullptr;

static tflite::MicroMutableOpResolver<10> resolver;
static const tflite::Model *model = nullptr;

alignas(tflite::MicroInterpreter) static uint8_t
    interpreterStorage[sizeof(tflite::MicroInterpreter)];

static tflite::MicroInterpreter *interpreter = nullptr;
static bool inferenceReady = false;

void inferenceSetup() {
  ESP_LOGI(TAG, "Initializing optimized TFLite Micro detector");

  model = tflite::GetModel(dog_detector_tflite);

  if (!model) {
    ESP_LOGE(TAG, "GetModel failed");
    return;
  }

  if (model->version() != TFLITE_SCHEMA_VERSION) {
    ESP_LOGE(TAG, "Schema mismatch: model=%d runtime=%d", model->version(),
             TFLITE_SCHEMA_VERSION);
    return;
  }

  resolver.AddConv2D();
  resolver.AddLogistic();
  resolver.AddMul();
  resolver.AddAdd();
  resolver.AddQuantize();
  resolver.AddReshape();
  resolver.AddPad();
  resolver.AddMaxPool2D();

  const size_t largestInternal =
      heap_caps_get_largest_free_block(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);

  ESP_LOGI(TAG, "Largest internal block before tensor arena: %u bytes",
           static_cast<unsigned>(largestInternal));

  // Prefer internal SRAM for the ~14% inference speed gain measured on this
  // exact model. Fall back to PSRAM if the rest of the full application has
  // already consumed too much internal SRAM.
  tensorArena = static_cast<uint8_t *>(heap_caps_aligned_alloc(
      16, TENSOR_ARENA_SIZE, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));

  bool arenaInPsram = false;

  if (!tensorArena) {
    ESP_LOGW(TAG, "Internal arena allocation failed; falling back to PSRAM");

    tensorArena = static_cast<uint8_t *>(heap_caps_aligned_alloc(
        16, TENSOR_ARENA_SIZE, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));

    arenaInPsram = true;
  }

  if (!tensorArena) {
    ESP_LOGE(TAG, "Failed to allocate %u-byte tensor arena",
             static_cast<unsigned>(TENSOR_ARENA_SIZE));
    return;
  }

  interpreter = new (interpreterStorage)
      tflite::MicroInterpreter(model, resolver, tensorArena, TENSOR_ARENA_SIZE);

  const int64_t allocStart = esp_timer_get_time();

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    ESP_LOGE(TAG, "AllocateTensors failed");
    return;
  }

  const int64_t allocEnd = esp_timer_get_time();

  ESP_LOGI(TAG, "Tensor arena: %s, used=%u / %u bytes",
           arenaInPsram ? "PSRAM" : "internal SRAM",
           static_cast<unsigned>(interpreter->arena_used_bytes()),
           static_cast<unsigned>(TENSOR_ARENA_SIZE));

  ESP_LOGI(TAG, "AllocateTensors: %.2f ms", (allocEnd - allocStart) / 1000.0);

  TfLiteTensor *input = interpreter->input(0);
  TfLiteTensor *output = interpreter->output(0);

  ESP_LOGI(TAG, "Input: type=%d bytes=%u scale=%f zp=%d", input->type,
           static_cast<unsigned>(input->bytes), input->params.scale,
           input->params.zero_point);

  ESP_LOGI(TAG, "Output: type=%d bytes=%u scale=%f zp=%d", output->type,
           static_cast<unsigned>(output->bytes), output->params.scale,
           output->params.zero_point);

  if (input->type != kTfLiteUInt8 ||
      input->bytes != static_cast<size_t>(MODEL_W) * MODEL_H * 3) {
    ESP_LOGE(TAG, "Unexpected detector input tensor");
    return;
  }

  if (output->type != kTfLiteUInt8 ||
      output->bytes != static_cast<size_t>(DOG_DETECTOR_GRID_WIDTH) *
                           DOG_DETECTOR_GRID_HEIGHT *
                           DOG_DETECTOR_OUTPUT_CHANNELS) {
    ESP_LOGE(TAG, "Unexpected detector output tensor");
    return;
  }

  i2sInit();

  inferenceReady = true;

  ESP_LOGI(TAG, "Detector ready: %dx%d -> %dx%dx%d", MODEL_W, MODEL_H,
           DOG_DETECTOR_GRID_WIDTH, DOG_DETECTOR_GRID_HEIGHT,
           DOG_DETECTOR_OUTPUT_CHANNELS);
}

void runInferenceOnBuffer(uint8_t *imageBuffer, uint32_t imageSize) {
  if (!inferenceReady) {
    ESP_LOGE(TAG, "Inference not ready");
    free(imageBuffer);
    markInferenceUploadComplete();
    return;
  }

  if (!imageBuffer || imageSize == 0) {
    ESP_LOGE(TAG, "Invalid image buffer");
    if (imageBuffer) {
      free(imageBuffer);
    }
    markInferenceUploadComplete();
    return;
  }

  TfLiteTensor *input = interpreter->input(0);

  const int64_t t0 = esp_timer_get_time();

  if (!resizeToModelInput(imageBuffer, imageSize, input->data.uint8,
                          input->bytes, input->params.scale,
                          input->params.zero_point)) {

    free(imageBuffer);
    markInferenceUploadComplete();
    return;
  }

  const int64_t t1 = esp_timer_get_time();

  if (interpreter->Invoke() != kTfLiteOk) {
    ESP_LOGE(TAG, "Invoke failed");
    free(imageBuffer);
    markInferenceUploadComplete();
    return;
  }

  const int64_t t2 = esp_timer_get_time();

  TfLiteTensor *output = interpreter->output(0);

  DetectionBox boxes[MAX_DETECTIONS];
  float maxProbability = 0.0f;

  const int detectionCount =
      decodeDetections(output, boxes, MAX_DETECTIONS, maxProbability);

  const bool dogDetected = detectionCount > 0;

  const String boxesJson =
      detectionsToJson(boxes, detectionCount, IMAGE_WIDTH, IMAGE_HEIGHT);

  ESP_LOGI(TAG, "Dog=%s probability=%.2f%% detections=%d boxes=%s",
           dogDetected ? "YES" : "NO", maxProbability * 100.0f, detectionCount,
           boxesJson.c_str());

  // if (dogDetected) {
  //   playLeaveIt();
  // }

  if (WiFi.status() == WL_CONNECTED) {
    sendInferenceResult(imageBuffer, imageSize, maxProbability, dogDetected,
                        boxesJson);
  } else {
    free(imageBuffer);
    markInferenceUploadComplete();
  }

  const int64_t t3 = esp_timer_get_time();

  ESP_LOGI(TAG,
           "Timing: tensor-fill=%.2f ms invoke=%.2f ms decode/enqueue=%.2f ms "
           "total=%.2f ms",
           (t1 - t0) / 1000.0, (t2 - t1) / 1000.0, (t3 - t2) / 1000.0,
           (t3 - t0) / 1000.0);
}
