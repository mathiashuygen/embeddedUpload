#include <Arduino.h>
#include <SPI.h>
#include <WiFi.h>
#include <Wire.h>

#include <driver/i2s.h>
#include <esp_heap_caps.h>
#include <esp_log.h>
#include <esp_sleep.h>
#include <esp_timer.h>

#include <freertos/FreeRTOS.h>
#include <freertos/event_groups.h>
#include <freertos/queue.h>
#include <freertos/task.h>

#include <sys/time.h>
#include <time.h>

#include "ardCam.h"
#include "image_config.h"
#include "secrets.h"

Arducam_Mega myCamera(CAM_CS);
static const char *TAG = "DOGCAM_APP";

// -----------------------------------------------------------------------------
// Timing / queue configuration
// -----------------------------------------------------------------------------

#define STREAM_INTERVAL_MS 2000
#define INFERENCE_QUEUE_SIZE 1
#define UPLOAD_QUEUE_SIZE 1
#define CAMERA_READ_CHUNK 240
#define NETWORK_UPLOAD_CHUNK 8192
#define WIFI_TIMEOUT_MS 8000
#define CYCLE_WAIT_TIMEOUT_MS 15000
#define NTP_RESYNC_BOOTS 30

#define MAX_BOXES_JSON_LENGTH 2048

#define AUDIO_CHECK_INTERVAL_MS 250
#define AUDIO_HTTP_TIMEOUT_MS 3000
#define AUDIO_MAX_PCM_BYTES 96000

// -----------------------------------------------------------------------------
// RTC retained state
// -----------------------------------------------------------------------------

RTC_DATA_ATTR int bootCount = 0;
RTC_DATA_ATTR time_t rtcTime = 0;
RTC_DATA_ATTR bool sleepEnabled = false;

// -----------------------------------------------------------------------------
// Cross-file inference functions
// -----------------------------------------------------------------------------

extern void inferenceSetup();
extern void runInferenceOnBuffer(uint8_t *imageBuffer, uint32_t imageSize);
extern void playLeaveIt();

// -----------------------------------------------------------------------------
// Queues / synchronization
// -----------------------------------------------------------------------------

enum class SoundCommandType : uint8_t { LEAVE_IT, REMOTE_AUDIO };

struct SoundCommand {
  SoundCommandType type;
  uint32_t audioId;
};

struct UploadJob {
  uint8_t *imageBuffer;
  uint32_t imageSize;
  float probability;
  bool isNotAllowed;

  // IMPORTANT: FreeRTOS queues memcpy queue items. Arduino String must not
  // live inside a queue item, otherwise its internal pointer becomes stale.
  char boxesJson[MAX_BOXES_JSON_LENGTH];

  uint64_t timestamp;
};

static QueueHandle_t uploadQueue = nullptr;
static QueueHandle_t inferenceQueue = nullptr;
static QueueHandle_t soundQueue = nullptr;

static TaskHandle_t uploadTaskHandle = nullptr;
static TaskHandle_t inferenceTaskHandle = nullptr;
static TaskHandle_t soundTaskHandle = nullptr;

static EventGroupHandle_t cycleEvents = nullptr;

static constexpr EventBits_t INFERENCE_UPLOAD_DONE = BIT0;
static constexpr EventBits_t CYCLE_DONE_BITS = INFERENCE_UPLOAD_DONE;

static void markUploadComplete() {
  if (cycleEvents) {
    xEventGroupSetBits(cycleEvents, INFERENCE_UPLOAD_DONE);
  }
}

void markInferenceUploadComplete() { markUploadComplete(); }

// -----------------------------------------------------------------------------
// Camera capture
// -----------------------------------------------------------------------------

static bool captureFrame(uint8_t **outBuffer, uint32_t *outSize) {
  if (!outBuffer || !outSize) {
    return false;
  }

  const int64_t totalStartUs = esp_timer_get_time();

  const int64_t sensorStartUs = esp_timer_get_time();

  const CamStatus st =
      myCamera.takePicture(DOGCAM_CAPTURE_MODE, CAM_IMAGE_PIX_FMT_RGB565);

  const int64_t sensorEndUs = esp_timer_get_time();

  if (st != CAM_ERR_SUCCESS) {
    ESP_LOGE(TAG, "Camera capture failed: %d", static_cast<int>(st));

    return false;
  }

  const uint32_t total = myCamera.getTotalLength();

  if (total != IMAGE_BYTES_RGB565) {
    ESP_LOGE(TAG, "Unexpected frame size: %lu, expected %u",
             static_cast<unsigned long>(total),
             static_cast<unsigned>(IMAGE_BYTES_RGB565));

    return false;
  }

  uint8_t *buffer = static_cast<uint8_t *>(
      heap_caps_malloc(total, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));

  if (!buffer) {
    ESP_LOGE(TAG, "PSRAM frame allocation failed");

    return false;
  }

  const int64_t fifoStartUs = esp_timer_get_time();

  const uint32_t bytesRead = myCamera.readBuff(buffer, total);

  const int64_t fifoEndUs = esp_timer_get_time();

  if (bytesRead != total) {
    ESP_LOGE(TAG, "FIFO read incomplete: %lu / %lu",
             static_cast<unsigned long>(bytesRead),
             static_cast<unsigned long>(total));

    free(buffer);
    return false;
  }

  *outBuffer = buffer;
  *outSize = total;

  const int64_t totalEndUs = esp_timer_get_time();

  ESP_LOGI(TAG, "Captured RGB565 frame: %lu bytes",
           static_cast<unsigned long>(total));

  ESP_LOGI(TAG,
           "Camera timing: "
           "sensor=%.2f ms "
           "fifo=%.2f ms "
           "total=%.2f ms",

           (sensorEndUs - sensorStartUs) / 1000.0,

           (fifoEndUs - fifoStartUs) / 1000.0,

           (totalEndUs - totalStartUs) / 1000.0);

  return true;
}

// -----------------------------------------------------------------------------
// Upload result to laptop backend
// -----------------------------------------------------------------------------

static void uploadTask(void *param) {
  (void)param;

  UploadJob job{};

  for (;;) {
    if (xQueueReceive(uploadQueue, &job, portMAX_DELAY) != pdTRUE) {
      continue;
    }

    const int64_t uploadStartUs = esp_timer_get_time();

    if (WiFi.status() != WL_CONNECTED) {
      ESP_LOGW(TAG, "WiFi disconnected; dropping upload");
      free(job.imageBuffer);
      markUploadComplete();
      continue;
    }

    WiFiClient client;
    client.setTimeout(5000);

    if (!client.connect(LAPTOP_IP, LAPTOP_PORT)) {
      ESP_LOGE(TAG, "Backend connection failed: %s:%d", LAPTOP_IP, LAPTOP_PORT);

      free(job.imageBuffer);
      markUploadComplete();
      continue;
    }

    client.setNoDelay(true);

    char tsStr[25];

    snprintf(tsStr, sizeof(tsStr), "%llu",
             static_cast<unsigned long long>(job.timestamp));

    String jsonData;
    jsonData.reserve(256 + strlen(job.boxesJson));

    jsonData = "{";
    jsonData += "\"type\":\"inference\",";
    jsonData += "\"probability\":" + String(job.probability, 6) + ",";
    jsonData += "\"result\":\"";
    jsonData += job.isNotAllowed ? "NOT_ALLOWED" : "allowed";
    jsonData += "\",";
    jsonData += "\"boxes\":";
    jsonData += job.boxesJson[0] ? job.boxesJson : "[]";
    jsonData += ",";
    jsonData += "\"timestamp\":";
    jsonData += tsStr;
    jsonData += "}";

    const String boundary = "----ESP32Boundary";

    String bodyStart;
    bodyStart.reserve(jsonData.length() + 256);

    bodyStart = "--" + boundary + "\r\n";

    bodyStart += "Content-Disposition: form-data; name=\"metadata\"\r\n";

    bodyStart += "Content-Type: application/json\r\n\r\n";

    bodyStart += jsonData + "\r\n";

    bodyStart += "--" + boundary + "\r\n";

    bodyStart += "Content-Disposition: form-data; "
                 "name=\"image\"; "
                 "filename=\"inference.raw\"\r\n";

    bodyStart += "Content-Type: application/octet-stream\r\n\r\n";

    const String bodyEnd = "\r\n--" + boundary + "--\r\n";

    const uint32_t totalSize =
        bodyStart.length() + job.imageSize + bodyEnd.length();

    client.print("POST /upload-inference HTTP/1.1\r\n");

    client.print("Host: " + String(LAPTOP_IP) + ":" + String(LAPTOP_PORT) +
                 "\r\n");

    client.print("Content-Type: multipart/form-data; boundary=" + boundary +
                 "\r\n");

    client.print("Content-Length: " + String(totalSize) + "\r\n");

    client.print("Connection: close\r\n\r\n");

    client.print(bodyStart);

    uint32_t sent = 0;
    bool writeOk = true;

    while (sent < job.imageSize) {
      const size_t toSend = min(static_cast<size_t>(NETWORK_UPLOAD_CHUNK),
                                static_cast<size_t>(job.imageSize - sent));

      const size_t written = client.write(job.imageBuffer + sent, toSend);

      if (written == 0) {
        ESP_LOGE(TAG, "Upload write failed");
        writeOk = false;
        break;
      }

      sent += static_cast<uint32_t>(written);
    }

    if (writeOk) {
      client.print(bodyEnd);
    }

    const int64_t bodySentUs = esp_timer_get_time();

    ESP_LOGI(TAG, "Upload body: %lu bytes in %.2f ms",
             static_cast<unsigned long>(sent),
             (bodySentUs - uploadStartUs) / 1000.0);

    const unsigned long deadline = millis() + 2000;

    while (!client.available() && static_cast<long>(deadline - millis()) > 0) {
      delay(5);
    }

    if (client.available()) {
      const String line = client.readStringUntil('\n');

      ESP_LOGI(TAG, "Backend response: %s", line.c_str());
    } else {
      ESP_LOGW(TAG, "No backend response before timeout");
    }

    const int64_t uploadEndUs = esp_timer_get_time();

    ESP_LOGI(TAG, "Upload total: %.2f ms",
             (uploadEndUs - uploadStartUs) / 1000.0);

    client.stop();

    free(job.imageBuffer);
    markUploadComplete();
  }
}
bool sendInferenceResult(uint8_t *buffer, uint32_t size, float probability,
                         bool isNotAllowed, const String &boxesJson) {
  if (!buffer || size == 0 || !uploadQueue) {
    if (buffer) {
      free(buffer);
    }
    markUploadComplete();
    return false;
  }

  if (boxesJson.length() >= MAX_BOXES_JSON_LENGTH) {
    ESP_LOGE(TAG, "Boxes JSON too long (%u >= %u)",
             static_cast<unsigned>(boxesJson.length()),
             static_cast<unsigned>(MAX_BOXES_JSON_LENGTH));

    free(buffer);
    markUploadComplete();
    return false;
  }

  UploadJob job{};
  job.imageBuffer = buffer;
  job.imageSize = size;
  job.probability = probability;
  job.isNotAllowed = isNotAllowed;
  job.timestamp = static_cast<uint64_t>(time(nullptr)) * 1000ULL;

  strlcpy(job.boxesJson, boxesJson.length() ? boxesJson.c_str() : "[]",
          sizeof(job.boxesJson));

  if (xQueueSend(uploadQueue, &job, 0) != pdTRUE) {
    UploadJob stale{};

    if (xQueueReceive(uploadQueue, &stale, 0) == pdTRUE) {
      ESP_LOGW(TAG, "Replacing stale upload frame with newest frame");

      if (stale.imageBuffer) {
        free(stale.imageBuffer);
      }
    }

    if (xQueueSend(uploadQueue, &job, 0) != pdTRUE) {
      ESP_LOGW(TAG, "Failed to queue newest inference result");
      free(buffer);
      markUploadComplete();
      return false;
    }
  }

  return true;
}

// -----------------------------------------------------------------------------
// Inference task
// -----------------------------------------------------------------------------

static void inferenceTask(void *param) {
  (void)param;

  uint8_t *frameBuffer = nullptr;

  for (;;) {
    if (xQueueReceive(inferenceQueue, &frameBuffer, portMAX_DELAY) != pdTRUE) {
      continue;
    }

    if (!frameBuffer) {
      continue;
    }

    runInferenceOnBuffer(frameBuffer, IMAGE_BYTES_RGB565);
  }
}

// -----------------------------------------------------------------------------
// Sound playback and remote voice messages
// -----------------------------------------------------------------------------

static uint32_t lastQueuedAudioId = 0;
static unsigned long lastAudioCheck = 0;

static bool readHttpHeaders(WiFiClient &client, int &statusCode,
                            int &contentLength) {
  statusCode = 0;
  contentLength = -1;

  String statusLine = client.readStringUntil('\n');
  statusLine.trim();

  if (!statusLine.startsWith("HTTP/1.1 ") &&
      !statusLine.startsWith("HTTP/1.0 ")) {
    return false;
  }

  const int firstSpace = statusLine.indexOf(' ');
  if (firstSpace >= 0) {
    statusCode = statusLine.substring(firstSpace + 1).toInt();
  }

  while (client.connected()) {
    String line = client.readStringUntil('\n');

    if (line == "\r" || line.length() == 0) {
      break;
    }

    if (line.startsWith("Content-Length:")) {
      contentLength = line.substring(15).toInt();
    }
  }

  return statusCode > 0;
}

static void playRemoteAudio(uint32_t audioId) {
  if (WiFi.status() != WL_CONNECTED) {
    ESP_LOGW(TAG, "Cannot play remote audio: WiFi disconnected");
    return;
  }

  WiFiClient client;
  client.setTimeout(AUDIO_HTTP_TIMEOUT_MS);

  if (!client.connect(LAPTOP_IP, LAPTOP_PORT)) {
    ESP_LOGE(TAG, "Remote audio connection failed: %s:%d", LAPTOP_IP,
             LAPTOP_PORT);
    return;
  }

  client.printf("GET /api/audio-message/%lu HTTP/1.1\r\n"
                "Host: %s:%d\r\n"
                "Accept: application/octet-stream\r\n"
                "Connection: close\r\n"
                "\r\n",
                static_cast<unsigned long>(audioId), LAPTOP_IP, LAPTOP_PORT);

  int statusCode = 0;
  int contentLength = -1;

  if (!readHttpHeaders(client, statusCode, contentLength)) {
    ESP_LOGE(TAG, "Invalid HTTP response for remote audio");
    client.stop();
    return;
  }

  if (statusCode != 200) {
    ESP_LOGE(TAG, "Remote audio HTTP status: %d", statusCode);
    client.stop();
    return;
  }

  if (contentLength <= 0 || contentLength > AUDIO_MAX_PCM_BYTES) {
    ESP_LOGE(TAG, "Invalid remote PCM length: %d", contentLength);
    client.stop();
    return;
  }

  ESP_LOGI(TAG, "Playing remote audio %lu (%d bytes PCM16 mono @ 16 kHz)",
           static_cast<unsigned long>(audioId), contentLength);

  alignas(4) int16_t mono[256];
  alignas(4) int16_t stereo[512];

  int remaining = contentLength;

  while (remaining > 0) {
    const int wanted = min(remaining, static_cast<int>(sizeof(mono)));
    int bytesRead = client.readBytes(reinterpret_cast<char *>(mono), wanted);

    if (bytesRead <= 0) {
      ESP_LOGE(TAG, "Remote audio stream ended early (%d bytes remaining)",
               remaining);
      break;
    }

    bytesRead &= ~1;
    if (bytesRead == 0) {
      break;
    }

    const int samples = bytesRead / sizeof(int16_t);

    for (int i = 0; i < samples; ++i) {
      stereo[i * 2] = mono[i];
      stereo[i * 2 + 1] = mono[i];
    }

    size_t written = 0;
    const esp_err_t err =
        i2s_write(I2S_NUM_0, stereo, samples * 2 * sizeof(int16_t), &written,
                  portMAX_DELAY);

    if (err != ESP_OK) {
      ESP_LOGE(TAG, "I2S write failed while playing remote audio: %d",
               static_cast<int>(err));
      break;
    }

    remaining -= bytesRead;
  }

  client.stop();

  ESP_LOGI(TAG, "Remote audio %lu playback finished",
           static_cast<unsigned long>(audioId));
}

static void soundTask(void *param) {
  (void)param;

  SoundCommand command{};

  for (;;) {
    if (xQueueReceive(soundQueue, &command, portMAX_DELAY) != pdTRUE) {
      continue;
    }

    switch (command.type) {
    case SoundCommandType::LEAVE_IT:
      playLeaveIt();
      break;

    case SoundCommandType::REMOTE_AUDIO:
      playRemoteAudio(command.audioId);
      break;
    }
  }
}

void triggerLeaveItSound() {
  if (!soundQueue) {
    return;
  }

  SoundCommand command{
      .type = SoundCommandType::LEAVE_IT,
      .audioId = 0,
  };

  if (xQueueSend(soundQueue, &command, 0) != pdTRUE) {
    ESP_LOGW(TAG, "Sound queue full; dropping leave-it sound");
  }
}

static void checkAudioMessage() {
  if (!soundQueue || WiFi.status() != WL_CONNECTED) {
    return;
  }

  const unsigned long now = millis();

  if (now - lastAudioCheck < AUDIO_CHECK_INTERVAL_MS) {
    return;
  }

  lastAudioCheck = now;

  WiFiClient client;
  client.setTimeout(1000);

  if (!client.connect(LAPTOP_IP, LAPTOP_PORT)) {
    return;
  }

  client.print("GET /api/check-audio HTTP/1.1\r\n");
  client.print("Host: " + String(LAPTOP_IP) + ":" + String(LAPTOP_PORT) +
               "\r\n");
  client.print("Accept: application/json\r\n");
  client.print("Connection: close\r\n\r\n");

  int statusCode = 0;
  int contentLength = -1;

  if (!readHttpHeaders(client, statusCode, contentLength) ||
      statusCode != 200) {
    client.stop();
    return;
  }

  String body;
  const unsigned long deadline = millis() + 1000;

  while (static_cast<long>(deadline - millis()) > 0 &&
         (client.connected() || client.available())) {
    while (client.available()) {
      body += static_cast<char>(client.read());
    }
    delay(1);
  }

  client.stop();

  if (body.indexOf("\"available\":true") < 0) {
    return;
  }

  const int idPosition = body.indexOf("\"id\":");
  if (idPosition < 0) {
    return;
  }

  const uint32_t audioId =
      static_cast<uint32_t>(body.substring(idPosition + 5).toInt());

  if (audioId == 0 || audioId == lastQueuedAudioId) {
    return;
  }

  SoundCommand command{
      .type = SoundCommandType::REMOTE_AUDIO,
      .audioId = audioId,
  };

  if (xQueueSend(soundQueue, &command, 0) == pdTRUE) {
    lastQueuedAudioId = audioId;
    ESP_LOGI(TAG, "Queued remote audio message %lu",
             static_cast<unsigned long>(audioId));
  } else {
    ESP_LOGW(TAG, "Sound queue full; remote audio %lu will be retried",
             static_cast<unsigned long>(audioId));
  }
}

// -----------------------------------------------------------------------------
// WiFi / backend controls
// -----------------------------------------------------------------------------

static bool connectWiFi() {
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  ESP_LOGI(TAG, "Connecting to WiFi: %s", WIFI_SSID);

  const unsigned long start = millis();

  while (WiFi.status() != WL_CONNECTED && millis() - start < WIFI_TIMEOUT_MS) {
    delay(100);
  }

  if (WiFi.status() == WL_CONNECTED) {
    ESP_LOGI(TAG, "WiFi connected; IP=%s", WiFi.localIP().toString().c_str());
    return true;
  }

  ESP_LOGE(TAG, "WiFi connection failed");
  return false;
}

static void checkSleepMode() {
  if (WiFi.status() != WL_CONNECTED) {
    return;
  }

  WiFiClient client;
  client.setTimeout(2000);

  if (!client.connect(LAPTOP_IP, LAPTOP_PORT)) {
    return;
  }

  client.print("GET /api/sleep-mode HTTP/1.1\r\n");
  client.print("Host: " + String(LAPTOP_IP) + "\r\n");
  client.print("Connection: close\r\n\r\n");

  const unsigned long deadline = millis() + 2000;

  while (!client.available() && static_cast<long>(deadline - millis()) > 0) {
    delay(5);
  }

  while (client.available()) {
    const String line = client.readStringUntil('\n');

    if (line.indexOf("enabled") >= 0) {
      sleepEnabled = line.indexOf("true") >= 0;
      break;
    }
  }

  client.stop();

  ESP_LOGI(TAG, "Sleep mode: %s", sleepEnabled ? "ON" : "OFF");
}

// -----------------------------------------------------------------------------
// Deep sleep
// -----------------------------------------------------------------------------

static void goToDeepSleep() {
  time(&rtcTime);

  ESP_LOGI(TAG, "Sleeping %.1f s (boot #%d)", STREAM_INTERVAL_MS / 1000.0f,
           bootCount);

  // Give log output a moment to drain.
  delay(20);

  esp_sleep_enable_timer_wakeup(static_cast<uint64_t>(STREAM_INTERVAL_MS) *
                                1000ULL);

  esp_deep_sleep_start();
}

// -----------------------------------------------------------------------------
// Capture cycle
// -----------------------------------------------------------------------------

static void doCaptureCycle() {
  uint8_t *frameBuffer = nullptr;
  uint32_t frameSize = 0;

  if (!captureFrame(&frameBuffer, &frameSize)) {
    if (cycleEvents) {
      xEventGroupSetBits(cycleEvents, CYCLE_DONE_BITS);
    }
    return;
  }

  if (frameSize != IMAGE_BYTES_RGB565) {
    ESP_LOGE(TAG, "Frame-size mismatch before inference");
    free(frameBuffer);
    markInferenceUploadComplete();
    return;
  }

  if (xQueueSend(inferenceQueue, &frameBuffer, 0) != pdTRUE) {
    uint8_t *staleFrame = nullptr;

    if (xQueueReceive(inferenceQueue, &staleFrame, 0) == pdTRUE) {
      ESP_LOGW(TAG, "Replacing stale inference frame with newest frame");

      if (staleFrame) {
        free(staleFrame);
      }
    }

    if (xQueueSend(inferenceQueue, &frameBuffer, 0) != pdTRUE) {
      ESP_LOGW(TAG, "Failed to queue newest inference frame");
      free(frameBuffer);
      markInferenceUploadComplete();
    }
  }
}

// -----------------------------------------------------------------------------
// Arduino setup / loop
// -----------------------------------------------------------------------------

void setup() {
  ++bootCount;

  ESP_LOGI(TAG, "================================");
  ESP_LOGI(TAG, "DogCam boot #%d", bootCount);
  ESP_LOGI(TAG, "Reset reason=%d", static_cast<int>(esp_reset_reason()));
  ESP_LOGI(TAG, "================================");

  Wire.begin();

  pinMode(CAM_CS, OUTPUT);
  digitalWrite(CAM_CS, HIGH);
  SPI.begin(39, // SCK
            21, // MISO
            42, // MOSI
            CAM_CS);
  ESP_LOGI(TAG, "SPI begin returned, bus=%p", SPI.bus());

  SPI.beginTransaction(SPISettings(8000000, MSBFIRST, SPI_MODE0));

  ESP_LOGI(TAG, "SPI transaction started");

  uint8_t probe = SPI.transfer(0x00);

  ESP_LOGI(TAG, "Raw SPI transfer returned 0x%02X", probe);

  SPI.endTransaction();

  ESP_LOGI(TAG, "Raw SPI transaction ended");

  myCamera.begin();

  ESP_LOGI(TAG, "Camera initialized");

  if (rtcTime > 0) {
    struct timeval tv = {
        .tv_sec = rtcTime,
        .tv_usec = 0,
    };

    settimeofday(&tv, nullptr);
    ESP_LOGI(TAG, "Clock restored from RTC memory");
  }

  const bool wifiOk = connectWiFi();

  if (wifiOk) {
    setenv("TZ", "CET-1CEST,M3.5.0/2,M10.5.0/3", 1);
    tzset();

    const bool needNtp = (rtcTime == 0) || (bootCount % NTP_RESYNC_BOOTS == 1);

    if (needNtp) {
      configTime(0, 0, "pool.ntp.org");

      struct tm timeInfo{};

      if (getLocalTime(&timeInfo, 5000)) {
        time(&rtcTime);
        ESP_LOGI(TAG, "NTP sync complete");
      } else {
        ESP_LOGW(TAG, "NTP sync failed; keeping RTC time");
      }
    } else {
      time(&rtcTime);
    }
  }

  uploadQueue = xQueueCreate(UPLOAD_QUEUE_SIZE, sizeof(UploadJob));

  inferenceQueue = xQueueCreate(INFERENCE_QUEUE_SIZE, sizeof(uint8_t *));

  soundQueue = xQueueCreate(2, sizeof(SoundCommand));

  cycleEvents = xEventGroupCreate();

  if (!uploadQueue || !inferenceQueue || !soundQueue || !cycleEvents) {
    ESP_LOGE(TAG, "Failed to create queues/event group");
    return;
  }

  // Initialize ML before starting capture.
  inferenceSetup();

  xTaskCreatePinnedToCore(uploadTask, "uploadTask", 8192, nullptr, 3,
                          &uploadTaskHandle, 0);

  xTaskCreatePinnedToCore(inferenceTask, "inferenceTask", 32768, nullptr, 2,
                          &inferenceTaskHandle, 1);

  xTaskCreatePinnedToCore(soundTask, "soundTask", 6144, nullptr, 1,
                          &soundTaskHandle, 0);

  checkSleepMode();

  if (sleepEnabled) {
    xEventGroupClearBits(cycleEvents, CYCLE_DONE_BITS);

    doCaptureCycle();

    ESP_LOGI(TAG, "Waiting for inference/upload completion");

    const EventBits_t completed =
        xEventGroupWaitBits(cycleEvents, CYCLE_DONE_BITS, pdTRUE, pdTRUE,
                            pdMS_TO_TICKS(CYCLE_WAIT_TIMEOUT_MS));

    if ((completed & CYCLE_DONE_BITS) == CYCLE_DONE_BITS) {
      ESP_LOGI(TAG, "Inference upload complete");
    } else {
      ESP_LOGW(TAG, "Cycle timed out, completed bits=0x%02x",
               static_cast<unsigned>(completed));
    }

    goToDeepSleep();
  } else {
    ESP_LOGI(TAG, "Sleep disabled; continuous mode");
  }
}

void loop() {
  if (sleepEnabled) {
    goToDeepSleep();
  }

  static unsigned long lastCapture = 0;

  const unsigned long now = millis();

  if (now - lastCapture >= STREAM_INTERVAL_MS) {
    lastCapture = now;
    doCaptureCycle();
  }

  checkAudioMessage();

  delay(5);
}
