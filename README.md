# DogCam ESP-IDF + Arduino + esp-tflite-micro migration

This project migrates the ESP32 firmware from the Arduino sketch layout to an
ESP-IDF project while keeping Arduino APIs for Wi-Fi, SPI, Wire, String and the
existing camera/audio code.

The ML runtime is now Espressif `esp-tflite-micro`, so supported convolution
operators can use the ESP-NN optimized kernels.

## Already migrated

- custom 128x128 grid detector
- current 8x8x5 output format
- uint8 input/output
- internal-SRAM tensor arena first, PSRAM fallback
- detector decode + NMS
- RGB565 -> RGB888 model input
- fast no-resize path when camera and model are both 128x128
- inference FreeRTOS task
- upload FreeRTOS task
- Wi-Fi connection
- multipart upload to `/upload-inference`
- bounding-box JSON upload
- fixed FreeRTOS queue corruption bug by replacing queued `String` with a fixed char buffer
- sleep-mode polling
- sound-trigger polling
- deep sleep
- NTP/RTC time handling
- I2S voice playback
- 240 MHz CPU / Octal PSRAM / 16 MB flash defaults

## Files from your old Arduino project that are still required

They were not uploaded in the conversation, so copy the exact versions from
your working Arduino project into `main/`:

- `ardCam.h`
- any source file used by `ardCam.h` that belongs to your sketch rather than an installed library
- `audio.h`
- `secrets.h`

A `secrets.example.h` is included.

`image_config.h` is provided by this migration and is configured for:

- camera: 128x128 RGB565
- model: 128x128
- expected raw frame: 32768 bytes

## Arducam library

Your existing code uses `ardCam.h` and the Arducam Mega camera API. The
migration calls:

    CAM_IMAGE_MODE_128X128
    CAM_IMAGE_PIX_FMT_RGB565

The Arducam Mega SDK provides native 128x128 image mode.

If `ardCam.h` is a wrapper from your current sketch, copy it into `main/`.
If it includes an Arduino library from `~/Arduino/libraries`, that library also
needs to be vendored or registered as an ESP-IDF component.

## Add dependencies

From this project directory:

    idf.py add-dependency "espressif/arduino-esp32^3.3.11"
    idf.py add-dependency "espressif/esp-tflite-micro^1.3.7"

Then:

    idf.py set-target esp32s3
    idf.py reconfigure
    idf.py build

If you already have a working `sdkconfig` from the benchmark project, keeping
that configuration is preferable. The supplied `sdkconfig.defaults` captures
the important settings.

## Flash

    idf.py -p /dev/ttyACM0 flash monitor

## Expected ML startup log

You should see something similar to:

    DOG_INFERENCE: Initializing optimized TFLite Micro detector
    DOG_INFERENCE: Tensor arena: internal SRAM, used=168220 / 196608 bytes
    DOG_INFERENCE: Detector ready: 128x128 -> 8x8x5

If internal SRAM is too fragmented once the complete application is running,
the firmware automatically falls back to PSRAM.

## Important behavioral fixes compared with the uploaded sketch

1. The uploaded `esp32Server(1).ino` still captured 96x96, while the current
   model/config is 128x128. This migration uses native 128x128 capture.

2. A FreeRTOS queue performs a byte copy of queue items. Queuing Arduino
   `String boxesJson` corrupts its internal pointer. This migration queues a
   fixed `char boxesJson[2048]` instead.

3. The old Chirale include/runtime is completely removed from the detector.
   The project uses the Espressif TFLite Micro component.

4. `Serial` logging is replaced with `ESP_LOG*`, so logs appear reliably in
   `idf.py monitor`.

## Backend/frontend

No backend or frontend protocol change is required. The ESP32 still posts the
same multipart form fields:

- `metadata`
- `image`

and metadata still contains:

    type
    probability
    result
    boxes
    timestamp
# embeddedUpload
