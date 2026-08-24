#pragma once

#include "ardCam.h"

// Current detector/camera geometry.
#define IMAGE_WIDTH 320
#define IMAGE_HEIGHT 320
#define IMAGE_BYTES_RGB565 (IMAGE_WIDTH * IMAGE_HEIGHT * 2)

// Arducam Mega supports a native 128x128 mode.
#define DOGCAM_CAPTURE_MODE CAM_IMAGE_MODE_320X320
