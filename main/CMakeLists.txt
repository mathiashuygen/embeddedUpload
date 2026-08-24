idf_component_register(
    SRCS
        "main.cpp"
        "dogcam_app.cpp"
        "inference.cpp"
        "detector_helpers.cpp"
    INCLUDE_DIRS "."
    REQUIRES
        arduino-esp32
        esp-tflite-micro
        arducam_mega
        esp_driver_i2s
        esp_timer
)
