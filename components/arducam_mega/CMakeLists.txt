file(GLOB_RECURSE ARDUCAM_SOURCES
    "src/*.c"
    "src/*.cpp"
)

idf_component_register(
    SRCS ${ARDUCAM_SOURCES}
    INCLUDE_DIRS "src"
    REQUIRES arduino-esp32
)

# Arducam upstream code produces warnings that Arduino normally tolerates.
# Do not promote these specific third-party warnings to build errors.
target_compile_options(${COMPONENT_LIB} PRIVATE
    -Wno-error=switch
    -Wno-error=implicit-fallthrough
    -Wno-error=type-limits
)
