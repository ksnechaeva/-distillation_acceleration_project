idf_component_register(
    SRCS "app_main.cpp"
    INCLUDE_DIRS "../generated"
    PRIV_REQUIRES esp_timer esp_driver_uart
    EMBED_FILES "../generated/student.espdl" "../generated/embedding.bin"
)
