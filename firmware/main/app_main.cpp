#include "dl_model_base.hpp"
#include "driver/uart.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "smoke_cases.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

extern const uint8_t student_start[] asm("_binary_student_espdl_start");
extern const uint8_t student_end[] asm("_binary_student_espdl_end");
extern const uint8_t embedding_start[] asm("_binary_embedding_bin_start");
extern const uint8_t embedding_end[] asm("_binary_embedding_bin_end");

namespace {

constexpr uint32_t kInternalCaps = MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT;
constexpr uint32_t kPsramCaps = MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT;

size_t blob_size(const uint8_t* start, const uint8_t* end)
{
    return reinterpret_cast<uintptr_t>(end) - reinterpret_cast<uintptr_t>(start);
}

struct Result {
    float logits[2];
    int64_t micros;

    int label() const { return logits[1] > logits[0]; }
};

Result infer(dl::Model& model, dl::TensorBase& input, dl::TensorBase& output,
             const uint8_t* text, size_t length)
{
    const int64_t started = esp_timer_get_time();
    auto* features = static_cast<int8_t*>(input.data);
    const float input_rescale = DL_RESCALE(input.exponent);
    // ESP-PPQ exposes NHWC with shape [1, 1, bytes, embedding_dim].
    for (size_t pos = 0; pos < kMaxBytes; ++pos) {
        const size_t token = pos < length ? static_cast<size_t>(text[pos]) + 1 : 0;
        for (size_t dim = 0; dim < kEmbeddingDim; ++dim) {
            const size_t offset = (token * kEmbeddingDim + dim) * sizeof(float);
            float value;
            std::memcpy(&value, embedding_start + offset, sizeof(value));
            features[pos * kEmbeddingDim + dim] = dl::quantize<int8_t>(value, input_rescale);
        }
    }
    model.run(dl::RUNTIME_MODE_SINGLE_CORE);
    const auto* values = static_cast<const int8_t*>(output.data);
    const float scale = DL_SCALE(output.exponent);
    return {{dl::dequantize(values[0], scale), dl::dequantize(values[1], scale)},
            esp_timer_get_time() - started};
}

void receive_sms(dl::Model& model, dl::TensorBase& input, dl::TensorBase& output)
{
    ESP_ERROR_CHECK(uart_driver_install(UART_NUM_0, 512, 0, 0, nullptr, 0));
    uint8_t text[kMaxBytes];
    size_t length = 0;
    bool truncated = false;
    std::puts("SMS_READY");
    while (true) {
        uint8_t byte;
        if (uart_read_bytes(UART_NUM_0, &byte, 1, portMAX_DELAY) != 1) {
            continue;
        }
        if (byte == '\n') {
            if (!truncated && length && text[length - 1] == '\r') {
                --length;
            }
            const auto result = infer(model, input, output, text, length);
            std::printf("SMS_PRED class=%d l0=%.6f l1=%.6f us=%lld\n",
                        result.label(), result.logits[0], result.logits[1],
                        static_cast<long long>(result.micros));
            length = 0;
            truncated = false;
        } else if (length < kMaxBytes) {
            text[length++] = byte;
        } else {
            truncated = true;
        }
    }
}

} // namespace

extern "C" void app_main()
{
    const size_t internal_before = heap_caps_get_free_size(kInternalCaps);
    const size_t psram_before = heap_caps_get_free_size(kPsramCaps);
    ESP_ERROR_CHECK(heap_caps_monitor_local_minimum_free_size_start());
    dl::Model model(reinterpret_cast<const char*>(student_start), fbs::MODEL_LOCATION_IN_FLASH_RODATA);
    auto inputs = model.get_inputs();
    auto outputs = model.get_outputs();
    if (inputs.size() != 1 || outputs.size() != 1) {
        std::puts("SMS_SELFTEST_FAIL invalid model interface");
        return;
    }
    auto& input = *inputs.begin()->second;
    auto& output = *outputs.begin()->second;
    if (input.dtype != dl::DATA_TYPE_INT8 || output.dtype != dl::DATA_TYPE_INT8 ||
        input.shape != std::vector<int>{1, 1, kMaxBytes, kEmbeddingDim} ||
        output.shape != std::vector<int>{1, 2} ||
        blob_size(embedding_start, embedding_end) != 257 * kEmbeddingDim * sizeof(float)) {
        std::puts("SMS_SELFTEST_FAIL unexpected tensor format");
        return;
    }

    std::printf("SMS_MODEL espdl_bytes=%zu embedding_bytes=%zu\n",
                blob_size(student_start, student_end), blob_size(embedding_start, embedding_end));
    bool passed = true;
    size_t index = 0;
    (void)infer(model, input, output, kSmokeCases[0].bytes, kSmokeCases[0].length);
    const float tolerance = DL_SCALE(output.exponent) + 1e-6f;
    for (const auto& sample : kSmokeCases) {
        const auto result = infer(model, input, output, sample.bytes, sample.length);
        const float delta = std::max(std::fabs(result.logits[0] - sample.expected[0]),
                                     std::fabs(result.logits[1] - sample.expected[1]));
        const int expected_class = sample.expected[1] > sample.expected[0];
        const bool match = delta <= tolerance && result.label() == expected_class;
        passed &= match;
        std::printf("SMS_CASE %zu class=%d expected=%d l0=%.6f l1=%.6f delta=%.6f us=%lld %s\n",
                    index++, result.label(), expected_class, result.logits[0], result.logits[1], delta,
                    static_cast<long long>(result.micros), match ? "OK" : "FAIL");
    }

    const size_t internal_min = heap_caps_get_minimum_free_size(kInternalCaps);
    const size_t psram_min = heap_caps_get_minimum_free_size(kPsramCaps);
    ESP_ERROR_CHECK(heap_caps_monitor_local_minimum_free_size_stop());
    std::printf("SMS_HEAP internal_peak_extra=%zu psram_peak_extra=%zu "
                "internal_min_free=%zu psram_min_free=%zu\n",
                internal_before - std::min(internal_before, internal_min),
                psram_before - std::min(psram_before, psram_min), internal_min, psram_min);
    std::printf("SMS_STACK min_free=%zu\n", static_cast<size_t>(uxTaskGetStackHighWaterMark(nullptr)));
    std::puts(passed ? "SMS_SELFTEST_OK" : "SMS_SELFTEST_FAIL");
    if (passed) {
        receive_sms(model, input, output);
    }
}
