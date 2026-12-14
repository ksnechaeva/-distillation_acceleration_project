#!/usr/bin/env bash
set -eo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mode="${1:-smoke}"
case "$mode" in
    smoke|build) ;;
    predict)
        if [[ "$#" -ne 2 ]]; then
            echo "Usage: bash scripts/run_esp32_sim.sh predict 'SMS text'" >&2
            exit 2
        fi
        ;;
    *)
        echo "Usage: bash scripts/run_esp32_sim.sh [smoke|build|predict 'SMS text']" >&2
        exit 2
        ;;
esac

if [[ ! -f "$root/firmware/generated/student.espdl" || ! -f "$root/firmware/generated/embedding.bin" || ! -f "$root/firmware/generated/smoke_cases.hpp" ]]; then
    PYTHONPATH="$root/.tools/esp-export:$root/src" "$root/.venv/bin/python" \
        "$root/scripts/export_esp32_student.py"
fi

export IDF_TOOLS_PATH="$root/.tools/idf"
export IDF_TARGET=esp32s3
export ESP_EMU_DISABLE_AUTOUPDATES=1
export PATH="$root/.tools/esp-build/bin:/opt/miniconda3/bin:$PATH"
export PYTHONPATH="$root/.tools/esp-build${PYTHONPATH:+:$PYTHONPATH}"
source "$root/.tools/esp-idf/export.sh" >/dev/null

cd "$root/firmware"
idf.py build
idf.py merge-bin -o "$PWD/build/merged_flash.bin"

if [[ "$mode" == build ]]; then
    exit 0
fi

emu=("$root/.tools/bin/esp-emu" --chip esp32s3 --psram-size 8M
     --firmware build/merged_flash.bin --elf build/sms_student.elf --timeout 60s)
if [[ "$mode" == predict ]]; then
    "${emu[@]}" --inject-on SMS_READY --inject "$2\n" --exit-on SMS_PRED | tee build/esp-emu.log
    grep -q '^SMS_PRED ' build/esp-emu.log
else
    "${emu[@]}" --exit-on SMS_SELFTEST | tee build/esp-emu.log
    grep -q '^SMS_SELFTEST_OK' build/esp-emu.log
fi
