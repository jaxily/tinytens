#!/usr/bin/env bash
set -euo pipefail

echo "=== Firmware ==="
cat /sys/class/tenstorrent/*/tt_fw_bundle_ver 2>/dev/null || echo "no /sys/class/tenstorrent devices found"

echo "=== Host RAM & Disk ==="
free -h
df -h /home

echo "=== PCIe Links ==="
lspci -vv 2>/dev/null | grep -A2 -i tenstorrent | grep -i 'LnkSta' || echo "no Tenstorrent PCIe entries"

echo "=== Active Device Holders ==="
fuser -v /dev/tenstorrent/* 2>&1 || true
