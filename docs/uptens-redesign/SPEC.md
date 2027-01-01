# UpTens redesign — design spec

Mockup: [`uptens-redesign.html`](uptens-redesign.html) (self-contained; add `?theme=light`, `?view=compact`, `?view=menu`).
Screenshots: `uptens-dark.png`, `uptens-light.png`, `uptens-compact-light.png`, `uptens-compact-dark.png`, `uptens-menubar-dark.png`.

This is a design only. The live monitor was not changed or restarted.

## What exists today

- Code: `~/tenscuda/monitor/` on tens (the `uptens` launcher runs `python3 -m monitor`). It is **not** in the tinytens repo. The window title is "TensCUDA Monitor".
- Toolkit: Python, GTK 4 + libadwaita (`Adw.ApplicationWindow`, `Adw.HeaderBar`), charts drawn with Cairo in `charts.py` (`AreaChart`, `FanGauge`). A terminal view lives in `term.py` (`--tty`).
- Refresh: `GLib.timeout_add_seconds(1, self._tick)` takes a `sysfs.snapshot()` every second. Server probes run on a background thread: discovery every 12 s, `/v1/models` + `/metrics` every 3 s, HTTP timeout 0.25 s.
- Data already collected:
  - Per card, from `/sys/class/tenstorrent/tenstorrent!*`: `tt_card_type`, `tt_aiclk`, `tt_fw_bundle_ver`, PCIe `current_link_speed`/`current_link_width`, and from hwmon: `temp1_input`, `power1_input`, `fan1_input`.
  - Host: motherboard and CPU temps from `/sys/class/hwmon`, RAM from `/proc/meminfo`, KMD version from `/sys/module/tenstorrent/version`.
  - Servers: model id, `vllm:num_requests_running`, `vllm:num_requests_waiting`, and tok/s from the delta of `vllm:generation_tokens_total`.
  - Workload activity from `~/.cache/tenscuda/activity.jsonl`.
- Not collected yet: speculative acceptance, KV cache usage, job progress/score/ETA, per-card DRAM, RAM-guard state, events.

## Problems in the current UI

1. The decode-speed area chart fills most of the window and has no axis labels or scale.
2. One line of tiny grey text holds FW, KMD, MB °C, CPU °C, RAM, model, tok/s and in-flight.
3. Per-card temperature and clock charts are flat, and the fan is a decorative spinner.
4. The motherboard, CPU and memory bars have no thresholds.
5. Nothing shows which job is on which card, progress, ETA, score, draft acceptance, PCIe link health, thermal state, or RAM-guard headroom.
6. There is no dark mode, and the UI is hard to read from across the room.

## Changes

| # | Change | Why it helps | Data source |
|---|---|---|---|
| 1 | **Hero decode speed**, 64 px: total tok/s across cards, with a relative-change badge such as "15.2× vs 9.25 tok/s baseline", plus a per-card breakdown and the single-user equivalent ("66 tok/s = 7.2×"). A sparkline underneath has a labeled y-axis (0/80/160) and a dashed baseline line. | Speed is the first thing to check from across the room, and Jake always wants relative changes next to raw numbers. | `serves.py` tok/s per base, summed. Baseline is a config value, default 9.25 (original TinyTens stack, single user). |
| 2 | **In-flight tile**: big count, slot pips per request, running/waiting per server, KV cache %. | Shows at a glance whether batching is working (4 streams on Card 0). | `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`. For non-vLLM jobs (DeepSeek), count the running eval process as 1. |
| 3 | **Draft acceptance tile**: accepted ÷ draft tokens over a rolling window, with a relative note vs the broken state (~0%). Turns red below 10% while speculative decoding is on. | A transposed draft head once dropped acceptance to ~0% and speed to 15 tok/s. This tile would have caught that immediately. | `/metrics`: delta of `vllm:spec_decode_num_accepted_tokens_total` ÷ delta of `vllm:spec_decode_num_draft_tokens_total`. |
| 4 | **Host RAM headroom tile**: GiB free, "X GiB above the 10 GiB guard", and a bar with the guard line drawn in red. | The guard has stopped runs before. Showing headroom warns before it trips. | `/proc/meminfo` `MemAvailable`. Guard threshold from config (default 10 GiB, matching `ram_guard.py --min-gib 10`). |
| 5 | **Per-card job panel**: card id, PCIe chip, status pill, model and job name, progress "71 / 198" with a bar, ETA, running score with a relative change vs a reference, and a footer (decode tok/s, draft acceptance, server health, CQ sleep on). | Answers "what is running where, how far along, and is it winning?" without reading logs. | Job registry (see plan). Eval dirs under `~/tinytens/out/gpqa-eval/`: `single_vs_vote.json` (n, planned, vote_at_4_correct, accuracy, estimated_remaining_h), `gpqa_diamond_summary.json` / `run.json` (`done`, correct, accuracy), and the tail of `run.log` for "[n/198]" lines and "exited rc=". Map jobs to cards through `run.json` `sessions[].devices`, the server port, or `/dev/tenstorrent/N` held open by the process. Read only scores and counts, never question or answer text. |
| 6 | **Stalled-job detection**: if a job's output file stops growing and the server's token counter stops moving while requests are still "running", the status pill turns red ("Stalled") and an event is logged. If the log shows "exited rc=" non-zero, the pill reads "Exited rc=N". | Catches a dead eval while the server still looks up. | mtime/size of `outputs.jsonl`, `generation_tokens_total` delta, `run.log` tail, process list. |
| 7 | **Per-card metric tiles** replace the flat area charts: big value, a status word plus colored dot, and a small sparkline. Temperature shows its limit as a dashed line. Clock reads "Full clock · no throttle" or "Throttled". The fan is a number in RPM, not a spinner. | Flat charts carried no information. A number plus a status reads from across the room. | hwmon temp/power/fan, `tt_aiclk`. Throttle = clock below the card's recent max (1350 MHz here) while the card is busy. |
| 8 | **PCIe link chip** on each card: "Gen5 x16" green, "Gen4 x1 · narrow link" amber. | Card 1 runs on Gen4 x1, which slows model loads and host transfers. It should be visible, not buried. | `current_link_speed` + `current_link_width`. Expected link per card in config. |
| 9 | **Host health gauges with thresholds**: CPU, motherboard, RAM and engine CPU, each with amber/red marks and a status word. CPU is labeled "95 °C = Ryzen boost target, normal under load". | 95 °C on Ryzen looked alarming before. The label explains it, and real limits still turn red. | hwmon (`k10temp`, board chip), `/proc/meminfo`, `/proc/<pid>/stat` CPU share of the server engine process. |
| 10 | **Event log**, newest first, with colored level dots: job started/finished, launch check passed, quality gate result, RAM guard tripped, server stopped, card reset, job stalled/exited, thermal warning. | Gives a history of what happened overnight without digging through logs. | Tail of guard logs and `run.log` files, `dmesg`/`journalctl -k` for tenstorrent resets (if readable without root), and state changes detected by the monitor itself. Keep the last 200 events in `~/.cache/tenscuda/uptens-events.jsonl`. |
| 11 | **Overall status pill** in the header: "All good", "1 notice · …", or a red alert, computed from the worst widget state. | One glance says whether anything needs attention. | Derived. |
| 12 | **Dark mode** (default, follows the system with Auto), plus a **light** theme. | Dark is easier on the eyes overnight and photographs well. | `Adw.StyleManager` color scheme. |
| 13 | **Compact mode** (440 px wide) and a **menu-bar/top-bar summary**: total tok/s with the relative change, both jobs with progress and score, card temps, RAM headroom, notices. | For a small window beside other work, or a glance without opening the app. | Same data. |
| 14 | Header keeps FW, KMD and card type, but as quiet context. Health values move out of the header into tiles. | Declutters the one-line header. | Existing snapshot fields. |

## Thresholds

| Metric | Green | Amber | Red |
|---|---|---|---|
| Card temperature | < 80 °C | 80–85 °C | > 85 °C (hwmon `temp1_max` if present) |
| AI clock, card busy | ≥ 95% of max | 80–95% | < 80% (throttling) |
| Card power | informational | near `power1_max` | at `power1_max` |
| PCIe link | matches expected (Card 0 Gen5 x16) | narrower than expected (Card 1 Gen4 x1) | link down |
| CPU package (Ryzen) | ≤ 90 °C | 90–95 °C, labeled "boost target, normal" | > 95 °C sustained, or clock throttling |
| Motherboard | < 70 °C | 70–85 °C | > 85 °C |
| Host RAM free | ≥ 12 GiB | 10–12 GiB | < 10 GiB (guard trips) |
| Draft acceptance | ≥ 30% | 10–30% | < 10% while speculation is enabled |
| Job progress | output advanced in the last 15 min | none for 15–30 min | none for > 30 min, or non-zero exit |

Every state pairs a color with a word (OK / Watch / Stalled), so it still reads in a photo or for color-blind viewers.

## Mockup values (overnight scenario, Jan 1)

- Total 140.2 tok/s = Card 0 at 130 tok/s with 4 in flight + Card 1 at 10.2 tok/s, which is 15.2× the 9.25 tok/s baseline. Card 0 single-user is 66 tok/s, 7.2×.
- Card 0: Qwen3.8-27B Lottolabs, GPQA Diamond vote@4, 71/198, vote 59/71 (83.1%), single 56/71 (78.9%), ETA ~7:55 AM, 71.6 °C, 51 W, 1350 MHz, 2,086 RPM, Gen5 x16, draft acceptance 55%, KV 35%.
- Card 1: DeepSeek-R1-70B 16K, 111/198, 52/111 (46.8%), ETA ~12:30 PM, 56.0 °C, 59 W, 1350 MHz, 3,287 RPM, Gen4 x1.
- Host: CPU 66 °C, motherboard 41 °C, RAM 14.0 / 30.5 GiB (16.6 GiB free), Lottolabs engine CPU 19%.

## Implementation plan (GTK 4 + libadwaita, no new toolkit)

1. **Theme**: call `Adw.StyleManager.get_default().set_color_scheme(PREFER_DARK)` with a header toggle for Dark / Light / Auto. Move colors into CSS classes (`.ok`, `.warn`, `.bad`) so both themes work.
2. **Layout**: replace the stacked charts in `window.py` with a `Gtk.Grid`: hero row (4 tiles), card row (one panel per card), bottom row (host health + events). Build tiles as small widgets: `HeroTile`, `JobPanel`, `MetricTile`, `ThresholdGauge`, `EventList`.
3. **Sparklines**: add a `Sparkline` Cairo widget derived from `AreaChart` that draws y-axis labels, optional threshold lines and a baseline line. Keep the existing ring buffer of samples.
4. **New collectors**, each cached and off the UI thread:
   - `metrics_extra.py`: speculative counters and KV usage from `/metrics` (3 s).
   - `jobs.py`: scan `~/tinytens/out/gpqa-eval/**` for known summary files every 10 s, parse counts, scores and ETA, map to cards, and detect stalls and exits. Only read summary JSON and log counters, never question text.
   - `events.py`: diff job/guard/server state and append to the events file.
   - `guard.py`: `MemAvailable` headroom against the configured guard.
5. **Relative changes**: a baseline config (`~/.config/uptens/baselines.json`, default tok/s 9.25) and a helper that formats "N.N×" or "+N.N%".
6. **Compact and menu**: `uptens --compact` opens the 440 px layout. A top-bar indicator can come later through the StatusNotifier/AppIndicator extension; compact mode ships first.
7. **Safety**: keep the 1 s tick cheap (sysfs reads only), keep HTTP probes at 3 s with the existing 0.25 s timeout, and never signal or restart servers or jobs. Deploy by restarting only the monitor window, at a time Jake picks.
8. **Test**: run the new window against recorded snapshots first (`--tty` style fixtures), then side by side with the current window. Check both themes and the compact layout.
