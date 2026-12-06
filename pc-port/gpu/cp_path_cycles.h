// SPDX-License-Identifier: GPL-2.0-or-later
// ISS_CP_PATH_CYCLES=1 (diagnosis): exclusive time of the rasterizer entry points, by path, on
// the thread that runs them. Every few seconds: milliseconds per wall second (the share of a
// core) and microseconds per call of each path; the rest of the command processor's busy time
// is packet processing and waits outside these entry points.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <intrin.h>

namespace iss::cp_path {

enum Path : std::uint32_t {
    ShadowNative, GbufferNative, ShadowSuffix, Draw, DrawIndirect, Dispatch,
    // Functions the paths share (their time leaves the path that called them).
    RecorderExecute, MaterialBind, MaterialFind, PrepareRender, BeginRender, BindRes, BindTex,
    BindVertex, BindIndex, Dynamic, Reset,
    // Phases of NativeRecorderExecute (Switch).
    RecChain, RecTargets, RecBarriers, RecDraws, RecReads, RecSubmit, RecAccess,
    // Phases of NativeComputeExecute (its scope is RecSubmit: the checks before the first).
    CsTextures, CsReads, CsWrites, CsBarriers, CsRecord, CsAccess,
    // Phases of the direct draw path (Rasterizer::Draw, Switch) and the command processor's
    // waits for the recording thread (Scheduler::SyncRecorder), 2026-12-05.
    DrawPrologue, DrawFast, DrawItem, DrawLookup, RecorderSync, PathCount
};

inline bool Enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("ISS_CP_PATH_CYCLES");
        return value && value[0] == '1';
    }();
    return enabled;
}

// Inclusive sub-timers of the native segment checks (2026-12-05, fase 2 passo 2): they do not
// pause the exclusive scopes above, so their time stays in rec_chain / rec_targets as well (those
// columns keep their meaning). Each covers one part of NativePassExecute:
//  rec_keys: state words, first key, assumed words, the inherited key checks (rec_chain);
//  rec_arena: the arena read checks, CPU clean / published arena (rec_chain);
//  rec_pre: DrainDrawPipe, SubmitFeedbackBatch, PeriodicSubmit, PopPendingOperations (rec_targets);
//  rec_texvalid: TexturesValid of every template (rec_targets);
//  rec_survey: the alias/feedback survey and guard (rec_targets);
//  rec_formats: the attachment format check after BeginRendering (rec_targets).
// Counters (per flip): segments that reached the checks, their keys, distinct masks hashed, arena
// reads, merged clean ranges (ISS_NATIVE_PASSES_CLEAN_MERGE), images, templates.
// Columns appended at the end of the ISS_CP_PATH_FRAMES row (after bind_tex_calls).
enum Detail : std::uint32_t {
    DetKeys, DetArena, DetPre, DetTexValid, DetSurvey, DetFormats, DetailCount
};
enum Count : std::uint32_t {
    CntSegChecked, CntKeys, CntMasks, CntArenaReads, CntCleanRanges, CntImages, CntTemplates,
    CountCount
};

struct Totals {
    std::array<std::atomic<std::uint64_t>, PathCount> cycles{}, calls{};
    std::array<std::atomic<std::uint64_t>, DetailCount> detail{};
    std::array<std::atomic<std::uint64_t>, CountCount> counts{};
    std::atomic<std::uint64_t> events{};
    std::uint64_t start_cycles{};
    std::chrono::steady_clock::time_point start_time{};
    bool started{};
};
inline Totals& State() {
    static Totals totals;
    return totals;
}

// ISS_CP_PATH_FRAMES=path (with ISS_CP_PATH_CYCLES=1): instead of the 5 s CP_PATH_CYCLES lines,
// one CSV row per game flip (the same rows as frames.csv, from its second flip on) with each
// path's exclusive milliseconds in that flip's window, to see what grows in a slow frame.
inline std::FILE* FrameFile() {
    static std::FILE* file = [] {
        const char* path = std::getenv("ISS_CP_PATH_FRAMES");
        std::FILE* f = Enabled() && path && *path ? std::fopen(path, "wb") : nullptr;
        if (f) std::setvbuf(f, nullptr, _IOFBF, 1 << 18);
        return f;
    }();
    return file;
}

inline void Report() {
    if (FrameFile()) return;
    auto& t = State();
    const auto now = std::chrono::steady_clock::now();
    const std::uint64_t cycles = __rdtsc();
    if (!t.started) {
        t.started = true;
        t.start_time = now;
        t.start_cycles = cycles;
        return;
    }
    const double seconds = std::chrono::duration<double>(now - t.start_time).count();
    if (seconds < 5.0) return;
    const double hz = double(cycles - t.start_cycles) / seconds;
    static const char* const names[PathCount] = {"shadow_native", "gbuffer_native",
                                                  "shadow_suffix", "draw", "draw_indirect",
                                                  "dispatch", "recorder_execute",
                                                  "material_bind", "material_find",
                                                  "prepare_render", "begin_render", "bind_res",
                                                  "bind_tex", "bind_vertex", "bind_index",
                                                  "dynamic", "reset", "rec_chain",
                                                  "rec_targets", "rec_transit", "rec_draws",
                                                  "rec_reads", "rec_submit", "rec_access",
                                                  "cs_textures", "cs_reads", "cs_writes",
                                                  "cs_barriers", "cs_record", "cs_access",
                                                  "draw_prologue", "draw_fast", "draw_item",
                                                  "draw_lookup", "recorder_sync"};
    char line[4096];
    int n = std::snprintf(line, sizeof(line), "CP_PATH_CYCLES seconds=%.1f", seconds);
    for (std::uint32_t p = 0; p < PathCount; ++p) {
        const std::uint64_t c = t.cycles[p].exchange(0, std::memory_order_relaxed);
        const std::uint64_t k = t.calls[p].exchange(0, std::memory_order_relaxed);
        const double ms = double(c) / hz * 1000.0;
        n += std::snprintf(line + n, sizeof(line) - n, " %s=%.1fms/s,%.2fus,%llu/s", names[p],
                           ms / seconds, k ? ms * 1000.0 / double(k) : 0.0,
                           (unsigned long long)(double(k) / seconds));
    }
    std::fprintf(stderr, "%s\n", line);
    t.start_time = now;
    t.start_cycles = cycles;
}

struct Frame {
    std::int32_t path = -1;
    std::uint64_t start{};
};
inline thread_local Frame current;

// Exclusive accounting: an inner scope pauses the outer one.
class Scope {
public:
    explicit Scope(Path path) : enabled{Enabled()} {
        if (!enabled) return;
        const std::uint64_t now = __rdtsc();
        if (current.path >= 0)
            State().cycles[current.path].fetch_add(now - current.start, std::memory_order_relaxed);
        saved = current;
        current = {std::int32_t(path), now};
        State().calls[path].fetch_add(1, std::memory_order_relaxed);
    }
    ~Scope() {
        if (!enabled) return;
        const std::uint64_t now = __rdtsc();
        State().cycles[current.path].fetch_add(now - current.start, std::memory_order_relaxed);
        current = {saved.path, now};
        if ((State().events.fetch_add(1, std::memory_order_relaxed) & 0xFFFF) == 0) Report();
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    bool enabled;
    Frame saved{};
};

// The current scope continues as `path` (phases of one function).
inline void Switch(Path path) {
    if (!Enabled() || current.path < 0) return;
    const std::uint64_t now = __rdtsc();
    State().cycles[current.path].fetch_add(now - current.start, std::memory_order_relaxed);
    current = {std::int32_t(path), now};
}

// An inclusive sub-timer (see Detail): adds its cycles to detail[d], nothing else.
class DetailScope {
public:
    explicit DetailScope(Detail d) : detail{d}, start{Enabled() ? __rdtsc() : 0} {}
    ~DetailScope() { Stop(); }
    /// Ends it early (once).
    void Stop() {
        if (!start) return;
        State().detail[detail].fetch_add(__rdtsc() - start, std::memory_order_relaxed);
        start = 0;
    }
    DetailScope(const DetailScope&) = delete;
    DetailScope& operator=(const DetailScope&) = delete;

private:
    Detail detail;
    std::uint64_t start;
};

inline void AddCount(Count c, std::uint64_t n) {
    if (Enabled()) State().counts[c].fetch_add(n, std::memory_order_relaxed);
}

// Called at each game flip (vk_presenter.cpp, after Common::Perf::OnFlip).
inline void OnFlip() {
    std::FILE* f = FrameFile();
    if (!f) return;
    static const char* const names[PathCount] = {"shadow_native", "gbuffer_native",
                                                  "shadow_suffix", "draw", "draw_indirect",
                                                  "dispatch", "recorder_execute",
                                                  "material_bind", "material_find",
                                                  "prepare_render", "begin_render", "bind_res",
                                                  "bind_tex", "bind_vertex", "bind_index",
                                                  "dynamic", "reset", "rec_chain",
                                                  "rec_targets", "rec_transit", "rec_draws",
                                                  "rec_reads", "rec_submit", "rec_access",
                                                  "cs_textures", "cs_reads", "cs_writes",
                                                  "cs_barriers", "cs_record", "cs_access",
                                                  "draw_prologue", "draw_fast", "draw_item",
                                                  "draw_lookup", "recorder_sync"};
    static const auto start_time = std::chrono::steady_clock::now();
    static const std::uint64_t start_cycles = __rdtsc();
    static std::uint64_t rows = 0;
    static std::chrono::steady_clock::time_point last{};
    const auto now = std::chrono::steady_clock::now();
    auto& t = State();
    std::array<std::uint64_t, PathCount> cycles{}, calls{};
    for (std::uint32_t p = 0; p < PathCount; ++p) {
        cycles[p] = t.cycles[p].exchange(0, std::memory_order_relaxed);
        calls[p] = t.calls[p].exchange(0, std::memory_order_relaxed);
    }
    // The sub-timers and counters of the native segment checks (DetailScope, AddCount), after the
    // columns above (their positions do not change).
    static const char* const detail_names[DetailCount] = {"rec_keys", "rec_arena", "rec_pre",
                                                          "rec_texvalid", "rec_survey",
                                                          "rec_formats"};
    static const char* const count_names[CountCount] = {"np_seg_checked", "np_keys", "np_masks",
                                                        "np_arena_reads", "np_clean_ranges",
                                                        "np_images", "np_templates"};
    std::array<std::uint64_t, DetailCount> detail{};
    std::array<std::uint64_t, CountCount> counts{};
    for (std::uint32_t d = 0; d < DetailCount; ++d)
        detail[d] = t.detail[d].exchange(0, std::memory_order_relaxed);
    for (std::uint32_t c = 0; c < CountCount; ++c)
        counts[c] = t.counts[c].exchange(0, std::memory_order_relaxed);
    if (rows++ == 0) {
        std::fputs("frame,window_ms", f);
        for (std::uint32_t p = 0; p < PathCount; ++p) std::fprintf(f, ",%s_ms", names[p]);
        std::fputs(",draw_calls,dispatch_calls,bind_tex_calls", f);
        for (std::uint32_t d = 0; d < DetailCount; ++d) std::fprintf(f, ",%s_ms", detail_names[d]);
        for (std::uint32_t c = 0; c < CountCount; ++c) std::fprintf(f, ",%s", count_names[c]);
        std::fputs("\n", f);
        last = now;
        return;
    }
    const double seconds = std::chrono::duration<double>(now - start_time).count();
    const double hz = seconds > 0.0 ? double(__rdtsc() - start_cycles) / seconds : 3e9;
    std::fprintf(f, "%llu,%.3f", (unsigned long long)(rows - 1),
                 std::chrono::duration<double, std::milli>(now - last).count());
    for (std::uint32_t p = 0; p < PathCount; ++p)
        std::fprintf(f, ",%.3f", double(cycles[p]) / hz * 1000.0);
    std::fprintf(f, ",%llu,%llu,%llu", (unsigned long long)calls[Draw],
                 (unsigned long long)calls[Dispatch], (unsigned long long)calls[BindTex]);
    for (std::uint32_t d = 0; d < DetailCount; ++d)
        std::fprintf(f, ",%.3f", double(detail[d]) / hz * 1000.0);
    for (std::uint32_t c = 0; c < CountCount; ++c)
        std::fprintf(f, ",%llu", (unsigned long long)counts[c]);
    std::fputs("\n", f);
    last = now;
}

} // namespace iss::cp_path
