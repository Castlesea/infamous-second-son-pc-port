// SPDX-License-Identifier: GPL-2.0-or-later
// ISS_TECHNIQUE_COST=1 with ISS_ENGINE_MARKERS=1 (diagnosis, native renderer plan phase 0,
// 2026-11-26): the command processor's time by engine technique (the FX class drawing), for the
// native segments (NativePassExecute, attributed to the technique of their first draw: the lanes
// note the engine marker before it, native_passes.cpp) and for the draws it records itself
// (Rasterizer::Draw, attributed to the marker before the draw). With it the engine markers no
// longer close the native segments (they did: one draw per segment, 27 FPS), so the costs are
// those of normal play. Every 10 s, TECHNIQUE_COST lines: technique vtable (eboot relative),
// segments and draws per frame, command processor ms per frame, native and command processor
// paths apart.
// ISS_TECHNIQUE_ORDER=1 (with it): the frame after each report, in command processor order, the
// runs of draws of one technique into the same targets (TECHNIQUE_ORDER lines: vtable, color
// target 0 and its format, depth target, blend mask, native and command processor draws): the
// order of the engine's passes in a frame.

namespace {
struct TechniqueCostEntry {
    u64 vtable{};
    u64 native_cycles{}, generic_cycles{};
    u64 native_segments{}, native_draws{}, generic_draws{};
    // Generic draws over ~200 us (a pipeline compile, an upload or a wait inside the draw): apart,
    // so one heavy event is not read as a cost per draw.
    u64 spike_cycles{}, spikes{};
};
constexpr u32 TechniqueReasonCount = 32;
constexpr const char* technique_reason_names[TechniqueReasonCount] = {
    "state", "no_shape", "no_template", "views", "pipeline", "format", "buffer", "ring", "pool",
    "command", "not_ready", "class_left", "blend_left", "buf_resource", "buf_vertex", "buf_index",
    "rej_context", "rej_user", "rej_inherited", "rej_pipeline", "rej_samplers", "rej_arena",
    "rej_targets", "rej_textures", "rej_formats", "rej_env", "rej_inherited_state", "rej_dynamic",
    "rej_assumed", "buf_args", "r30", "r31"};
struct TechniqueOrderRun {
    u64 vtable{}, color{}, depth{};
    u32 color_format{}, blend{}, native_draws{}, generic_draws{}, calls{};
    double ms{};
};
struct TechniqueCostState {
    std::mutex mutex;
    std::unordered_map<u64, TechniqueCostEntry> by_technique;
    u64 window_start_tsc{}, window_start_frame{};
    u64 order_frame{}; ///< the frame ISS_TECHNIQUE_ORDER records (0: none)
    std::mutex reason_mutex;
    std::unordered_map<u64, std::array<u64, TechniqueReasonCount>> reasons; ///< by technique
    std::vector<TechniqueOrderRun> order;
};
bool TechniqueOrderEnabled() {
    static const bool enabled = [] {
        const char* p = std::getenv("ISS_TECHNIQUE_ORDER");
        return p && p[0] == '1';
    }();
    return enabled;
}
void TechniqueOrderPrint(TechniqueCostState& st) {
    double total = 0;
    u32 draws = 0;
    for (const auto& r : st.order) {
        total += r.ms;
        draws += r.native_draws + r.generic_draws;
    }
    std::fprintf(stderr, "TECHNIQUE_ORDER frame=%llu runs=%zu draws=%u ms=%.3f\n",
                 (unsigned long long)st.order_frame, st.order.size(), draws, total);
    for (size_t i = 0; i < st.order.size(); ++i) {
        const auto& r = st.order[i];
        std::fprintf(stderr,
                     "TECHNIQUE_ORDER %zu vtable=0x%llx color=0x%llx fmt=%u depth=0x%llx blend=0x%x "
                     "native=%u cp=%u calls=%u ms=%.3f\n",
                     i, (unsigned long long)r.vtable, (unsigned long long)r.color, r.color_format,
                     (unsigned long long)r.depth, r.blend, r.native_draws, r.generic_draws, r.calls,
                     r.ms);
    }
    std::fflush(stderr);
    st.order.clear();
    st.order_frame = 0;
}
TechniqueCostState& TechniqueCosts() {
    static TechniqueCostState state;
    return state;
}
} // namespace

bool TechniqueCostEnabled() {
    static const bool enabled = [] {
        const char* p = std::getenv("ISS_TECHNIQUE_COST");
        return p && p[0] == '1';
    }();
    return enabled;
}

void TechniqueReasonAdd(u64 technique, u32 reason, u32 draws) {
    auto& st = TechniqueCosts();
    std::scoped_lock lock{st.reason_mutex};
    st.reasons[technique][std::min(reason, TechniqueReasonCount - 1)] += draws;
}

u64 TechniqueCostCurrent() {
    return g_technique_current;
}

void TechniqueCostAdd(u64 technique, u64 cycles, u32 draws, bool native, const AmdGpu::Regs* regs) {
    constexpr double cycles_per_ms = 3'000'000.0; // TSC ~3 GHz (PASS_COST's assumption)
    auto& st = TechniqueCosts();
    std::scoped_lock lock{st.mutex};
    auto& e = st.by_technique[technique];
    if (technique && !e.vtable) {
        e.vtable = *reinterpret_cast<const u64*>(technique) - IssImageBase();
    }
    if (st.order_frame && regs) {
        const u64 frame = g_iss_frame.load(std::memory_order_relaxed);
        if (frame > st.order_frame) {
            TechniqueOrderPrint(st);
        } else if (frame == st.order_frame) {
            TechniqueOrderRun run{e.vtable};
            const auto& cb = regs->color_buffers[0];
            if (cb && regs->color_target_mask.GetMask(0) != 0) {
                run.color = cb.Address();
                run.color_format = u32(cb.info.format);
            }
            if (regs->depth_buffer.DepthValid()) run.depth = regs->depth_buffer.DepthAddress();
            for (u32 i = 0; i < 8; ++i)
                if (regs->color_buffers[i] && regs->color_target_mask.GetMask(i) != 0 &&
                    regs->blend_control[i].enable)
                    run.blend |= 1u << i;
            auto* last = st.order.empty() ? nullptr : &st.order.back();
            if (!last || last->vtable != run.vtable || last->color != run.color ||
                last->depth != run.depth || last->blend != run.blend) {
                st.order.push_back(run);
                last = &st.order.back();
            }
            (native ? last->native_draws : last->generic_draws) += draws;
            ++last->calls;
            last->ms += double(cycles) / cycles_per_ms;
        }
    }
    if (native) {
        e.native_cycles += cycles;
        ++e.native_segments;
        e.native_draws += draws;
    } else {
        e.generic_cycles += cycles;
        e.generic_draws += draws;
        if (cycles > 600'000) {
            e.spike_cycles += cycles;
            ++e.spikes;
        }
    }
    const u64 now = __rdtsc();
    if (st.window_start_tsc == 0) {
        st.window_start_tsc = now;
        st.window_start_frame = g_iss_frame.load(std::memory_order_relaxed);
        return;
    }
    // ~10 s at 3 GHz (the report divides by the frames of the window, not by the clock).
    if (now - st.window_start_tsc < 30'000'000'000ull) return;
    const u64 frames = std::max<u64>(1, g_iss_frame.load(std::memory_order_relaxed) - st.window_start_frame);
    // By vtable (several technique objects share one class).
    std::unordered_map<u64, TechniqueCostEntry> by_vtable;
    u64 total = 0;
    for (const auto& [t, v] : st.by_technique) {
        auto& o = by_vtable[v.vtable];
        o.vtable = v.vtable;
        o.native_cycles += v.native_cycles;
        o.generic_cycles += v.generic_cycles;
        o.native_segments += v.native_segments;
        o.native_draws += v.native_draws;
        o.generic_draws += v.generic_draws;
        o.spike_cycles += v.spike_cycles;
        o.spikes += v.spikes;
        total += v.native_cycles + v.generic_cycles;
    }
    std::vector<TechniqueCostEntry> list;
    for (const auto& [vt, v] : by_vtable) list.push_back(v);
    std::sort(list.begin(), list.end(), [](const auto& a, const auto& b) {
        return a.native_cycles + a.generic_cycles > b.native_cycles + b.generic_cycles;
    });
    std::fprintf(stderr, "TECHNIQUE_COST window frames=%llu attributed_ms_per_frame=%.3f techniques=%zu\n",
                 (unsigned long long)frames, double(total) / cycles_per_ms / double(frames), list.size());
    for (size_t i = 0; i < std::min<size_t>(list.size(), 30); ++i) {
        const auto& v = list[i];
        std::fprintf(stderr,
                     "TECHNIQUE_COST vtable=0x%llx ms_per_frame=%.3f share=%.1f%% native[ms=%.3f segs=%.1f draws=%.1f] "
                     "cp[ms=%.3f draws=%.1f spikes=%.2f spike_ms=%.3f]\n",
                     (unsigned long long)v.vtable,
                     double(v.native_cycles + v.generic_cycles) / cycles_per_ms / double(frames),
                     100.0 * double(v.native_cycles + v.generic_cycles) / double(std::max<u64>(1, total)),
                     double(v.native_cycles) / cycles_per_ms / double(frames),
                     double(v.native_segments) / double(frames), double(v.native_draws) / double(frames),
                     double(v.generic_cycles) / cycles_per_ms / double(frames),
                     double(v.generic_draws) / double(frames), double(v.spikes) / double(frames),
                     double(v.spike_cycles) / cycles_per_ms / double(frames));
    }
    {
        // TECHNIQUE_REASON: per frame, why the draws of each technique (vtable) went to the
        // command processor path, for the techniques above.
        std::unordered_map<u64, std::array<u64, TechniqueReasonCount>> by_vtable;
        {
            std::scoped_lock reason_lock{st.reason_mutex};
            for (const auto& [t, counts] : st.reasons) {
                u64 vt = 0;
                if (const auto it = st.by_technique.find(t); it != st.by_technique.end()) vt = it->second.vtable;
                else if (t) vt = *reinterpret_cast<const u64*>(t) - IssImageBase();
                auto& o = by_vtable[vt];
                for (u32 i = 0; i < TechniqueReasonCount; ++i) o[i] += counts[i];
            }
            st.reasons.clear();
        }
        for (size_t i = 0; i < std::min<size_t>(list.size(), 30); ++i) {
            const auto it = by_vtable.find(list[i].vtable);
            if (it == by_vtable.end()) continue;
            char line[1024];
            int n = std::snprintf(line, sizeof(line), "TECHNIQUE_REASON vtable=0x%llx",
                                  (unsigned long long)list[i].vtable);
            for (u32 k = 0; k < TechniqueReasonCount; ++k)
                if (it->second[k])
                    n += std::snprintf(line + n, sizeof(line) - n, " %s=%.1f", technique_reason_names[k],
                                       double(it->second[k]) / double(frames));
            std::fprintf(stderr, "%s\n", line);
        }
    }
    std::fflush(stderr);
    st.by_technique.clear();
    if (TechniqueOrderEnabled() && !st.order_frame) {
        st.order.clear();
        st.order_frame = g_iss_frame.load(std::memory_order_relaxed) + 1;
    }
    st.window_start_tsc = now;
    st.window_start_frame = g_iss_frame.load(std::memory_order_relaxed);
}
