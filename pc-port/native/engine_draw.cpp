// SPDX-License-Identifier: GPL-2.0-or-later
// ISS_ENGINE_MARKERS=1: the engine's draw routines (CUSA00004) tell the command processor what
// they draw. Each hooked routine writes a NOP packet carrying the engine objects (pass
// technique, material, geometry, draw item) into the command buffer, then runs unchanged. The
// native renderer keys its prepared draws by these objects instead of the decoded commands.
//
// Routines (all `push rbp; mov rbp,rsp; push r15..r12; push rbx` prologues):
//   0x1a1960 DrawItem(technique, context, item)                 item+0x18 -> {geometry, material}
//   0x1a1770 DrawInstanced(technique, context, instances, count, geometry)   main passes
//   0x43d480 DrawInstancedDepth(technique, context, instances, count, geometry)  depth passes
//   0x448640 BindMaterial(technique, context, material)
// The context holds the draw command buffer at +8: {+8 end, +0x10 cursor, +0x18 reserve
// callback(buffer, dwords, user), +0x20 user}.
#include "geometry.h"
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <algorithm>
#include <array>
#include <chrono>
#include <map>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace {
constexpr std::uint32_t MarkerMagic = 0x49535300u; // 'ISS' and the marker kind
constexpr std::uint32_t MarkerDwords = 10;         // header and nine payload dwords
enum MarkerKind : std::uint32_t { Item = 1, Instanced = 2, InstancedDepth = 3, Material = 4, ItemEnd = 5 };
bool item_ranges{};
bool material_resource_census{};
unsigned char* engine_image{};
std::uint32_t material_start_frame{1200};

struct CommandBuffer {
    std::uint64_t reserved;
    std::uint32_t* end;
    std::uint32_t* cursor;
    bool (ISS_SYSV* reserve)(CommandBuffer*, std::uint32_t, void*);
    void* user;
};

// ISS_ENGINE_BUCKET_CENSUS=1 (diagnosis, native renderer plan phase 1): the frame bucket each
// technique class draws in. The context the draw routines get is the bucket's graphics context
// (eboot sub_198A70 writes the bucket index at +0xDE90 of each context it takes from the pool
// sub_1F2C60, and the draw command buffer is at +8). Every ~1200 frames, BUCKET_CENSUS lines:
// vtable (eboot relative), bucket, hooked calls.
bool bucket_census{};
std::mutex bucket_mutex;
std::map<std::pair<std::uint64_t, std::uint32_t>, std::uint64_t> buckets;
std::uint32_t bucket_last_frame{};
void NoteBucket(std::uint64_t technique, std::uint64_t context) {
    if (!bucket_census || !technique || !context || !engine_image) return;
    // The field read must be mapped: checked once per context (pooled, a few dozen).
    static thread_local std::uint64_t checked{};
    if (context != checked) {
        MEMORY_BASIC_INFORMATION mbi{};
        const auto field = reinterpret_cast<const void*>(context + 0xDE90);
        if (!VirtualQuery(field, &mbi, sizeof(mbi)) || mbi.State != MEM_COMMIT ||
            (mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD)) ||
            reinterpret_cast<std::uint64_t>(mbi.BaseAddress) + mbi.RegionSize < context + 0xDE98)
            return;
        checked = context;
    }
    const auto bucket = *reinterpret_cast<const std::uint32_t*>(context + 0xDE90);
    const auto vtable = *reinterpret_cast<const std::uint64_t*>(technique) -
                        reinterpret_cast<std::uint64_t>(engine_image);
    const auto frame = *reinterpret_cast<const std::uint32_t*>(engine_image + 0x1d20384);
    std::scoped_lock lock{bucket_mutex};
    ++buckets[{vtable, bucket}];
    if (bucket_last_frame == 0) bucket_last_frame = frame;
    if (frame - bucket_last_frame < 1200) return;
    std::fprintf(stderr, "BUCKET_CENSUS frames=%u entries=%zu\n", frame - bucket_last_frame, buckets.size());
    for (const auto& [key, calls] : buckets)
        std::fprintf(stderr, "BUCKET_CENSUS vtable=0x%llx bucket=%u calls=%llu\n",
                     (unsigned long long)key.first, key.second, (unsigned long long)calls);
    std::fflush(stderr);
    buckets.clear();
    bucket_last_frame = frame;
}

void Emit(void* context, std::uint32_t kind, std::uint64_t a, std::uint64_t b, std::uint64_t c,
          std::uint64_t d) {
    auto* dcb = reinterpret_cast<CommandBuffer*>(static_cast<unsigned char*>(context) + 8);
    if (static_cast<std::uint64_t>(dcb->end - dcb->cursor) < MarkerDwords &&
        !dcb->reserve(dcb, MarkerDwords, dcb->user)) {
        return;
    }
    std::uint32_t* p = dcb->cursor;
    // Type 3 NOP (opcode 0x10), nine payload dwords.
    p[0] = (3u << 30) | ((MarkerDwords - 2) << 16) | (0x10u << 8);
    p[1] = MarkerMagic | kind;
    std::memcpy(p + 2, &a, 8);
    std::memcpy(p + 4, &b, 8);
    std::memcpy(p + 6, &c, 8);
    std::memcpy(p + 8, &d, 8);
    dcb->cursor = p + MarkerDwords;
}

using Draw3 = void(ISS_SYSV*)(std::uint64_t, std::uint64_t, std::uint64_t);
using Draw5 = void(ISS_SYSV*)(std::uint64_t, std::uint64_t, std::uint64_t, std::uint32_t,
                              std::uint64_t);
Draw3 original_item{}, original_material{};
Draw5 original_instanced{}, original_depth{};
using RenderJobFn = std::uint64_t(ISS_SYSV*)(std::uint64_t, std::uint64_t, double);
RenderJobFn original_render_job{};
unsigned char* render_job_image{};
std::uint32_t render_job_start_frame{1200};

std::uint64_t HashBytes(std::uint64_t hash, const void* data, std::size_t size) {
    const auto* bytes = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < size; ++i)
        hash = (hash ^ bytes[i]) * 0x100000001b3ull;
    return hash;
}

void NoteMaterialResources(std::uint64_t technique, std::uint64_t material) {
    if (!material_resource_census || !material || !engine_image) return;
    const auto frame = *reinterpret_cast<const std::uint32_t*>(engine_image + 0x1d20384);
    if (frame < material_start_frame || frame - material_start_frame >= 3) return;
    const auto* block = *reinterpret_cast<const unsigned char* const*>(material + 0x28);
    if (!block) return;
    const auto image_count = *reinterpret_cast<const std::uint32_t*>(technique + 0x6c);
    const auto sampler_count = *reinterpret_cast<const std::uint32_t*>(technique + 0x80);
    const auto sampler_base = *reinterpret_cast<const std::int32_t*>(technique + 0x84);
    if (image_count > 128 || sampler_count > 128 || sampler_base < 0 || sampler_base > 1024) {
        std::fprintf(stderr, "MATERIAL_BIND frame=%u technique=0x%llx material=0x%llx rejected_counts=%u/%u\n",
                     frame, (unsigned long long)technique, (unsigned long long)material,
                     image_count, sampler_count);
        return;
    }
    std::uint64_t hash = HashBytes(0xcbf29ce484222325ull, block, 16);
    for (std::uint32_t i = 0; i < image_count; ++i) {
        const auto* entry = reinterpret_cast<const unsigned char*>(technique + 0x2c + 4ull * i);
        const auto index = *reinterpret_cast<const std::uint16_t*>(entry + 2);
        if (index > 1024) {
            std::fprintf(stderr, "MATERIAL_BIND frame=%u technique=0x%llx material=0x%llx rejected_image_index=%u\n",
                         frame, (unsigned long long)technique, (unsigned long long)material, index);
            return;
        }
        hash = HashBytes(hash, entry, 4);
        hash = HashBytes(hash, block + 32ull + 32ull * index, 32);
    }
    for (std::uint32_t i = 0; i < sampler_count; ++i) {
        const auto* entry = reinterpret_cast<const unsigned char*>(technique + 0x70 + 4ull * i);
        const auto index = *reinterpret_cast<const std::uint16_t*>(entry + 2);
        if (index > 1024) {
            std::fprintf(stderr, "MATERIAL_BIND frame=%u technique=0x%llx material=0x%llx rejected_sampler_index=%u\n",
                         frame, (unsigned long long)technique, (unsigned long long)material, index);
            return;
        }
        hash = HashBytes(hash, entry, 4);
        const auto offset = 32ll + 32ll * sampler_base + 16ll * index;
        hash = HashBytes(hash, block + offset, 16);
    }
    std::fprintf(stderr,
                 "MATERIAL_BIND frame=%u technique=0x%llx material=0x%llx images=%u samplers=%u sharp_hash=0x%llx\n",
                 frame, (unsigned long long)technique, (unsigned long long)material,
                 image_count, sampler_count, (unsigned long long)hash);
}

// ISS_CONST_DESC=1 (with ISS_ENGINE_MARKERS=1; native renderer plan phase 1, 2026-12-05): are the
// shader constants of a technique class's draws the same frame after frame? The engine keeps a
// shadow of each stage's constants in the context's constant state (context+296, eboot
// sub_16AA0 writes it) and at each draw (sub_14AD0) copies the dirty stages into a new block of
// its per-frame ring and points the user data at it: the per-frame pointers (vs2/vs4/vs8/vs12,
// ps12) are those blocks. Here, after each hooked call of the class ISS_CONST_DESC_VTABLE (eboot
// relative, default 0xd0fac8 CFxDeferredObject, the G-buffer), the VS and PS shadows (VS
// +12432, PS +6288 of the state, sizes in dwords the u16 at the start of the stage layout at
// +49552 / +49544) are compared with the same call's last sighting (identity: kind, technique,
// geometry, and material/item or the instance count). Every 10 s CONST_DESC lines: same/different
// per stage, and which dwords changed most.
namespace const_desc {
constexpr std::size_t KeepDwords = 192;
bool enabled{};
std::uint64_t filter{0xd0fac8};
struct Seen {
    std::uint16_t vs_size, ps_size;
    std::array<std::uint32_t, KeepDwords> vs, ps;
};
struct Shard {
    std::mutex mutex;
    std::unordered_map<std::uint64_t, Seen> seen;
};
std::array<Shard, 16> shards;
std::atomic<std::uint64_t> calls{}, in_class{}, first_seen{}, vs_same{}, vs_diff{}, ps_same{},
    ps_diff{}, size_changes{}, vs_large{}, ps_large{};
std::array<std::atomic<std::uint64_t>, KeepDwords> vs_changed{}, ps_changed{};
// A changed dword is "shared" when another draw of the class wrote the same value at the same index
// earlier in the same engine frame (a per-frame value: time, camera), else "own" (the object's).
std::array<std::atomic<std::uint64_t>, KeepDwords> vs_shared{}, ps_shared{};
std::array<std::atomic<std::uint64_t>, KeepDwords> vs_last{}, ps_last{}; ///< frame << 32 | value
std::atomic<std::uint64_t> vs_size_max{}, ps_size_max{};
std::atomic<std::int64_t> last_report{};

void Top(const char* name, std::array<std::atomic<std::uint64_t>, KeepDwords>& changed,
         std::array<std::atomic<std::uint64_t>, KeepDwords>& shared) {
    struct Row { std::uint64_t count, shared; std::uint32_t index; };
    std::vector<Row> v;
    std::uint64_t all = 0, all_shared = 0;
    for (std::uint32_t i = 0; i < KeepDwords; ++i) {
        const auto c = changed[i].exchange(0), sh = shared[i].exchange(0);
        if (c) v.push_back({c, sh, i});
        all += c;
        all_shared += sh;
    }
    std::sort(v.begin(), v.end(), [](const Row& a, const Row& b) { return a.count > b.count; });
    char line[4096];
    int n = std::snprintf(line, sizeof(line),
                          "CONST_DESC %s_changed_dwords total=%llu shared=%.1f%% (index:count:shared%%)", name,
                          (unsigned long long)all, all ? 100.0 * double(all_shared) / double(all) : 0.0);
    for (std::size_t i = 0; i < v.size() && i < 40 && n < int(sizeof(line)) - 40; ++i)
        n += std::snprintf(line + n, sizeof(line) - n, " %u:%llu:%.0f", v[i].index,
                           (unsigned long long)v[i].count, 100.0 * double(v[i].shared) / double(v[i].count));
    std::fprintf(stderr, "%s\n", line);
}

void Report() {
    const auto now = std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    auto last = last_report.load(std::memory_order_relaxed);
    if (last == 0) {
        last_report.compare_exchange_strong(last, now);
        return;
    }
    if (now - last < 10 || !last_report.compare_exchange_strong(last, now)) return;
    std::fprintf(stderr,
                 "CONST_DESC window calls=%llu in_class=%llu first_seen=%llu vtable=0x%llx "
                 "vs[same=%llu different=%llu size_max=%llu over_kept=%llu] "
                 "ps[same=%llu different=%llu size_max=%llu over_kept=%llu] size_changes=%llu\n",
                 (unsigned long long)calls.exchange(0), (unsigned long long)in_class.exchange(0),
                 (unsigned long long)first_seen.exchange(0), (unsigned long long)filter,
                 (unsigned long long)vs_same.exchange(0), (unsigned long long)vs_diff.exchange(0),
                 (unsigned long long)vs_size_max.load(), (unsigned long long)vs_large.exchange(0),
                 (unsigned long long)ps_same.exchange(0), (unsigned long long)ps_diff.exchange(0),
                 (unsigned long long)ps_size_max.load(), (unsigned long long)ps_large.exchange(0),
                 (unsigned long long)size_changes.exchange(0));
    Top("vs", vs_changed, vs_shared);
    Top("ps", ps_changed, ps_shared);
    std::fflush(stderr);
}

std::uint16_t StageSize(std::uint64_t state, std::uint32_t layout_offset) {
    const auto layout = *reinterpret_cast<const std::uint16_t* const*>(state + layout_offset);
    if (!layout) return 0;
    return std::min<std::uint16_t>(*layout, 1536);
}

void Compare(const std::uint32_t* shadow, std::uint16_t size, const std::uint32_t* kept,
             std::uint16_t kept_size, std::atomic<std::uint64_t>& same,
             std::atomic<std::uint64_t>& diff,
             std::array<std::atomic<std::uint64_t>, KeepDwords>& changed,
             std::array<std::atomic<std::uint64_t>, KeepDwords>& shared,
             const std::array<std::uint64_t, KeepDwords>& seen_before) {
    const std::uint32_t n = std::min<std::uint32_t>(std::min(size, kept_size), KeepDwords);
    bool any = size != kept_size;
    for (std::uint32_t i = 0; i < n; ++i)
        if (shadow[i] != kept[i]) {
            any = true;
            changed[i].fetch_add(1, std::memory_order_relaxed);
            if (seen_before[i]) shared[i].fetch_add(1, std::memory_order_relaxed);
        }
    (any ? diff : same).fetch_add(1, std::memory_order_relaxed);
}

/// For each index, whether another draw wrote this value there this frame; then records ours.
void SharedThisFrame(const std::uint32_t* shadow, std::uint16_t size, std::uint32_t frame,
                     std::array<std::atomic<std::uint64_t>, KeepDwords>& last,
                     std::array<std::uint64_t, KeepDwords>& out) {
    const std::uint32_t n = std::min<std::uint32_t>(size, KeepDwords);
    for (std::uint32_t i = 0; i < n; ++i) {
        const std::uint64_t mine = (std::uint64_t(frame) << 32) | shadow[i];
        out[i] = last[i].exchange(mine, std::memory_order_relaxed) == mine;
    }
}

void Note(std::uint32_t kind, std::uint64_t technique, std::uint64_t context, std::uint64_t a,
          std::uint64_t b, std::uint64_t c) {
    calls.fetch_add(1, std::memory_order_relaxed);
    Report();
    if (!technique || !context || !engine_image) return;
    const auto vtable = *reinterpret_cast<const std::uint64_t*>(technique) -
                        reinterpret_cast<std::uint64_t>(engine_image);
    if (filter && vtable != filter) return;
    in_class.fetch_add(1, std::memory_order_relaxed);
    const std::uint64_t state = context + 296;
    const auto vs_size = StageSize(state, 49552), ps_size = StageSize(state, 49544);
    const auto* vs = reinterpret_cast<const std::uint32_t*>(state + 12432);
    const auto* ps = reinterpret_cast<const std::uint32_t*>(state + 6288);
    if (vs_size > KeepDwords) vs_large.fetch_add(1, std::memory_order_relaxed);
    if (ps_size > KeepDwords) ps_large.fetch_add(1, std::memory_order_relaxed);
    for (auto* m : {&vs_size_max, &ps_size_max}) {
        const std::uint64_t v = m == &vs_size_max ? vs_size : ps_size;
        auto cur = m->load(std::memory_order_relaxed);
        while (v > cur && !m->compare_exchange_weak(cur, v)) {
        }
    }
    std::uint64_t id = 0xcbf29ce484222325ull;
    const auto mix = [&](std::uint64_t x) { id = (id ^ x) * 0x100000001b3ull; id ^= id >> 29; };
    mix(kind);
    mix(technique);
    mix(a);
    // An instanced call's instance list and count are rebuilt every frame: its identity is the
    // technique and geometry; an item call's adds the material and item.
    mix(kind == 1 ? b : 0);
    mix(kind == 1 ? c : 0);
    const auto frame = *reinterpret_cast<const std::uint32_t*>(engine_image + 0x1d20384);
    std::array<std::uint64_t, KeepDwords> vs_before{}, ps_before{};
    SharedThisFrame(vs, vs_size, frame, vs_last, vs_before);
    SharedThisFrame(ps, ps_size, frame, ps_last, ps_before);
    auto& shard = shards[id & 15];
    std::scoped_lock lock{shard.mutex};
    if (shard.seen.size() > 65536) shard.seen.clear();
    auto [it, fresh] = shard.seen.try_emplace(id);
    Seen& k = it->second;
    if (!fresh) {
        if (k.vs_size != vs_size || k.ps_size != ps_size) size_changes.fetch_add(1, std::memory_order_relaxed);
        Compare(vs, vs_size, k.vs.data(), k.vs_size, vs_same, vs_diff, vs_changed, vs_shared, vs_before);
        Compare(ps, ps_size, k.ps.data(), k.ps_size, ps_same, ps_diff, ps_changed, ps_shared, ps_before);
    } else {
        first_seen.fetch_add(1, std::memory_order_relaxed);
    }
    k.vs_size = vs_size;
    k.ps_size = ps_size;
    std::memcpy(k.vs.data(), vs, 4ull * std::min<std::size_t>(vs_size, KeepDwords));
    std::memcpy(k.ps.data(), ps, 4ull * std::min<std::size_t>(ps_size, KeepDwords));
}
} // namespace const_desc

void ISS_SYSV DrawItem(std::uint64_t technique, std::uint64_t context, std::uint64_t item) {
    const auto* part = *reinterpret_cast<const std::uint64_t* const*>(item + 0x18);
    const auto geometry = part[0], material = part[1];
    NoteBucket(technique, context);
    Emit(reinterpret_cast<void*>(context), Item, technique, geometry, material, item);
    original_item(technique, context, item);
    if (const_desc::enabled) const_desc::Note(Item, technique, context, geometry, material, item);
    if (item_ranges) Emit(reinterpret_cast<void*>(context), ItemEnd, technique, geometry, material, item);
}
void ISS_SYSV DrawInstanced(std::uint64_t technique, std::uint64_t context,
                            std::uint64_t instances, std::uint32_t count, std::uint64_t geometry) {
    NoteBucket(technique, context);
    Emit(reinterpret_cast<void*>(context), Instanced, technique, geometry, instances, count);
    original_instanced(technique, context, instances, count, geometry);
    if (const_desc::enabled) const_desc::Note(Instanced, technique, context, geometry, instances, count);
    if (item_ranges) Emit(reinterpret_cast<void*>(context), ItemEnd, technique, geometry, instances, count);
}
void ISS_SYSV DrawInstancedDepth(std::uint64_t technique, std::uint64_t context,
                                 std::uint64_t instances, std::uint32_t count,
                                 std::uint64_t geometry) {
    NoteBucket(technique, context);
    Emit(reinterpret_cast<void*>(context), InstancedDepth, technique, geometry, instances, count);
    original_depth(technique, context, instances, count, geometry);
    if (const_desc::enabled) const_desc::Note(InstancedDepth, technique, context, geometry, instances, count);
    if (item_ranges) Emit(reinterpret_cast<void*>(context), ItemEnd, technique, geometry, instances, count);
}
void ISS_SYSV BindMaterial(std::uint64_t technique, std::uint64_t context, std::uint64_t material) {
    NoteMaterialResources(technique, material);
    NoteBucket(technique, context);
    Emit(reinterpret_cast<void*>(context), Material, technique, material, 0, 0);
    original_material(technique, context, material);
}

std::uint64_t ISS_SYSV RenderJob(std::uint64_t context, std::uint64_t token, double xmm0) {
    const auto frame = *reinterpret_cast<const std::uint32_t*>(render_job_image + 0x1d20384);
    if (frame < render_job_start_frame || frame - render_job_start_frame >= 3)
        return original_render_job(context, token, xmm0);
    const auto index = *reinterpret_cast<const std::uint32_t*>(context + 0xde90);
    const auto list = *reinterpret_cast<const std::uint64_t*>(context + 0xdea0);
    if (index >= 41 || list == 0)
        return original_render_job(context, token, xmm0);
    const auto bounds = *reinterpret_cast<const std::uint64_t*>(list + 0x4dcc + 8 * index);
    const auto lo = static_cast<std::uint32_t>(bounds);
    const auto hi = static_cast<std::uint32_t>(bounds >> 32);
    std::map<std::uint64_t, std::uint32_t> vtables;
    if (hi >= lo && hi - lo <= 20000) {
        const auto items = *reinterpret_cast<const std::uint64_t*>(list + 0x4db8);
        const auto keys = *reinterpret_cast<const std::uint64_t*>(list + 0x4dc0);
        if (items && keys) {
            for (auto i = lo; i < hi; ++i) {
                const auto key = *reinterpret_cast<const std::uint64_t*>(keys + 8ull * i);
                const auto item = items + ((key & 0xffffu) << 7);
                const auto technique = *reinterpret_cast<const std::uint64_t*>(item + 8);
                if (technique)
                    ++vtables[*reinterpret_cast<const std::uint64_t*>(technique) -
                              reinterpret_cast<std::uint64_t>(render_job_image)];
            }
        }
    }
    auto* dcb = reinterpret_cast<const CommandBuffer*>(context + 8);
    const auto before = reinterpret_cast<std::uintptr_t>(dcb->cursor);
    const auto result = original_render_job(context, token, xmm0);
    const auto after = reinterpret_cast<std::uintptr_t>(dcb->cursor);
    std::fprintf(stderr,
                 "RENDER_JOB frame=%u id=%u lo=%u hi=%u thread=%lu dcb_before=0x%llx dcb_after=0x%llx\n",
                 frame, index, lo, hi, GetCurrentThreadId(),
                 static_cast<unsigned long long>(before),
                 static_cast<unsigned long long>(after));
    for (const auto& [vtable, count] : vtables)
        std::fprintf(stderr, "RENDER_JOB_VTABLE frame=%u id=%u vtable=0x%llx items=%u\n",
                     frame, index, static_cast<unsigned long long>(vtable), count);
    return result;
}

// The 13 prologue bytes run from a trampoline that jumps back after them; the entry becomes
// `movabs rax, hook; jmp rax` (RAX carries no argument in these routines).
constexpr unsigned char Prologue[13] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41,
                                        0x56, 0x41, 0x55, 0x41, 0x54, 0x53};
unsigned char* trampolines{};

void* Hook(unsigned char* image, std::size_t entry, std::uintptr_t hook, std::size_t slot) {
    unsigned char* code = image + entry;
    if (std::memcmp(code, Prologue, sizeof(Prologue)) != 0) {
        std::fprintf(stderr, "ENGINE_MARKERS rejected: eboot+0x%zx prologue mismatch\n", entry);
        return nullptr;
    }
    unsigned char* t = trampolines + slot * 32;
    std::memcpy(t, Prologue, sizeof(Prologue));
    const auto back = reinterpret_cast<std::uintptr_t>(code + sizeof(Prologue));
    const unsigned char jump_back[6] = {0xff, 0x25, 0, 0, 0, 0};
    std::memcpy(t + 13, jump_back, 6);
    std::memcpy(t + 19, &back, 8);
    unsigned char patch[13] = {0x48, 0xb8};
    const auto target = hook;
    std::memcpy(patch + 2, &target, 8);
    patch[10] = 0xff;
    patch[11] = 0xe0;
    patch[12] = 0x90;
    DWORD old, ignored;
    if (!VirtualProtect(code, sizeof(patch), PAGE_EXECUTE_READWRITE, &old)) return nullptr;
    std::memcpy(code, patch, sizeof(patch));
    if (!VirtualProtect(code, sizeof(patch), old, &ignored) ||
        !FlushInstructionCache(GetCurrentProcess(), code, sizeof(patch))) {
        return nullptr;
    }
    return t;
}
} // namespace

namespace iss::native {
int InstallEngineMarkers(unsigned char* image, std::size_t image_size) {
    const char* enabled = std::getenv("ISS_ENGINE_MARKERS");
    if (!enabled || enabled[0] != '1') return 0;
    const char* ranges = std::getenv("ISS_NATIVE_ITEM_RANGES");
    item_ranges = ranges && std::strcmp(ranges, "1") == 0;
    // ISS_TECHNIQUE_COST (diagnosis, gpu/technique_cost.inl) needs the end markers too.
    if (const char* cost = std::getenv("ISS_TECHNIQUE_COST"); cost && cost[0] == '1') item_ranges = true;
    const char* material_flag = std::getenv("ISS_MATERIAL_RESOURCE_CENSUS");
    material_resource_census = material_flag && material_flag[0] == '1';
    if (const char* start = std::getenv("ISS_MATERIAL_RESOURCE_CENSUS_START_FRAME"))
        material_start_frame = static_cast<std::uint32_t>(std::strtoul(start, nullptr, 10));
    engine_image = image;
    if (const char* census = std::getenv("ISS_ENGINE_BUCKET_CENSUS"); census && census[0] == '1')
        bucket_census = true;
    if (const char* cd = std::getenv("ISS_CONST_DESC"); cd && cd[0] == '1') {
        const_desc::enabled = true;
        if (const char* vt = std::getenv("ISS_CONST_DESC_VTABLE"))
            const_desc::filter = std::strtoull(vt, nullptr, 0);
        std::fprintf(stderr, "CONST_DESC on vtable=0x%llx\n", (unsigned long long)const_desc::filter);
    }
    if (image_size <= 0x448640 + 16) return -1;
    trampolines = static_cast<unsigned char*>(
        VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
    if (!trampolines) return -1;
    // All identities are checked before the first patch.
    for (const std::size_t entry : {0x1a1960u, 0x1a1770u, 0x43d480u, 0x448640u}) {
        if (std::memcmp(image + entry, Prologue, sizeof(Prologue)) != 0) {
            std::fprintf(stderr, "ENGINE_MARKERS rejected: eboot+0x%zx prologue mismatch\n",
                         entry);
            return -1;
        }
    }
    original_item = reinterpret_cast<Draw3>(Hook(image, 0x1a1960, reinterpret_cast<std::uintptr_t>(&DrawItem), 0));
    original_instanced = reinterpret_cast<Draw5>(Hook(image, 0x1a1770, reinterpret_cast<std::uintptr_t>(&DrawInstanced), 1));
    original_depth = reinterpret_cast<Draw5>(Hook(image, 0x43d480, reinterpret_cast<std::uintptr_t>(&DrawInstancedDepth), 2));
    original_material = reinterpret_cast<Draw3>(Hook(image, 0x448640, reinterpret_cast<std::uintptr_t>(&BindMaterial), 3));
    if (!original_item || !original_instanced || !original_depth || !original_material) {
        return -1;
    }
    std::fputs("ENGINE_MARKERS installed at eboot+0x1a1960/0x1a1770/0x43d480/0x448640\n", stderr);
    return 1;
}
int InstallRenderJobCensus(unsigned char* image, std::size_t image_size) {
    const char* enabled = std::getenv("ISS_RENDER_JOB_CENSUS");
    if (!enabled || enabled[0] != '1') return 0;
    if (image_size <= 0x1d20384 + sizeof(std::uint32_t) ||
        std::memcmp(image + 0x198720, Prologue, sizeof(Prologue)) != 0) {
        std::fputs("RENDER_JOB rejected: eboot identity mismatch\n", stderr);
        return -1;
    }
    if (const char* start = std::getenv("ISS_RENDER_JOB_CENSUS_START_FRAME"))
        render_job_start_frame = static_cast<std::uint32_t>(std::strtoul(start, nullptr, 10));
    if (!trampolines)
        trampolines = static_cast<unsigned char*>(
            VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE));
    if (!trampolines) return -1;
    render_job_image = image;
    original_render_job = reinterpret_cast<RenderJobFn>(
        Hook(image, 0x198720, reinterpret_cast<std::uintptr_t>(&RenderJob), 4));
    if (!original_render_job) return -1;
    std::fprintf(stderr, "RENDER_JOB installed at eboot+0x198720 start_frame=%u\n",
                 render_job_start_frame);
    return 1;
}
} // namespace iss::native
