// SPDX-License-Identifier: GPL-2.0-or-later
// ISS_HIRES_SLOTS=N (5 to 12; unset or 4: nothing is patched): the city's block manager keeps the
// high-resolution texture pack (art/cache/bNN.hires.xpps) of the N best blocks instead of 4, so the
// buildings around the player stop waiting tens of seconds for a free hires slot.
// Research: docs/popin-hires-20261205.md. Design, addresses and test plan: docs/popin-slots-20261205.md.
// CUSA00004 01.07 eboot only: every function used or patched below is identity-checked (FNV-1a 64 of
// its loaded bytes, as ultrawide.cpp does) before the first write. Any other eboot (First Light
// included) is refused with no writes.
//
// The manager (eboot+0xe13c40) has 4 hires slots of 0x48 bytes at +0x1748/+0x1790/+0x17d8/+0x1820,
// unrolled by hand in 8 functions; its stack list of taken ranks is 4 bytes, so the constant 4 cannot
// simply be raised. The extra slots live here, initialised like the constructor eboot+0xfa480 does,
// and are driven only by the game's own slot functions: 0xfb760 step (state machine), 0xff910
// request, 0xff7a0 activate (fade in), 0xfb980 release (fade out, unload), 0xfd690 unspawn, 0xffac0
// fade task. Slot: +0 state (0 Unloaded 1 Spawning 2 Loaded 3 FadedOut 4 FadingIn 5 FadedIn
// 6 FadingOut 7 Unspawning 8 Unloading), +4 block, +8 package, +0x10 pending request, +0x18 timer.
// Patches:
//   - eboot+0xfd890 (per-frame update): its hires part, 0xfe540-0xfeb22, becomes a call to Select()
//     (the same rule over N slots, at most ISS_HIRES_PER_FRAME new requests per call, default 1).
//     Both entries (0xfe540; 0xfe70f when there is no candidate) call it and resume at 0xfeb23, where
//     the game still submits the fade tasks of its own 4 slots. The rest of the range becomes int3.
//   - eboot+0xfd270, 0xfd370, 0xfd4e0 (map change steps, called only from 0xfcc90): replaced by C++
//     copies of the same code (verified instruction by instruction) that walk all N slots.
//   - the calls to 0xfaf40 (unload everything, at 0xfadbc) and 0xfbc10 (load-screen flush, at
//     0x50568e) go to wrappers: the original function, then the extra slots drained the same way.
// The extra packs are allocated in the game's GPU heap (eboot+0xe0cb30, the direct memory left after
// the game's fixed pools): ISS_HIRES_EXTRA_MB tells src/memory.c to grow it by 64 MiB per extra slot.
#include "hires_slots.h"
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iterator>

#ifndef ISS_SYSV
#define ISS_SYSV __attribute__((sysv_abi))
#endif

namespace {
using Byte = unsigned char;

struct Region {
    std::uint64_t at, size, hash;
};
// Whole functions, FNV-1a 64 of the loaded bytes (read from the 01.07 eboot in IDA, 2026-12-05).
constexpr Region kFunctions[] = {
    {0xfd890, 0x140c, 0x6a5c3ae4b30309a6ULL},  // per-frame update (hires part replaced)
    {0xfaf40, 0x179, 0x44199ce003364e01ULL},   // unload everything (wrapped)
    {0xfbc10, 0x2d8, 0xdd1bf217b519497fULL},   // load-screen flush (wrapped)
    {0xfd270, 0xfb, 0x9c30ba6c9bf6ba95ULL},    // map change: wait for requests (replaced)
    {0xfd370, 0x16f, 0x0d9c5e9c642c4773ULL},   // map change: unspawn (replaced)
    {0xfd4e0, 0x154, 0xca4e42a566675e1cULL},   // map change: unload (replaced)
    {0xfb760, 0x219, 0xba6c4645c929022aULL},   // slot step
    {0xfb980, 0x273, 0x7de4dccaa4962c53ULL},   // slot release
    {0xff7a0, 0x167, 0xfd2874552c3ac2beULL},   // slot activate
    {0xff910, 0x17e, 0xaea5353e4f355660ULL},   // slot request ("%s.hires.xpp", category 13)
    {0xfd690, 0x104, 0xca5b09cc61e56cbbULL},   // slot unspawn
    {0xffac0, 0x5, 0x0a97e4ec98496a1fULL},     // fade task (jump to 0xffad0)
    {0xffad0, 0x300, 0x4a4c1d7fff9667dbULL},   // fade task body
    {0xf9c50, 0x2e7, 0xbb32058aab95dd20ULL},   // normal block slot kick
    {0xfd7a0, 0xec, 0x5a31b48f9f682ac0ULL},    // map change request done
    {0x306030, 0x13d, 0x64e9d9cf06235edcULL},  // file queue pump
    {0x243c50, 0x11a, 0x4bb9aed4ba8deaccULL},  // job group wait
    {0xfa480, 0x4b8, 0x7a1d4da62a5bfdb5ULL},   // manager constructor (slot layout)
    {0xfcc90, 0x11e, 0xff2df4d1be94fe88ULL},   // only caller of 0xfd270/0xfd370/0xfd4e0
    {0xfad90, 0x4a, 0x8946d39d51501589ULL},    // only caller of 0xfaf40
    {0x5054b0, 0x782, 0x30a8bc4edfd28a42ULL},  // only caller of 0xfbc10
};
struct Bytes {
    std::uint64_t at;
    std::size_t size;
    const Byte* bytes;
};
// The patched sites (inside the functions above, compared again byte by byte).
constexpr Byte kAtSelect[] = {0xc7, 0x45, 0x88, 0x00, 0x00, 0x00, 0x00};      // mov dword [rbp-0x78],0
constexpr Byte kAtSelectNone[] = {0x48, 0x8d, 0xbd, 0x00, 0xff, 0xff, 0xff};  // lea rdi,[rbp-0x100]
constexpr Byte kAtResume[] = {0x48, 0x8b, 0x9d, 0x48, 0xfd, 0xff, 0xff};      // mov rbx,[rbp-0x2b8]
constexpr Byte kAtCallUnload[] = {0xe8, 0x7f, 0x01, 0x00, 0x00};              // call 0xfaf40
constexpr Byte kAtCallFlush[] = {0xe8, 0x7d, 0x65, 0xbf, 0xff};               // call 0xfbc10
constexpr Byte kPrologue[] = {0x55, 0x48, 0x89, 0xe5, 0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54};

constexpr std::uint64_t kManager = 0xe13c40, kClock = 0xe162b4, kFileQueue = 0x1d2cfd0, kJobs = 0x1d1bfe0;
constexpr std::uint64_t kGpuHeapStart = 0xe0cbb8, kGpuHeapEnd = 0xe0cbc0;  // heap 1 (eboot+0xe0cb30)
constexpr std::uint64_t kSelect = 0xfe540, kSelectNone = 0xfe70f, kResume = 0xfeb23;
constexpr std::uint64_t kCommon = 0xfe580, kThunkUnload = 0xfe5d0, kThunkFlush = 0xfe5e0;
constexpr std::uint64_t kCallUnload = 0xfadbc, kCallFlush = 0x50568e;
constexpr std::uint64_t kWaitRequests = 0xfd270, kUnspawn = 0xfd370, kUnload = 0xfd4e0;
constexpr std::size_t kHiresOffset = 0x1748, kSlotBytes = 0x48, kNormalOffset = 0x14a0, kNormalBytes = 0x28;
constexpr std::size_t kJobGroup = 0x1ab8, kRecordBytes = 64;
constexpr int kNormalCount = 17, kGameSlots = 4, kMaxSlots = 12, kMaxCandidates = 17;
constexpr int kExtraMegabytesPerSlot = 64;
constexpr std::uint64_t kCooldownMs = 10000, kSummaryMs = 10000;

using SlotFn = void(ISS_SYSV*)(Byte*);
using SlotArgFn = void(ISS_SYSV*)(Byte*, int);
using QueueFn = void(ISS_SYSV*)(Byte*);
using JobWaitFn = void(ISS_SYSV*)(Byte*, Byte*);
using FlushFn = void(ISS_SYSV*)(Byte*, unsigned);

struct Game {
    Byte* image;
    Byte* manager;
    SlotFn step, activate, unspawn, fade, kick_normal, done, unload_all;
    SlotArgFn release, request;
    QueueFn pump;
    JobWaitFn job_wait;
    FlushFn flush;
};
Game game{};

alignas(16) Byte extra_slots[kMaxSlots - kGameSlots][kSlotBytes];
Byte* slots[kMaxSlots];
int slot_count = kGameSlots, per_frame = 1;

// What this file asked of each slot, to tell a failed load (the slot falls back to Unloaded without
// ever holding a loaded pack: the GPU heap was full) from a release.
struct Track {
    int block;
    bool loaded, released;
};
Track track[kMaxSlots];
struct Cooldown {
    int block;
    std::uint64_t until;
};
Cooldown cooldowns[32];
std::uint64_t next_summary;
unsigned long long requests, deferred, releases, failures;
bool warned_manager;

std::uint32_t U32(const Byte* p) { std::uint32_t v; std::memcpy(&v, p, 4); return v; }
std::int32_t I32(const Byte* p) { std::int32_t v; std::memcpy(&v, p, 4); return v; }
std::uint64_t U64(const Byte* p) { std::uint64_t v; std::memcpy(&v, p, 8); return v; }
Byte* Ptr(const Byte* p) { return reinterpret_cast<Byte*>(static_cast<std::uintptr_t>(U64(p))); }
void Put32(Byte* p, std::uint32_t v) { std::memcpy(p, &v, 4); }
int State(const Byte* slot) { return I32(slot); }
// A package's block: resource +0xc0 holds the block index in its low 16 bits when bits 16-17 are 01.
int SlotBlock(const Byte* slot) {
    const Byte* resource = Ptr(slot + 8);
    if (!resource) return -1;
    const std::uint32_t value = U32(resource + 0xc0);
    return (value & 0x30000) == 0x10000 ? int(value & 0xffff) : -1;
}
Byte* Normal(Byte* manager, int i) { return manager + kNormalOffset + std::size_t(i) * kNormalBytes; }
int Tick() { return I32(game.image + kClock); }
unsigned long long Now() { return static_cast<unsigned long long>(GetTickCount64()); }

bool CoolingDown(int block, std::uint64_t now) {
    for (const Cooldown& c : cooldowns)
        if (c.block == block && c.until > now) return true;
    return false;
}
void AddCooldown(int block, std::uint64_t until) {
    Cooldown* entry = &cooldowns[0];
    for (Cooldown& c : cooldowns) {
        if (c.block == block) { entry = &c; break; }
        if (c.until < entry->until) entry = &c;
    }
    entry->block = block;
    entry->until = until;
}

// 2D distance from the focus to the block record's position, computed like eboot+0xfe5e2 (rsqrt
// and one Newton step; 0 below FLT_MIN), so the order of candidates is the game's.
float Distance(const Byte* record, __m128 focus) {
    const __m128 d = _mm_sub_ps(focus, _mm_loadu_ps(reinterpret_cast<const float*>(record)));
    const __m128 square = _mm_mul_ps(d, d);
    const __m128 x = _mm_add_ss(square, _mm_shuffle_ps(square, square, 0x55));
    const __m128 r = _mm_rsqrt_ss(x);
    const __m128 half = _mm_mul_ss(r, _mm_set_ss(0.5f));
    const __m128 error = _mm_add_ss(_mm_mul_ss(_mm_mul_ss(r, r), x), _mm_set_ss(-1.0f));
    const __m128 root = _mm_mul_ss(_mm_sub_ss(r, _mm_mul_ss(half, error)), x);
    return _mm_cvtss_f32(x) >= 1.17549435e-38f ? _mm_cvtss_f32(root) : 0.0f;
}

void Observe(int s, std::uint64_t now) {
    Track& t = track[s];
    const int state = State(slots[s]);
    if (state >= 2 && state <= 6) t.loaded = true;
    if (state != 0 || t.block < 0) return;
    if (!t.loaded && !t.released) {
        ++failures;
        AddCooldown(t.block, now + kCooldownMs);
        std::fprintf(stderr, "HIRES_SLOTS load_failed t=%llu slot=%d block=%d: back to Unloaded without loading "
                     "(GPU heap full?), retry in %llus\n",
                     Now(), s, t.block, static_cast<unsigned long long>(kCooldownMs / 1000));
    }
    t = Track{-1, false, false};
}
void ResetTracking() {
    for (Track& t : track) t = Track{-1, false, false};
}

void Summary(std::uint64_t now) {
    if (now < next_summary) return;
    next_summary = now + kSummaryMs;
    char text[512];
    text[0] = 0;
    std::size_t used = 0;
    int resident = 0, busy = 0;
    for (int s = 0; s < slot_count; ++s) {
        const int state = State(slots[s]);
        if (state >= 2 && state <= 6) ++resident;
        else if (state != 0) ++busy;
        const int n = std::snprintf(text + used, sizeof(text) - used, " %d:%d:%d", s, state, SlotBlock(slots[s]));
        if (n < 0 || std::size_t(n) >= sizeof(text) - used) break;
        used += std::size_t(n);
    }
    const std::uint64_t heap = U64(game.image + kGpuHeapEnd) - U64(game.image + kGpuHeapStart);
    std::fprintf(stderr, "HIRES_SLOTS summary t=%llu slots=%d resident=%d busy=%d requests=%llu deferred=%llu "
                 "releases=%llu failures=%llu gpu_heap=%lluMB slot:state:block%s\n",
                 Now(), slot_count, resident, busy, requests, deferred, releases, failures,
                 static_cast<unsigned long long>(heap >> 20), text);
}

// eboot+0xfe540-0xfeb22 for N slots. selected: the normal blocks chosen this frame (count <= 17);
// focus: the point the distances are measured from.
void ISS_SYSV Select(Byte* manager, const std::int32_t* selected, std::int64_t count, const float* focus_ptr) {
    if (manager != game.manager && !warned_manager) {
        warned_manager = true;
        std::fprintf(stderr, "HIRES_SLOTS warning: manager %p is not eboot+0xe13c40\n", static_cast<void*>(manager));
    }
    const std::uint64_t now = GetTickCount64();
    // No fade task of the last frame may run while the extra slots fade below (the group has 4 tasks).
    if (slot_count > kGameSlots) game.job_wait(game.image + kJobs, manager + kJobGroup);
    const Byte* records = Ptr(Ptr(manager + 0x30) + 0x2c8);
    const __m128 focus = _mm_loadu_ps(focus_ptr);

    // Candidates: chosen normal blocks whose record byte +0x20 is 0. Score: distance, +100000 when
    // byte +0x1e is 0, +2000 when no slot holds the block in a state other than Unloaded/Unloading.
    struct Candidate {
        float score;
        int block;
    };
    Candidate candidates[kMaxCandidates];
    int candidate_count = 0;
    const int listed = int(std::clamp<std::int64_t>(count, 0, kMaxCandidates));
    for (int i = 0; i < listed; ++i) {
        const int block = selected[i];
        if (block < 0 || CoolingDown(block, now)) continue;
        const Byte* record = records + std::size_t(block) * kRecordBytes;
        if (record[0x20]) continue;
        float score = Distance(record, focus);
        if (!record[0x1e]) score += 100000.0f;
        const Byte* holder = nullptr;
        for (int s = 0; s < slot_count && !holder; ++s)
            if (SlotBlock(slots[s]) == block) holder = slots[s];
        if (!holder || (State(holder) | 8) == 8) score += 2000.0f;
        candidates[candidate_count++] = Candidate{score, block};
    }
    std::stable_sort(candidates, candidates + candidate_count,
                     [](const Candidate& a, const Candidate& b) { return a.score < b.score; });

    // Each slot: step it, then its rank (its block's place among the candidates, or past the end).
    struct Entry {
        int rank, index;
    };
    Entry entries[kMaxSlots];
    for (int s = 0; s < slot_count; ++s) {
        game.step(slots[s]);
        Observe(s, now);
        const int block = SlotBlock(slots[s]);
        int rank = 0;
        while (rank < candidate_count && candidates[rank].block != block) ++rank;
        entries[s] = Entry{rank, s};
    }
    // eboot+0xf75b0: busy slots first, then by rank, then in slot order.
    std::sort(entries, entries + slot_count, [](const Entry& a, const Entry& b) {
        const bool a_empty = State(slots[a.index]) == 0, b_empty = State(slots[b.index]) == 0;
        if (a_empty != b_empty) return !a_empty;
        if (a.rank != b.rank) return a.rank < b.rank;
        return a.index < b.index;
    });
    const int take = std::min(slot_count, candidate_count);
    bool assigned[kMaxSlots] = {};
    // Slots already holding one of the best `take` blocks: keep and fade in.
    for (int j = 0; j < slot_count; ++j) {
        if (entries[j].rank >= take) break;
        game.activate(slots[entries[j].index]);
        assigned[entries[j].rank] = true;
    }
    // Unloaded slots take the best blocks still without a slot. Past the per-call budget the block
    // stays reserved for that slot (next call), so no loaded slot is released for it meanwhile.
    int next = 0, budget = per_frame > 0 ? per_frame : kMaxSlots;
    for (int j = slot_count - 1; j >= 0; --j) {
        Byte* slot = slots[entries[j].index];
        if (State(slot) != 0) continue;
        if (next >= take) break;
        while (next < take && assigned[next]) ++next;
        if (next >= take) break;
        assigned[next] = true;
        if (budget > 0) {
            --budget;
            const int block = candidates[next].block;
            const Byte* record = records + std::size_t(block) * kRecordBytes;
            const char* name = reinterpret_cast<const char*>(Ptr(record + 0x30));
            game.request(slot, block);
            track[entries[j].index] = Track{block, false, false};
            ++requests;
            std::fprintf(stderr, "HIRES_SLOTS request t=%llu tick=%d slot=%d block=%d name=%.48s rank=%d of %d score=%.0f\n",
                         Now(), Tick(), entries[j].index, block, name ? name : "?", next, candidate_count,
                         double(candidates[next].score));
        } else {
            ++deferred;
        }
        entries[j].rank = next;
    }
    // Then, for each best block still without a slot, the worst slot outside the best `take` is
    // released (fade out, then unload); the next call gives it the block.
    for (int j = slot_count - 1; j >= 0; --j) {
        if (entries[j].rank < take) continue;
        if (next >= take) break;
        while (next < take && assigned[next]) ++next;
        if (next >= take) break;
        assigned[next] = true;
        const int s = entries[j].index;
        const int before = State(slots[s]), block = SlotBlock(slots[s]);
        game.release(slots[s], 0);
        track[s].released = true;
        if (State(slots[s]) != before) {
            ++releases;
            std::fprintf(stderr, "HIRES_SLOTS release t=%llu tick=%d slot=%d block=%d state=%d->%d for block=%d\n",
                         Now(), Tick(), s, block, before, State(slots[s]), candidates[next].block);
        }
    }
    // The game's job group fades its 4 slots (resumed at 0xfeb23); the extra slots fade here.
    for (int s = kGameSlots; s < slot_count; ++s) game.fade(slots[s]);
    Summary(now);
}

// eboot+0xfd270 for N slots: done when no normal slot is spawning (+0x18 == 1) and no hires slot
// has a pending request (+0x10); then the request (+0x40 kind 3/4) moves to step 5/6 (+0x44).
void ISS_SYSV WaitRequests(Byte* manager, Byte* request) {
    bool idle = true;
    for (int i = 0; i < kNormalCount; ++i)
        if (U32(Normal(manager, i) + 0x18) == 1) { idle = false; break; }
    bool pending = false;
    for (int s = 0; s < slot_count; ++s) {
        game.step(slots[s]);
        if (U64(slots[s] + 0x10)) pending = true;
    }
    if (!idle || pending) return;
    const std::uint32_t kind = U32(request + 0x40), stage = U32(request + 0x44);
    if (kind == 4) {
        if (stage != 6) Put32(request + 0x44, 6);
    } else if (kind == 3 && stage != 5) {
        Put32(request + 0x44, 5);
    }
}

// eboot+0xfd370 for N slots. Normal slot (0x28 bytes): +0x10 package, +0x18 state, +0x1c wanted,
// +0x20 block (-1 free). Loaded normal blocks go to wanted state 2; hires slots are unspawned.
void ISS_SYSV Unspawn(Byte* manager, Byte* request) {
    bool done = true;
    for (int i = 0; i < kNormalCount; ++i) {
        Byte* normal = Normal(manager, i);
        if (I32(normal + 0x20) == -1) continue;
        if (I32(Ptr(normal + 0x10) + 0x88) < 3) continue;
        if (U32(normal + 0x1c) != 2) {
            Put32(normal + 0x1c, 2);
            game.kick_normal(normal);
        }
        if (U32(normal + 0x18) != U32(normal + 0x1c)) done = false;
    }
    for (int s = 0; s < slot_count; ++s) {
        game.step(slots[s]);
        if ((State(slots[s]) | 2) != 2) {
            track[s].released = true;
            game.unspawn(slots[s]);
            done = false;
        }
    }
    if (done && U32(request + 0x44) != 2) {
        Put32(request + 0x44, 2);
        game.done(request);
    }
}

// eboot+0xfd4e0 for N slots: normal blocks to wanted state 0, hires slots released at once.
void ISS_SYSV Unload(Byte* manager, Byte* request) {
    bool done = true;
    for (int i = 0; i < kNormalCount; ++i) {
        Byte* normal = Normal(manager, i);
        if (I32(normal + 0x20) == -1) continue;
        if (U32(normal + 0x1c) != 0) {
            Put32(normal + 0x1c, 0);
            game.kick_normal(normal);
        }
        if (U32(normal + 0x18) != U32(normal + 0x1c)) done = false;
    }
    for (int s = 0; s < slot_count; ++s) {
        game.step(slots[s]);
        if (State(slots[s])) {
            track[s].released = true;
            game.release(slots[s], 1);
            done = false;
        }
    }
    if (done && U32(request + 0x44) != 2) {
        Put32(request + 0x44, 2);
        game.done(request);
    }
}

// The extra slots' part of eboot+0xfbc10: wait until none has a pending request.
void WaitExtras() {
    for (;;) {
        bool pending = false;
        for (int s = kGameSlots; s < slot_count; ++s) {
            game.step(slots[s]);
            if (U64(slots[s] + 0x10)) pending = true;
        }
        if (!pending) return;
        game.pump(game.image + kFileQueue);
    }
}
// The extra slots' part of eboot+0xfaf40 / 0xfbc10: release at once until all are Unloaded.
void UnloadExtras() {
    for (;;) {
        bool busy = false;
        for (int s = kGameSlots; s < slot_count; ++s) {
            game.step(slots[s]);
            if (State(slots[s])) {
                game.release(slots[s], 1);
                busy = true;
            }
        }
        if (!busy) return;
        game.pump(game.image + kFileQueue);
    }
}
void ISS_SYSV UnloadAll(Byte* manager) {
    game.unload_all(manager);
    UnloadExtras();
    ResetTracking();
}
void ISS_SYSV Flush(Byte* manager, unsigned full) {
    game.flush(manager, full);
    WaitExtras();
    if (full & 0xff) {
        UnloadExtras();
        ResetTracking();
    }
}

std::uint64_t Hash(const Byte* p, std::size_t size) {
    std::uint64_t h = 14695981039346656037ULL;
    while (size--) h = (h ^ *p++) * 1099511628211ULL;
    return h;
}
bool Write(Byte* image, std::uint64_t at, const void* bytes, std::size_t size) {
    DWORD old, ignored;
    if (!VirtualProtect(image + at, size, PAGE_EXECUTE_READWRITE, &old)) return false;
    std::memcpy(image + at, bytes, size);
    return VirtualProtect(image + at, size, old, &ignored) && FlushInstructionCache(GetCurrentProcess(), image + at, size);
}

// Machine code written into the dead hires part of eboot+0xfd890 (offsets are eboot offsets).
class Code {
public:
    Code(Byte* buffer, std::uint64_t origin) : buffer_(buffer), origin_(origin) {}
    void Seek(std::uint64_t at) { at_ = std::size_t(at - origin_); }
    void Put(std::initializer_list<Byte> bytes) {
        for (const Byte b : bytes) buffer_[at_++] = b;
    }
    void Dword(std::uint32_t v) { std::memcpy(buffer_ + at_, &v, 4); at_ += 4; }
    void Qword(std::uint64_t v) { std::memcpy(buffer_ + at_, &v, 8); at_ += 8; }
    void JumpTo(std::uint64_t target) {
        Put({0xe9});
        Dword(std::uint32_t(std::int32_t(std::int64_t(target) - std::int64_t(origin_ + at_ + 4))));
    }
    std::uint64_t Here() const { return origin_ + at_; }

private:
    Byte* buffer_;
    std::uint64_t origin_;
    std::size_t at_ = 0;
};
// movabs rax, target; jmp rax (12 bytes).
void AbsoluteJump(Byte* out, const void* target) {
    const auto address = reinterpret_cast<std::uintptr_t>(target);
    out[0] = 0x48;
    out[1] = 0xb8;
    std::memcpy(out + 2, &address, 8);
    out[10] = 0xff;
    out[11] = 0xe0;
}
bool CallTo(Byte* image, std::uint64_t site, std::uint64_t target) {
    Byte call[5] = {0xe8};
    const std::int32_t relative = std::int32_t(std::int64_t(target) - std::int64_t(site + 5));
    std::memcpy(call + 1, &relative, 4);
    return Write(image, site, call, sizeof(call));
}
int Option(const char* name, int fallback, int low, int high) {
    const char* text = std::getenv(name);
    if (!text || !*text) return fallback;
    char* end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end || value < low || value > high) return -1;
    return int(value);
}
} // namespace

namespace iss::native {
int InstallHiresSlots(unsigned char* image, std::uint64_t size) {
    // Default 8 since 2026-12-05 (A/B hs4/hs8: hires packs of the 8 nearest blocks resident, waits of
    // 12-95 s down to under 1 s for the first 8 blocks, no FPS change, +256 MB of direct memory).
    // ISS_HIRES_SLOTS=4 keeps the game's own 4 (nothing patched).
    const char* set = std::getenv("ISS_HIRES_SLOTS");
    const char* option = set && *set ? set : "8";
    const int count = Option("ISS_HIRES_SLOTS", 8, kGameSlots, kMaxSlots);
    if (count < 0) {
        std::fprintf(stderr, "HIRES_SLOTS rejected: ISS_HIRES_SLOTS=%s (4 to 12); the game is not patched\n", option);
        return 0;
    }
    // ISS_HIRES_SLOTS_FORCE=1 with 4 slots: the C++ selection with the game's 4 slots (comparison run).
    const char* force = std::getenv("ISS_HIRES_SLOTS_FORCE");
    if (count == kGameSlots && !(force && force[0] == '1')) return 0;
    const int budget = Option("ISS_HIRES_PER_FRAME", 1, 0, kMaxSlots);
    if (budget < 0) {
        std::fputs("HIRES_SLOTS rejected: ISS_HIRES_PER_FRAME must be 0 (no limit) to 12; the game is not patched\n", stderr);
        return 0;
    }
    for (const Region& r : kFunctions) {
        const std::uint64_t got = size > r.at + r.size ? Hash(image + r.at, r.size) : 0;
        if (got != r.hash) {
            std::fprintf(stderr, "HIRES_SLOTS rejected: eboot+0x%llx differs (hash 0x%016llx, expected 0x%016llx); "
                         "CUSA00004 01.07 only, the game is not patched\n",
                         static_cast<unsigned long long>(r.at), static_cast<unsigned long long>(got),
                         static_cast<unsigned long long>(r.hash));
            return 0;
        }
    }
    const Bytes sites[] = {{kSelect, sizeof(kAtSelect), kAtSelect},
                           {kSelectNone, sizeof(kAtSelectNone), kAtSelectNone},
                           {kResume, sizeof(kAtResume), kAtResume},
                           {kCallUnload, sizeof(kAtCallUnload), kAtCallUnload},
                           {kCallFlush, sizeof(kAtCallFlush), kAtCallFlush},
                           {kWaitRequests, sizeof(kPrologue), kPrologue},
                           {kUnspawn, sizeof(kPrologue), kPrologue},
                           {kUnload, sizeof(kPrologue), kPrologue}};
    for (const Bytes& site : sites) {
        if (std::memcmp(image + site.at, site.bytes, site.size) != 0) {
            std::fprintf(stderr, "HIRES_SLOTS rejected: eboot+0x%llx differs; the game is not patched\n",
                         static_cast<unsigned long long>(site.at));
            return 0;
        }
    }

    game.image = image;
    game.manager = image + kManager;
    game.step = reinterpret_cast<SlotFn>(image + 0xfb760);
    game.activate = reinterpret_cast<SlotFn>(image + 0xff7a0);
    game.unspawn = reinterpret_cast<SlotFn>(image + 0xfd690);
    game.fade = reinterpret_cast<SlotFn>(image + 0xffac0);
    game.kick_normal = reinterpret_cast<SlotFn>(image + 0xf9c50);
    game.done = reinterpret_cast<SlotFn>(image + 0xfd7a0);
    game.unload_all = reinterpret_cast<SlotFn>(image + 0xfaf40);
    game.release = reinterpret_cast<SlotArgFn>(image + 0xfb980);
    game.request = reinterpret_cast<SlotArgFn>(image + 0xff910);
    game.pump = reinterpret_cast<QueueFn>(image + 0x306030);
    game.job_wait = reinterpret_cast<JobWaitFn>(image + 0x243c50);
    game.flush = reinterpret_cast<FlushFn>(image + 0xfbc10);
    slot_count = count;
    per_frame = budget;
    for (int s = 0; s < kMaxSlots; ++s) {
        if (s < kGameSlots) {
            slots[s] = game.manager + kHiresOffset + std::size_t(s) * kSlotBytes;
            continue;
        }
        // As the constructor (eboot+0xfa663): Unloaded, block -1, timer -14400, fade 256, task list.
        Byte* slot = extra_slots[s - kGameSlots];
        std::memset(slot, 0, kSlotBytes);
        Put32(slot + 0x04, 0xffffffffu);
        Put32(slot + 0x18, 0xffffc7c0u);
        Put32(slot + 0x28, 0x100);
        Put32(slot + 0x3c, 0x24);
        slots[s] = slot;
    }
    ResetTracking();

    // The hires part of eboot+0xfd890 (0xfe540-0xfeb22): int3, then
    //   0xfe540: rdi=manager (r13), rsi=&chosen blocks [rbp-0x150], rdx=count [rbp-0x278],
    //            rcx=&focus [rbp-0x2b0]; jmp common
    //   0xfe70f: the same with count 0 (no chosen block; [rbp-0x278] is not set on that path)
    //   common:  call Select; r15, [rbp-0x290], [rbp-0x298], [rbp-0x2b0] = the game's 4 slots (as
    //            the original leaves them for its fade tasks); jmp 0xfeb23
    //   thunks:  movabs rax, wrapper; jmp rax (targets of the two patched calls)
    Byte region[kResume - kSelect];
    std::memset(region, 0xcc, sizeof(region));
    Code code(region, kSelect);
    code.Seek(kSelect);
    code.Put({0x4c, 0x89, 0xef});                          // mov rdi, r13
    code.Put({0x48, 0x8d, 0xb5, 0xb0, 0xfe, 0xff, 0xff});  // lea rsi, [rbp-0x150]
    code.Put({0x48, 0x8b, 0x95, 0x88, 0xfd, 0xff, 0xff});  // mov rdx, [rbp-0x278]
    code.Put({0x48, 0x8d, 0x8d, 0x50, 0xfd, 0xff, 0xff});  // lea rcx, [rbp-0x2b0]
    code.JumpTo(kCommon);
    const bool fits_entry = code.Here() <= kCommon;
    code.Seek(kCommon);
    code.Put({0x48, 0xb8});                                // movabs rax, Select
    code.Qword(reinterpret_cast<std::uintptr_t>(&Select));
    code.Put({0xff, 0xd0});                                // call rax
    code.Put({0x4d, 0x8d, 0xbd, 0x48, 0x17, 0x00, 0x00});  // lea r15, [r13+0x1748]
    code.Put({0x49, 0x8d, 0x85, 0x90, 0x17, 0x00, 0x00});  // lea rax, [r13+0x1790]
    code.Put({0x48, 0x89, 0x85, 0x70, 0xfd, 0xff, 0xff});  // mov [rbp-0x290], rax
    code.Put({0x49, 0x8d, 0x85, 0xd8, 0x17, 0x00, 0x00});  // lea rax, [r13+0x17d8]
    code.Put({0x48, 0x89, 0x85, 0x68, 0xfd, 0xff, 0xff});  // mov [rbp-0x298], rax
    code.Put({0x49, 0x8d, 0x85, 0x20, 0x18, 0x00, 0x00});  // lea rax, [r13+0x1820]
    code.Put({0x48, 0x89, 0x85, 0x50, 0xfd, 0xff, 0xff});  // mov [rbp-0x2b0], rax
    code.JumpTo(kResume);
    const bool fits_common = code.Here() <= kThunkUnload;
    AbsoluteJump(region + (kThunkUnload - kSelect), reinterpret_cast<const void*>(&UnloadAll));
    AbsoluteJump(region + (kThunkFlush - kSelect), reinterpret_cast<const void*>(&Flush));
    code.Seek(kSelectNone);
    code.Put({0x4c, 0x89, 0xef});                          // mov rdi, r13
    code.Put({0x48, 0x8d, 0xb5, 0xb0, 0xfe, 0xff, 0xff});  // lea rsi, [rbp-0x150]
    code.Put({0x31, 0xd2});                                // xor edx, edx
    code.Put({0x48, 0x8d, 0x8d, 0x50, 0xfd, 0xff, 0xff});  // lea rcx, [rbp-0x2b0]
    code.JumpTo(kCommon);
    if (!fits_entry || !fits_common || code.Here() > kResume) {
        std::fputs("HIRES_SLOTS rejected: internal layout error; the game is not patched\n", stderr);
        return 0;
    }
    Byte jump_wait[12], jump_unspawn[12], jump_unload[12];
    AbsoluteJump(jump_wait, reinterpret_cast<const void*>(&WaitRequests));
    AbsoluteJump(jump_unspawn, reinterpret_cast<const void*>(&Unspawn));
    AbsoluteJump(jump_unload, reinterpret_cast<const void*>(&Unload));

    const bool ok = Write(image, kSelect, region, sizeof(region)) &&
                    Write(image, kWaitRequests, jump_wait, sizeof(jump_wait)) &&
                    Write(image, kUnspawn, jump_unspawn, sizeof(jump_unspawn)) &&
                    Write(image, kUnload, jump_unload, sizeof(jump_unload)) &&
                    CallTo(image, kCallUnload, kThunkUnload) && CallTo(image, kCallFlush, kThunkFlush);
    if (!ok) {
        std::fputs("HIRES_SLOTS failed: could not write the game code\n", stderr);
        return -1;
    }
    // The GPU heap grows with the direct memory (src/memory.c reads ISS_HIRES_EXTRA_MB when
    // ISS_DIRECT_MEMORY_MB is not set; the game sizes its heaps later, at its first allocation).
    int extra_mb = 0;
    if (count > kGameSlots) {
        if (std::getenv("ISS_DIRECT_MEMORY_MB")) {
            std::fprintf(stderr, "HIRES_SLOTS note: ISS_DIRECT_MEMORY_MB is set, so it is used as is; "
                         "%d extra slots want about %d MB more than without them\n",
                         count - kGameSlots, (count - kGameSlots) * kExtraMegabytesPerSlot);
        } else {
            extra_mb = (count - kGameSlots) * kExtraMegabytesPerSlot;
            char value[16];
            std::snprintf(value, sizeof(value), "%d", extra_mb);
            _putenv_s("ISS_HIRES_EXTRA_MB", value);
        }
    }
    std::fprintf(stderr, "HIRES_SLOTS installed: slots=%d per_frame=%d extra_direct_memory=%dMB (eboot+0xfe540/0xfe70f "
                 "-> Select -> 0xfeb23; 0xfd270/0xfd370/0xfd4e0 replaced; calls 0xfadbc/0x50568e wrapped)\n",
                 count, budget, extra_mb);
    return 1;
}
} // namespace iss::native
