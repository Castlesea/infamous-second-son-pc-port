// SPDX-License-Identifier: GPL-2.0-or-later
// "Black city" (our issue #76): ported from HayatoG/iss_pc 98f295b3 (port/src/probe.c
// install_iss_install_gate, port/src/iss_tod_watch.h), whose layout comes from Liondarkz/issn_pc 0.3.7.
// Included once, from hooks.cpp (no build script change).
//
// Cause (their analysis, inFAMOUS Second Son 1.07): every world section of a time of day waits for its
// install package. On a PS4 the Blu-ray install finishes and "install_i2" loads; on PC it never loads,
// although PlayGo says every chunk is local (our services.c pg_locus answers 3). Saves that want the
// "dismal" time of day then never get its section and the city stays black.
//
// ISS_INSTALL_GATE_FIX (default: off in our port until tested):
//   "wanted": the code is NOT patched; a thread checks once a second the section of the time of day the
//             game WANTS and, when it is installed (locus 3) but still waits for its package, clears that
//             one wait (their default since 2026-12-02);
//   "all":    their older global patch, "xor eax,eax" at eboot 0x3c3bf5: no section ever waits. In their
//             builds it kept the intro hatch closed; for comparison only;
//   unset/other: nothing.
// ISS_TOD_WATCH=1: the watcher's log lines (TOD_WATCH ...), with or without the fix.
// Only for the Second Son 1.07 eboot: the 37 code bytes at 0x3c3bf0 must match (First Light and any
// other build are refused with no writes). Verified in IDA on our eboot (2026-12-05): the 37 bytes
// match; +5 is "sar ax,8; cwde", then "mov [rbx+0x3c],eax" and "setne [rbx+0x46]" store the wait.
#pragma once
#include <windows.h>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace iss::native::tod_gate {

inline unsigned char* image_base;
inline bool wanted_mode;

inline bool Read(std::uint64_t address, void* out, std::size_t size) {
    SIZE_T got = 0;
    if (address < 0x10000 || address >= (1ull << 47)) return false;
    return ReadProcessMemory(GetCurrentProcess(), reinterpret_cast<LPCVOID>(static_cast<std::uintptr_t>(address)), out,
                             size, &got) &&
           got == size;
}
inline std::uint64_t U64(std::uint64_t a) { std::uint64_t v = 0; return Read(a, &v, 8) ? v : 0; }
inline std::uint32_t U32(std::uint64_t a) { std::uint32_t v = 0; return Read(a, &v, 4) ? v : 0; }
inline std::uint64_t Image() { return reinterpret_cast<std::uintptr_t>(image_base); }
inline void Text(std::uint64_t p, char* out, std::size_t size) {
    out[0] = 0;
    if (!p) return;
    std::size_t i = 0;
    for (; i + 1 < size; ++i) {
        char c;
        if (!Read(p + i, &c, 1) || !c) break;
        out[i] = (c >= 0x20 && c < 0x7f) ? c : '?';
    }
    out[i] = 0;
}
// Time-of-day table entry name: object+0x28 -> +0x58.
inline void Name(std::uint64_t obj, char* out, std::size_t size) {
    out[0] = 0;
    const std::uint64_t data = U64(obj + 0x28);
    if (data) Text(U64(data + 0x58), out, size);
}
inline std::uint64_t NameHash(const char* s) {
    std::uint64_t h = 0;
    for (const char* c = s; *c; ++c) h = h * 101 + static_cast<std::uint64_t>(std::tolower(static_cast<unsigned char>(*c)));
    return h;
}
// The section "<world>_x_<tod>": its index, object and flags (object+0x44: locus, ?, waits, package loaded).
inline bool Section(const char* tod, char* section, std::size_t size, int* index, std::uint64_t* object,
                    std::uint8_t flags[4]) {
    char world[64];
    Text(U64(Image() + 0x7f111e0 + 0x1c0a0) + 2, world, sizeof(world));
    std::snprintf(section, size, "%s_x_%s", world, tod);
    const std::uint64_t h = NameHash(section);
    const std::uint64_t table = Image() + 0x7d37610;
    std::uint64_t node = U64(table + 0x198 + 8ull * (static_cast<std::uint32_t>(h ^ (h >> 32)) % 997u));
    for (int g = 0; node && g < 256 && U64(node + 8) != h; ++g) node = U64(node);
    if (!node || U64(node + 8) != h) return false;
    std::int16_t raw = 0;
    Read(node + 0x10, &raw, 2);
    *index = raw >> 8;
    const std::uint32_t count = U32(table + 0xd0);
    const std::uint64_t array = U64(table + 0xc8);
    *object = (array && static_cast<std::uint32_t>(*index) < count) ? U64(array + 8ull * static_cast<std::uint32_t>(*index)) : 0;
    std::memset(flags, 0, 4);
    if (*object) Read(*object + 0x44, flags, 4);
    return true;
}
// A package's status in the game's package manager (image+0x7F77A80); 0x7fff = no entry.
inline int Package(const char* name) {
    const std::uint64_t h = NameHash(name);
    const std::uint64_t mgr = Image() + 0x7F77A80;
    const std::uint32_t count = U32(mgr + 0x20);
    const std::uint64_t buckets = U64(mgr + 0x28);
    if (!count || !buckets) return 0x7ffe;
    const std::uint32_t fold = static_cast<std::uint32_t>(h >> 32) ^ static_cast<std::uint32_t>(h);
    std::uint64_t node = U64(buckets + 8ull * (fold % count));
    for (int g = 0; node && g < 256; ++g, node = U64(node + 0x18))
        if (U32(node) == fold && U64(node + 8) == h) {
            const std::uint64_t rec = U64(node + 0x10);
            std::int8_t st = 0;
            if (!rec || !Read(rec + 0x10, &st, 1)) return 0x7ffd;
            return st;
        }
    return 0x7fff;
}
inline DWORD WINAPI Thread(LPVOID) {
    const char* watch_env = std::getenv("ISS_TOD_WATCH");
    const bool verbose = watch_env && !std::strcmp(watch_env, "1");
    std::uint64_t last_wanted = ~0ull, last_current = ~0ull, last_object = ~0ull;
    std::uint8_t last_flags[4] = {9, 9, 9, 9};
    int last_i2 = 0x7000, seconds = 0, play = -1;
    for (;; Sleep(1000), ++seconds) {
        // Time-of-day state: {current, fallback, wanted id; table count +0x30, buckets +0x38}.
        const std::uint64_t s = Image() + 0x7f8e800;
        const std::uint64_t cur = U64(s), fb = U64(s + 8), wanted = U64(s + 0x10);
        if (!wanted) continue;
        if (play < 0) play = seconds;
        std::uint64_t cur_id = ~0ull;
        const std::uint64_t data = cur ? U64(cur + 0x28) : 0;
        if (data) cur_id = U64(data + 0x18);
        char wanted_name[64] = "?";
        {
            const std::uint32_t count = U32(s + 0x30);
            const std::uint64_t buckets = U64(s + 0x38);
            bool found = false;
            for (std::uint32_t b = 0; buckets && count <= 65536 && b < count && !found; ++b)
                for (std::uint64_t node = U64(buckets + 8ull * b), g = 0; node && g < 64; node = U64(node + 0x18), ++g)
                    if (U64(node + 8) == wanted) { Name(U64(node + 0x10), wanted_name, sizeof(wanted_name)); found = true; break; }
        }
        char section[160] = "";
        int index = -1;
        std::uint64_t object = 0;
        std::uint8_t flags[4] = {0, 0, 0, 0};
        const bool has = Section(wanted_name, section, sizeof(section), &index, &object, flags);
        if (verbose) {
            const int i2 = Package("install_i2");
            if (i2 != last_i2) {
                std::printf("TOD_WATCH %ds: package install_i2 %d (status > 0 = loaded; 32767 = unknown to the manager)\n",
                            seconds - play, i2);
                last_i2 = i2;
            }
            if (wanted != last_wanted || cur_id != last_current || object != last_object || std::memcmp(flags, last_flags, 4)) {
                char cur_name[64] = "none";
                if (data) Name(cur, cur_name, sizeof(cur_name));
                std::printf("TOD_WATCH %ds: wanted '%s' (%#llx); in use '%s'%s; section '%s' %s index %d object %#llx flags %u %u %u %u\n",
                            seconds - play, wanted_name, static_cast<unsigned long long>(wanted), cur_name,
                            cur && cur == fb ? " (fallback)" : "", section, has ? "found" : "NOT in the table", index,
                            static_cast<unsigned long long>(object), flags[0], flags[1], flags[2], flags[3]);
            }
            std::fflush(stdout);
        }
        last_wanted = wanted; last_current = cur_id; last_object = object; std::memcpy(last_flags, flags, 4);
        // Installed (locus 3 at +0x44) but still waiting for its install package (+0x46, from +0x3C):
        // clear that wait, as a PS4 has it once install_i2 is loaded.
        if (wanted_mode && object && flags[0] == 3 && flags[2] == 1 && flags[3] == 0) {
            const std::int32_t zero = 0;
            const std::uint8_t no = 0;
            std::memcpy(reinterpret_cast<void*>(static_cast<std::uintptr_t>(object + 0x3c)), &zero, 4);
            std::memcpy(reinterpret_cast<void*>(static_cast<std::uintptr_t>(object + 0x46)), &no, 1);
            std::printf("TOD_WATCH %ds: section '%s' installed but waiting for its install package: wait cleared "
                        "(ISS_INSTALL_GATE_FIX=wanted)\n", seconds - play, section);
            std::fflush(stdout);
        }
    }
}

// Returns 1 when something was installed, 0 when off or refused (never fails the boot).
inline int Install(unsigned char* image, std::uint64_t size) {
    const char* mode_env = std::getenv("ISS_INSTALL_GATE_FIX");
    const char* watch_env = std::getenv("ISS_TOD_WATCH");
    const bool watch = watch_env && !std::strcmp(watch_env, "1");
    const int mode = mode_env && !std::strcmp(mode_env, "wanted") ? 2 : mode_env && !std::strcmp(mode_env, "all") ? 1 : 0;
    if (!mode && !watch) return 0;
    constexpr std::uint64_t site = 0x3c3bf0;
    static const unsigned char before[] = {0x66, 0x41, 0x8b, 0x46, 0x24, 0x66, 0xc1, 0xf8, 0x08, 0x98,
                                           0x89, 0x43, 0x3c, 0x49, 0x8b, 0x4e, 0x20, 0x89, 0x4b, 0x40,
                                           0x48, 0xc1, 0xe9, 0x31, 0x80, 0xe1, 0x01, 0x66, 0x85, 0xc0,
                                           0x88, 0x4b, 0x48, 0x0f, 0x95, 0x43, 0x46};
    // The data addresses the watcher reads (up to 0x7f8e840) must be inside the image too.
    if (size < 0x7f8e900 || std::memcmp(image + site, before, sizeof(before))) {
        std::fputs("Black city fix: refused (not the Second Son 1.07 code); no writes\n", stderr);
        return 0;
    }
    image_base = image;
    if (mode == 1) {
        static const unsigned char after[] = {0x31, 0xc0, 0x0f, 0x1f, 0x00};  // xor eax,eax; nop dword [rax]
        DWORD old, ignored;
        if (!VirtualProtect(image + site + 5, sizeof(after), PAGE_EXECUTE_READWRITE, &old)) return 0;
        std::memcpy(image + site + 5, after, sizeof(after));
        VirtualProtect(image + site + 5, sizeof(after), old, &ignored);
        FlushInstructionCache(GetCurrentProcess(), image + site + 5, sizeof(after));
        std::fputs("Black city fix: global patch at eboot+0x3c3bf5, no world section waits for its install package "
                   "[ISS_INSTALL_GATE_FIX=all; may keep the intro hatch closed]\n", stderr);
    } else if (mode == 2) {
        wanted_mode = true;
        std::fputs("Black city fix: wanted time-of-day section only [ISS_INSTALL_GATE_FIX=wanted]\n", stderr);
    }
    if (mode == 2 || watch) {
        HANDLE t = CreateThread(nullptr, 0, Thread, nullptr, 0, nullptr);
        if (t) CloseHandle(t);
        if (watch) std::fprintf(stderr, "TOD_WATCH: on (image %p)\n", static_cast<void*>(image));
    }
    return 1;
}

}  // namespace iss::native::tod_gate
