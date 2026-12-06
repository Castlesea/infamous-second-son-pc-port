// SPDX-License-Identifier: GPL-2.0-or-later
// ISS_RECORD_WITNESSES=1: the resource descriptors the game really binds, recorded while playing
// (2026-11-25), in the format of HayatoG/iss_pc's job generator (port/tools/xpps/witnesses.py):
// one JSON line per VS+PS graphics pipeline compiled in play, appended to
// <cache dir>/<serial>-witnesses.jsonl:
//   {"vs": "0x..", "ps": "0x..", "VS": [[flat dword, value], ...], "PS": [...],
//    "vb": [[user data register, dword offset, V# dword 0..3], ...]}
// `python -m xpps.witnesses merge <jsonl...> -o xpps/data/<serial>-witnesses.json` groups the
// lines by shader pair, and the generator then writes one more copy of a pair's precompile
// records per observed variant: the permutations the game asked for in play are built at the
// first start instead of in play.
//
// Only descriptor dwords are written (the flat user data dwords the stage's buffer, image and
// sampler sharps are fetched from, and the vertex V#), with every address replaced by the
// generator's placeholders (jobs.words_of): a buffer's dword 0 is 0x100 when bound, its address
// bits and padding in dword 1 are cleared and its size is 1 when bound; an image's dword 0 is 1
// when bound and its address bits in dword 1 are cleared. No shader code, no address.
// Called from GetGraphicsPipeline right after an in-game compile (never for the preload or the
// precompile jobs), so the sharps read here are the ones that draw's key was made from.

namespace iss::witness_record {

inline bool Enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("ISS_RECORD_WITNESSES");
        return value && value[0] == '1';
    }();
    return enabled;
}

namespace detail {

// Buffer V# (video_core/amdgpu/resource.h): base_address is bits 0-39 of the first qword
// (dword 0, dword 1 bits 0-7), then 8 bits of padding (dword 1 bits 8-15); num_records is dword 2.
inline void CleanBuffer(u32 (&w)[4]) {
    const bool bound = w[0] != 0 || (w[1] & 0xFFu) != 0;
    w[0] = bound ? 0x100u : 0u;
    w[1] &= 0xFFFF0000u;
    w[2] = w[2] != 0 ? 1u : 0u;
}

// Image T#: base_address is bits 0-37 of the first qword (dword 0, dword 1 bits 0-5).
inline void CleanImage(u32 (&w)[8]) {
    const bool bound = w[0] != 0 || (w[1] & 0x3Fu) != 0;
    w[0] = bound ? 1u : 0u;
    w[1] &= ~0x3Fu;
}

// The flat dwords a sharp is fetched from (SharpFetch: one load, or dword by dword).
template <typename T, size_t N>
bool Locate(const Shader::SharpFetch<T>& fetch, std::array<u32, N>& at) {
    using Summary = typename Shader::SharpFetch<T>::Summary;
    if (fetch.summary == Summary::Invalid) return false;
    for (size_t i = 0; i < N; ++i) {
        if (fetch.summary == Summary::SingleLoad) {
            at[i] = u32(fetch.offsets[0]) + u32(i);
        } else if ((fetch.load_mask >> i) & 1) {
            at[i] = fetch.offsets[i];
        } else {
            at[i] = ~0u; // an immediate dword: part of the shader, not of the game's state
        }
    }
    return true;
}

inline void Stage(const Shader::Info& info, std::map<u32, u32>& out) {
    const auto flat = Shader::ResourceFlat(info);
    const auto put = [&](const auto& at, const auto& words) {
        for (size_t i = 0; i < at.size(); ++i) {
            if (at[i] != ~0u && at[i] < flat.size()) out[at[i]] = words[i];
        }
    };
    for (const auto& buffer : info.buffers) {
        if (buffer.IsSpecial()) continue;
        std::array<u32, 4> at{};
        if (!Locate(buffer.sharp_fetch, at)) continue;
        u32 w[4]{};
        for (size_t i = 0; i < 4; ++i) w[i] = at[i] < flat.size() ? flat[at[i]] : 0u;
        CleanBuffer(w);
        put(at, w);
    }
    for (const auto& image : info.images) {
        std::array<u32, 8> at{};
        if (!Locate(image.sharp_fetch, at)) continue;
        if (image.is_r128) {
            for (size_t i = 4; i < 8; ++i) at[i] = ~0u;
        }
        u32 w[8]{};
        for (size_t i = 0; i < 8; ++i) w[i] = at[i] < flat.size() ? flat[at[i]] : 0u;
        CleanImage(w);
        put(at, w);
    }
    for (const auto& sampler : info.samplers) {
        std::array<u32, 4> at{};
        if (!Locate(sampler.sharp_fetch, at)) continue;
        u32 w[4]{};
        for (size_t i = 0; i < 4; ++i) w[i] = at[i] < flat.size() ? flat[at[i]] : 0u;
        put(at, w); // a sampler holds no address
    }
}

inline std::string Pairs(const std::map<u32, u32>& words) {
    std::string text = "[";
    for (const auto& [index, value] : words) {
        if (text.size() > 1) text += ',';
        text += fmt::format("[{},{}]", index, value);
    }
    return text + "]";
}

} // namespace detail

/// One line for a VS+PS pipeline just compiled in play (others: tessellation, geometry or a
/// missing stage, are left out, as the generator only models VS+PS pairs).
inline void Record(const std::array<const Shader::Info*, Vulkan::MaxShaderStages>& infos,
                   const Shader::Gcn::FetchShaderData* fetch) {
    const Shader::Info* vs = nullptr;
    const Shader::Info* ps = nullptr;
    for (const auto* info : infos) {
        if (!info) continue;
        if (info->sw_stage == Shader::SwStage::Vertex && !vs) {
            vs = info;
        } else if (info->sw_stage == Shader::SwStage::Fragment && !ps) {
            ps = info;
        } else {
            return;
        }
    }
    if (!vs || !ps) return;
    std::map<u32, u32> vs_words, ps_words;
    detail::Stage(*vs, vs_words);
    detail::Stage(*ps, ps_words);
    std::string vb = "[";
    if (fetch) {
        for (const auto& attrib : fetch->attributes) {
            // The raw V# (GetSharp adds the instruction offset and the format override).
            const auto buffer = vs->ReadUdReg<AmdGpu::Buffer>(attrib.sgpr_base, attrib.dword_offset);
            u32 w[4]{};
            std::memcpy(w, &buffer, sizeof(w));
            detail::CleanBuffer(w);
            if (vb.size() > 1) vb += ',';
            vb += fmt::format("[{},{},{},{},{},{}]", attrib.sgpr_base, attrib.dword_offset, w[0],
                              w[1], w[2], w[3]);
        }
    }
    vb += ']';
    const std::string line =
        fmt::format("{{\"vs\":\"{:#x}\",\"ps\":\"{:#x}\",\"VS\":{},\"PS\":{},\"vb\":{}}}\n",
                    vs->pgm_hash, ps->pgm_hash, detail::Pairs(vs_words), detail::Pairs(ps_words), vb);

    static std::mutex mutex;
    static std::unordered_set<u64> written; // one line per variant a session
    static std::FILE* file = nullptr;
    static bool opened = false;
    std::scoped_lock lock{mutex};
    if (!written.insert(XXH3_64bits(line.data(), line.size())).second) return;
    if (!opened) {
        opened = true;
        std::error_code ec;
        const auto dir = Common::FS::GetUserPath(Common::FS::PathType::CacheDir);
        std::filesystem::create_directories(dir, ec);
        const auto path =
            dir / (std::filesystem::path{Common::ElfInfo::Instance().GameSerial()}.filename().string() +
                   "-witnesses.jsonl");
        file = _wfopen(path.c_str(), L"ab");
        std::fprintf(stderr, "WITNESS_RECORD %s %s\n", file ? "writing" : "cannot write",
                     path.string().c_str());
    }
    if (!file) return;
    std::fwrite(line.data(), 1, line.size(), file);
    std::fflush(file);
}

} // namespace iss::witness_record
