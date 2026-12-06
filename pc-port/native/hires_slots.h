// SPDX-License-Identifier: GPL-2.0-or-later
#pragma once
#include <cstdint>

namespace iss::native {
// ISS_HIRES_SLOTS=N (hires_slots.cpp): the city keeps the high-resolution texture packs of N blocks
// (5 to 12) instead of 4. Before guest entry. 0 when off or on another eboot (no writes), <0 only if
// a write failed after the identity check.
int InstallHiresSlots(unsigned char* image, std::uint64_t image_size);
} // namespace iss::native
