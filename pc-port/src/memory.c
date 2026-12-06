// SPDX-License-Identifier: GPL-2.0-or-later
// Bootstrap direct-memory pool: shared section backing preserves CPU aliases.
#include "runtime.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The direct memory the game sees: 4.5 GiB, or ISS_DIRECT_MEMORY_MB. The game takes what is left
// after its fixed pools for its main heap, where its render targets live too: above 1080p
// (ISS_RESOLUTION, native/ultrawide.cpp) 5.5 GiB by default, so the heap is 4.08 GB instead of
// 3.08 (at 5120x1440 the 3.08 GB heap ran out at startup: a render target cleared at address 0).
static uint64_t capacity(void){
    static uint64_t value;
    if(!value){
        const char *mb=getenv("ISS_DIRECT_MEMORY_MB"),*resolution=getenv("ISS_RESOLUTION");
        unsigned w=0,h=0;
        uint64_t requested=mb?strtoull(mb,NULL,10)*1048576u:0;
        if(!mb&&resolution&&sscanf(resolution,"%ux%u",&w,&h)==2&&(uint64_t)w*h>1920u*1080u)
            requested=UINT64_C(5632)*1048576u;
        // ISS_HIRES_EXTRA_MB: set by native/hires_slots.cpp once ISS_HIRES_SLOTS is applied (the extra
        // hires texture packs live in that main heap, eboot+0xe0cb30); not with ISS_DIRECT_MEMORY_MB.
        const char *hires=getenv("ISS_HIRES_EXTRA_MB");
        if(!mb&&hires){
            requested=(requested?requested:UINT64_C(0x120000000))+strtoull(hires,NULL,10)*1048576u;
            fprintf(stderr,"MEMORY direct=%lluMB (hires slots +%sMB)\n",(unsigned long long)(requested>>20),hires);
        }
        value=requested>=UINT64_C(0x120000000)&&requested<=UINT64_C(0x400000000)?requested&~UINT64_C(0xffffff):UINT64_C(0x120000000);
    }
    return value;
}
#define CAPACITY capacity()
#define ERR_INVALID ((int32_t)UINT32_C(0x80020016))
#define ERR_AGAIN ((int32_t)UINT32_C(0x80020023))
#define ERR_NOMEM ((int32_t)UINT32_C(0x8002000c))
typedef struct { uint64_t start, length; } Allocation;
static Allocation allocations[1024];
static uint64_t allocation_count;
static SRWLOCK memory_lock = SRWLOCK_INIT;
static HANDLE backing;
static unsigned char *physical_shadow,*image_guest,*image_shadow;
typedef struct {uint64_t address,size;unsigned char *shadow;uint32_t permissions;} Mapping;
static Mapping mappings[4096];
static unsigned mapping_count;
static uint64_t mapping_epoch=1;
static void (*map_hook)(uint64_t,uint64_t,uint8_t *);

static uint64_t round_up(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) & ~(alignment - 1);
}
static int ensure_backing(void) {
    if (!backing) backing = CreateFileMappingW(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE | SEC_RESERVE,
                                              (DWORD)(CAPACITY >> 32), (DWORD)CAPACITY, NULL);
    if(backing&&!physical_shadow)physical_shadow=MapViewOfFile(backing,FILE_MAP_READ|FILE_MAP_WRITE,0,0,(SIZE_T)CAPACITY);
    return backing != NULL && physical_shadow != NULL;
}
static void register_mapping_locked(uint64_t address,uint64_t size,unsigned char *shadow,uint32_t permissions){
    if(mapping_count==4096){fputs("Mapping table exhausted\n",stderr);ExitProcess(23);}
    mappings[mapping_count++]=(Mapping){address,size,shadow,permissions};
    ++mapping_epoch;
}
static void register_mapping(uint64_t address,uint64_t size,unsigned char *shadow,uint32_t permissions){
    AcquireSRWLockExclusive(&memory_lock);
    register_mapping_locked(address,size,shadow,permissions);
    void (*hook)(uint64_t,uint64_t,uint8_t *)=map_hook;
    ReleaseSRWLockExclusive(&memory_lock);if(hook)hook(address,size,shadow);
}
uint64_t memory_mapping_lock_shared(void){AcquireSRWLockShared(&memory_lock);return mapping_epoch;}
void memory_mapping_unlock_shared(void){ReleaseSRWLockShared(&memory_lock);}
uint64_t memory_mapping_epoch(void){uint64_t epoch=memory_mapping_lock_shared();memory_mapping_unlock_shared();return epoch;}
void *memory_allocate_image(uint64_t size){
    size=round_up(size,65536);
    HANDLE section=CreateFileMappingW(INVALID_HANDLE_VALUE,NULL,PAGE_EXECUTE_READWRITE,0,(DWORD)size,NULL);
    if(!section)return NULL;
    image_shadow=MapViewOfFile(section,FILE_MAP_READ|FILE_MAP_WRITE,0,0,(SIZE_T)size);
    for(uintptr_t address=0x10000000;image_shadow&&!image_guest&&address+size<0xf0000000;address+=0x1000000)
        image_guest=MapViewOfFileEx(section,FILE_MAP_ALL_ACCESS|FILE_MAP_EXECUTE,0,0,(SIZE_T)size,(void *)address);
    CloseHandle(section);return image_guest;
}
void memory_register_image(uint64_t offset,uint64_t size,uint32_t flags){
    uint32_t permissions=((flags&4)?1u:0)|((flags&2)?2u:0)|((flags&1)?4u:0);
    register_mapping((uintptr_t)image_guest+offset,size,image_shadow+offset,permissions);
}
uint8_t *memory_backing(uint64_t address,uint64_t size){
    // Mappings are append-only. A positive first-match range remains valid
    // after later registrations, so sequential sparse copies can avoid a
    // lock and a linear scan for every 16 KiB page. Bound the cached range
    // before any earlier registration that starts inside it, preserving the
    // original first-match rule even when mappings overlap.
    typedef struct {uint64_t start,end;uint8_t *shadow;} BackingCache;
    static __declspec(thread) BackingCache cache;
    if(size&&address>=cache.start&&address<cache.end&&size<=cache.end-address)
        return cache.shadow+(address-cache.start);
    uint8_t *p=NULL;AcquireSRWLockShared(&memory_lock);
    for(unsigned i=0;i<mapping_count;++i){Mapping *m=&mappings[i];
        if(address>=m->address&&address-m->address<=m->size&&size<=m->size-(address-m->address)){
            p=m->shadow+(address-m->address);
            uint64_t end=m->address+m->size;
            for(unsigned prior=0;prior<i;++prior)
                if(mappings[prior].address>address&&mappings[prior].address<end)
                    end=mappings[prior].address;
            cache=(BackingCache){address,end,p};
            break;
        }}
    ReleaseSRWLockShared(&memory_lock);return p;
}
// Mapping index (ISS_MAPPING_INDEX=1): per thread, the mappings sorted by address, rebuilt when the
// append-only table grew; looked up without the lock by binary search. Only used while no two
// mappings overlap, so the containing mapping is the one the linear scan finds first.
typedef struct {unsigned count,usable;uint64_t start[4096],end[4096];} MappingIndex;
static int index_order(const void *a,const void *b){
    const uint64_t x=((const uint64_t *)a)[0],y=((const uint64_t *)b)[0];return x<y?-1:x>y;
}
static int mapping_index_find(uint64_t address,uint64_t *available){
    static __declspec(thread) MappingIndex *index;
    static int enabled;
    if(!enabled){char value[8]={0};GetEnvironmentVariableA("ISS_MAPPING_INDEX",value,sizeof(value));enabled=value[0]=='1'?1:-1;}
    if(enabled<0)return 0;
    const unsigned count=*(volatile unsigned *)&mapping_count;
    if(!index){index=calloc(1,sizeof(*index));if(!index){enabled=-1;return 0;}}
    if(index->count!=count){
        static __declspec(thread) uint64_t pairs[4096][2];
        AcquireSRWLockShared(&memory_lock);
        const unsigned n=mapping_count;
        for(unsigned i=0;i<n;++i){pairs[i][0]=mappings[i].address;pairs[i][1]=mappings[i].address+mappings[i].size;}
        ReleaseSRWLockShared(&memory_lock);
        qsort(pairs,n,sizeof(pairs[0]),index_order);
        index->usable=1;
        for(unsigned i=0;i<n;++i){
            index->start[i]=pairs[i][0];index->end[i]=pairs[i][1];
            if(i&&pairs[i][0]<pairs[i-1][1])index->usable=0;
        }
        index->count=n;
    }
    if(!index->usable)return 0;
    unsigned lo=0,hi=index->count;
    while(lo<hi){const unsigned mid=(lo+hi)/2;if(index->start[mid]<=address)lo=mid+1;else hi=mid;}
    *available=lo&&address<index->end[lo-1]?index->end[lo-1]-address:0;
    return 1;
}
uint64_t memory_clamp(uint64_t address,uint64_t size){
    // The mapping table is append-only. An exact-address hit for the first
    // containing mapping cannot change when later entries are appended. Never
    // cache misses. Add invalidation here before implementing unmap/replacement.
    typedef struct {uint64_t address,available;} ClampEntry;
    static __declspec(thread) ClampEntry cache[1024];
    static __declspec(thread) int enabled;
    static __declspec(thread) int cache_first;
    if(!cache_first){char value[8]={0};GetEnvironmentVariableA("ISS_CLAMP_CACHE_FIRST",value,sizeof(value));cache_first=value[0]=='1'?1:-1;}
    // Keep the original index-first route for A/B. With both approved mapping
    // options on it otherwise returns before consulting or populating this cache.
    if(cache_first<0){uint64_t available;if(mapping_index_find(address,&available))return available<size?available:size;}
    if(!enabled){char value[8]={0};GetEnvironmentVariableA("ISS_MAPPING_CACHE",value,sizeof(value));enabled=value[0]=='1'?1:-1;}
    ClampEntry *entry=&cache[((address>>4)*UINT64_C(0x9e3779b97f4a7c15))>>54];
    if(enabled>0&&entry->available&&entry->address==address)return size<entry->available?size:entry->available;
    if(cache_first>0){
        uint64_t available;
        if(mapping_index_find(address,&available)){
            if(enabled>0&&available)*entry=(ClampEntry){address,available};
            return available<size?available:size;
        }
    }
    uint64_t n=0;AcquireSRWLockShared(&memory_lock);
    for(unsigned i=0;i<mapping_count;++i){Mapping *m=&mappings[i];if(address>=m->address&&address-m->address<m->size){n=m->size-(address-m->address);break;}}
    ReleaseSRWLockShared(&memory_lock);
    if(enabled>0&&n)*entry=(ClampEntry){address,n};
    return n<size?n:size;
}
void memory_visit(void (*visit)(uint64_t,uint64_t,uint8_t *)){
    Mapping snapshot[4096];unsigned count;AcquireSRWLockShared(&memory_lock);count=mapping_count;memcpy(snapshot,mappings,count*sizeof(Mapping));ReleaseSRWLockShared(&memory_lock);
    for(unsigned i=0;i<count;++i)visit(snapshot[i].address,snapshot[i].size,snapshot[i].shadow);
}
void memory_set_map_hook(void (*hook)(uint64_t,uint64_t,uint8_t *)){AcquireSRWLockExclusive(&memory_lock);map_hook=hook;ReleaseSRWLockExclusive(&memory_lock);}
int memory_gpu_protect(uint64_t address,uint64_t size,uint32_t permissions){
    if(!size)return 1;DWORD old;uint32_t executable=0;
    AcquireSRWLockShared(&memory_lock);
    for(unsigned i=0;i<mapping_count;++i)if(address>=mappings[i].address&&address-mappings[i].address<mappings[i].size){executable=mappings[i].permissions&4;break;}
    ReleaseSRWLockShared(&memory_lock);
    DWORD mode=(permissions&2)?PAGE_READWRITE:(permissions&1)?PAGE_READONLY:PAGE_NOACCESS;
    if(executable)mode=(permissions&2)?PAGE_EXECUTE_READWRITE:PAGE_EXECUTE_READ;
    return VirtualProtect((void *)(uintptr_t)address,(SIZE_T)size,mode,&old)!=0;
}
uint64_t GUEST_ABI memory_direct_size(void) { return CAPACITY; }

int32_t GUEST_ABI memory_allocate_direct(int64_t start, int64_t end, uint64_t length,
                                        uint64_t alignment, int32_t type, int64_t *result) {
    if (start < 0 || end < 0 || !result || !length || length % 16384 || type < 0 || type > 10 ||
        (alignment && (alignment < 16384 || alignment & (alignment - 1)))) return ERR_INVALID;
    if ((uint64_t)end > CAPACITY) end = (int64_t)CAPACITY;
    if (end <= start || length > (uint64_t)(end - start)) return ERR_AGAIN;
    if (!alignment) alignment = 16384;
    if (alignment > CAPACITY) return ERR_AGAIN;
    AcquireSRWLockExclusive(&memory_lock);
    uint64_t candidate = round_up((uint64_t)start, alignment);
    int found = 0;
    while (candidate <= (uint64_t)end && length <= (uint64_t)end - candidate) {
        int overlap = 0;
        for (uint64_t i = 0; i < allocation_count; ++i) {
            Allocation *a = &allocations[i];
            if (candidate < a->start + a->length && a->start < candidate + length) {
                candidate = round_up(a->start + a->length, alignment);
                overlap = 1;
                break;
            }
        }
        if (!overlap) { found = 1; break; }
    }
    if (!found || allocation_count == 1024 || !ensure_backing()) {
        const unsigned count = (unsigned)allocation_count;
        ReleaseSRWLockExclusive(&memory_lock);
        // Logged like map_failed (the game may answer by closing itself): which limit it hit.
        // The first 16 only, in case the game probes ranges that are expected to be full.
        static volatile LONG logged;
        if (InterlockedIncrement(&logged) <= 16) {
            fprintf(stderr, "MEMORY_ALLOCATE_FAILED start=0x%llx end=0x%llx bytes=%llu alignment=%llu "
                    "type=%d reason=%s allocations=%u\n", (unsigned long long)start,
                    (unsigned long long)end, (unsigned long long)length, (unsigned long long)alignment,
                    (int)type, !found ? "no free range" : count == 1024 ? "allocation table full"
                                                            : "backing not created",
                    count);
            fflush(stderr);
        }
        return ERR_AGAIN;
    }
    allocations[allocation_count++] = (Allocation){candidate, length};
    *result = (int64_t)candidate;
    ReleaseSRWLockExclusive(&memory_lock);
    printf("Direct allocation: physical=0x%llx bytes=%llu alignment=%llu\n",
           (unsigned long long)candidate, (unsigned long long)length, (unsigned long long)alignment);
    return 0;
}

// A direct mapping the game asked for and did not get, with the system's commit state: the
// game may answer out-of-memory by closing itself cleanly (2026-10-19, unexplained close after
// loading a save), so it is always logged.
static void map_failed(const char *what, int64_t physical, uint64_t length, DWORD error) {
    MEMORYSTATUSEX status;
    memset(&status, 0, sizeof(status));
    status.dwLength = sizeof(status);
    GlobalMemoryStatusEx(&status);
    fprintf(stderr, "MEMORY_MAP_FAILED %s: physical=0x%llx bytes=%llu error=%lu commit_free=%llu MB "
            "commit_limit=%llu MB ram_free=%llu MB\n", what, (unsigned long long)physical,
            (unsigned long long)length, (unsigned long)error,
            (unsigned long long)(status.ullAvailPageFile >> 20),
            (unsigned long long)(status.ullTotalPageFile >> 20),
            (unsigned long long)(status.ullAvailPhys >> 20));
    fflush(stderr);
}

int32_t GUEST_ABI memory_map_direct(void **address, uint64_t length, int32_t prot,
                                   int32_t flags, int64_t physical, uint64_t alignment) {
    // Unknown modes remain explicit errors. Fixed address bit 0x10 is supported;
    // executable, mixed/flexible mappings and release/protect APIs remain separate work.
    if (!address || !length || length % 16384 || physical < 0 || (uint64_t)physical % 16384 ||
        (prot & ~0x33) || (flags & ~0x10) ||
        (alignment && (alignment < 16384 || alignment & (alignment - 1)))) return ERR_INVALID;
    if (!alignment) alignment = 16384;
    if (alignment > UINT64_C(0x100000000)) return ERR_INVALID;
    AcquireSRWLockExclusive(&memory_lock);
    int allocated = 0;
    for (uint64_t i = 0; i < allocation_count; ++i)
        if ((uint64_t)physical >= allocations[i].start &&
            (uint64_t)physical - allocations[i].start <= allocations[i].length &&
            length <= allocations[i].length - ((uint64_t)physical - allocations[i].start)) allocated = 1;
    if (!allocated) { ReleaseSRWLockExclusive(&memory_lock); return ERR_INVALID; }
    uint64_t offset = (uint64_t)physical & ~UINT64_C(65535);
    uint64_t delta = (uint64_t)physical - offset;
    uint64_t span = delta + length;
    void *view = NULL;
    uintptr_t requested = (uintptr_t)*address;
    if (requested && requested >= delta && (requested - delta) % 65536 == 0 && requested % alignment == 0)
        view = MapViewOfFileEx(backing, FILE_MAP_ALL_ACCESS, (DWORD)(offset >> 32), (DWORD)offset,
                               (SIZE_T)span, (void *)(requested - delta));
    if (!view && !(flags & 0x10)) {
        for (uintptr_t base = 0x20000000; base + span <= UINT64_C(0xf0000000); base += 0x1000000) {
            if ((base + delta) % alignment) continue;
            view = MapViewOfFileEx(backing, FILE_MAP_ALL_ACCESS, (DWORD)(offset >> 32), (DWORD)offset,
                                  (SIZE_T)span, (void *)base);
            if (view) break;
        }
        // Large GPU arenas cannot fit below 4 GiB; keep them within the PS4's 40-bit GPU address range.
        for(uintptr_t base=UINT64_C(0x200000000);!view&&base+span<UINT64_C(0x10000000000);base+=UINT64_C(0x10000000)){
            if((base+delta)%alignment)continue;
            view=MapViewOfFileEx(backing,FILE_MAP_ALL_ACCESS,(DWORD)(offset>>32),(DWORD)offset,(SIZE_T)span,(void *)base);
        }
    }
    if (!view) {
        map_failed("no address range for the view", physical, length, GetLastError());
        ReleaseSRWLockExclusive(&memory_lock); return ERR_NOMEM;
    }
    // SEC_RESERVE makes backing lazy. Committing a section range commits shared
    // storage, so all views of that physical range observe writes without copying.
    // Windows refuses a commit when RAM plus the page file are used up (1455) or briefly
    // short of resources (1450): retried for up to 5 s (as HayatoG/iss_pc's guest pool does)
    // before the game gets out-of-memory, which it may answer by closing itself.
    BOOL committed = FALSE;
    DWORD commit_error = 0;
    for (int attempt = 0; attempt < 100; ++attempt) {
        if ((committed = VirtualAlloc(view, (SIZE_T)span, MEM_COMMIT, PAGE_READWRITE) != NULL)) break;
        commit_error = GetLastError();
        if (commit_error != ERROR_COMMITMENT_LIMIT && commit_error != ERROR_NO_SYSTEM_RESOURCES) break;
        if (attempt == 0) map_failed("commit refused, retrying", physical, length, commit_error);
        Sleep(50);
    }
    if (!committed) {
        map_failed("commit failed", physical, length, commit_error);
        UnmapViewOfFile(view); ReleaseSRWLockExclusive(&memory_lock); return ERR_NOMEM;
    }
    if (commit_error) map_failed("commit succeeded after retrying", physical, length, commit_error);
    DWORD old;
    DWORD mode = (prot & 2) ? PAGE_READWRITE : (prot & 1) ? PAGE_READONLY : PAGE_NOACCESS;
    if (!VirtualProtect(view, (SIZE_T)span, PAGE_NOACCESS, &old) ||
        !VirtualProtect((unsigned char *)view + delta, (SIZE_T)length, mode, &old)) {
        map_failed("protect failed", physical, length, GetLastError());
        UnmapViewOfFile(view); ReleaseSRWLockExclusive(&memory_lock); return ERR_NOMEM;
    }
    *address = (unsigned char *)view + delta;
    unsigned char *shadow=physical_shadow+(uint64_t)physical;
    register_mapping_locked((uintptr_t)*address,length,shadow,(uint32_t)prot&3);
    void (*hook)(uint64_t,uint64_t,uint8_t *)=map_hook;
    ReleaseSRWLockExclusive(&memory_lock);
    if(hook)hook((uintptr_t)*address,length,shadow);
    printf("Direct mapping: physical=0x%llx virtual=0x%llx bytes=%llu\n",
           (unsigned long long)(uint64_t)physical, (unsigned long long)(uintptr_t)*address, (unsigned long long)length);
    return 0;
}
