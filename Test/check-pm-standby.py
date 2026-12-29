#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Host ASan/UBSan concurrency & lock-DAG tests against the real PM standby,
off-gate wait_awake(), stop(), and GOP copy-protection methods extracted verbatim
from NativeLegacyDisplay.cpp and NativeGOPPresenter.cpp."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

repo = Path(sys.argv[1]).resolve().parent if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
disp_src = Path(sys.argv[1]) if len(sys.argv) > 1 else repo / 'NativeLegacyDisplay.cpp'
pres_src = repo / 'NativeGOPPresenter.cpp'

disp_text = disp_src.read_text()
pres_text = pres_src.read_text()

def extract(src_text, start_marker, end_marker, label):
    if start_marker not in src_text:
        raise SystemExit(f'FAIL: {label} missing {start_marker!r}')
    s = src_text.index(start_marker)
    if end_marker not in src_text[s:]:
        raise SystemExit(f'FAIL: {label} missing {end_marker!r} after {start_marker!r}')
    e = src_text.index(end_marker, s)
    return src_text[s:e]

pm_core = extract(
    disp_text,
    '    // PM standby lock-DAG and off-gate wake serialization state',
    '    void free() override {',
    disp_src.name,
)
stop_methods = extract(
    disp_text,
    '    static void asyncStopFinalizeEntry(',
    '    // The panel is already lit by the firmware',
    disp_src.name,
)
pm_power = extract(
    disp_text,
    '    void applyPowerStateLocked(',
    '    // The explicit offline system-client experiment',
    disp_src.name,
)
finish_gpu = extract(
    disp_text,
    '    // The GPU client reported its copy',
    '    // Hands the pending head to the unchanged family',
    disp_src.name,
)
pres_methods = extract(
    pres_text,
    'bool NativeGOPPresenter::offer(',
    'extern "C" void native_gop_presenter_set_source(',
    pres_src.name,
)

# Avoid linking weak_import/extern "C" symbols against libc; wire presenter's withdraw extern directly.
pres_methods_host = pres_methods.replace(
    'extern "C" bool native_gop_gpu_withdraw(',
    'static bool native_gop_gpu_withdraw_impl(',
)

harness = r'''
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>
#include "NativeDpuBackend.h"
#include "NativeGOPWire.h"
#include "NativeScanReturn.h"
#include "NativeSnapshotPin.h"
#include "NativeTimedPresent.h"

using IOReturn = int32_t;
using IOInterruptState = int;
using wait_result_t = int;
using thread_call_param_t = void *;
using thread_call_func_t = void (*)(thread_call_param_t, thread_call_param_t);

static constexpr IOReturn kIOReturnSuccess = 0;
static constexpr IOReturn kIOReturnUnsupported = -536870201;
static constexpr IOReturn kIOReturnBadArgument = -536870206;
static constexpr IOReturn kIOReturnNoMemory = -536870211;
static constexpr IOReturn kIOReturnNotReady = -536870184;
static constexpr IOReturn kIOReturnAborted = -536870165;
static constexpr IOReturn kIOReturnTimeout = -536870186;
static constexpr uint32_t kIOMapAnywhere = 1;
static constexpr uint32_t kMillisecondScale = 1000000;
static constexpr wait_result_t THREAD_AWAKENED = 0;
static constexpr wait_result_t THREAD_TIMED_OUT = 1;
static constexpr wait_result_t THREAD_INTERRUPTED = 2;
static constexpr int THREAD_ABORTSAFE = 1;
static constexpr unsigned kRequestSurfaces = 3336;

// Runtime lock-DAG verifier:
//   rank 1: workLoopGate
//   rank 2: presenter->gate / gStandbyNotifyLock
//   rank 3: gBlankIntentLock
//   rank 4: lifecycleLock
// Note: presenter->gate (2a) and gStandbyNotifyLock (2b) are never nested inside each other.
static thread_local uint32_t tLockMask = 0;
static constexpr uint32_t kBitWorkLoop   = 1u << 1;
static constexpr uint32_t kBitPresenter  = 1u << 2;
static constexpr uint32_t kBitStandbyLck = 1u << 3;
static constexpr uint32_t kBitBlankSpin  = 1u << 4;
static constexpr uint32_t kBitLifeSpin   = 1u << 5;

static inline void checkAcquire(uint32_t bit, uint32_t forbiddenHigherOrEqual) {
    assert((tLockMask & forbiddenHigherOrEqual) == 0u && "LOCK-DAG VIOLATION");
    tLockMask |= bit;
}
static inline void checkRelease(uint32_t bit) {
    assert((tLockMask & bit) != 0u);
    tLockMask &= ~bit;
}

static uint64_t mach_absolute_time() {
    auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}
static void absolutetime_to_nanoseconds(uint64_t t, uint64_t *out) { *out = t; }
static void clock_interval_to_deadline(uint32_t interval, uint32_t scale, uint64_t *out) {
    *out = mach_absolute_time() + static_cast<uint64_t>(interval) * scale;
}
static int proc_selfpid() { return 42; }
static void IOLog(const char *, ...) {}

struct IOLock {
    std::mutex mtx;
    std::condition_variable cv;
    uint32_t rankBit = kBitStandbyLck;
};
static IOLock *IOLockAlloc() { return new IOLock(); }
static void IOLockFree(IOLock *l) { delete l; }
static void IOLockLock(IOLock *l) {
    if (l->rankBit == kBitStandbyLck) {
        checkAcquire(kBitStandbyLck, kBitPresenter | kBitStandbyLck | kBitBlankSpin | kBitLifeSpin);
    } else {
        checkAcquire(kBitPresenter, kBitPresenter | kBitStandbyLck | kBitBlankSpin | kBitLifeSpin);
    }
    l->mtx.lock();
}
static void IOLockUnlock(IOLock *l) {
    l->mtx.unlock();
    checkRelease(l->rankBit);
}
static void IOLockWakeup(IOLock *l, const void *, bool) { l->cv.notify_all(); }
static wait_result_t IOLockSleepDeadline(IOLock *l, const void *, uint64_t deadlineNs, int) {
    assert(l->rankBit == kBitPresenter && (tLockMask & kBitPresenter));
    checkRelease(kBitPresenter);
    std::unique_lock<std::mutex> ul(l->mtx, std::adopt_lock);
    auto now = mach_absolute_time();
    wait_result_t res = THREAD_AWAKENED;
    if (deadlineNs <= now) {
        res = THREAD_TIMED_OUT;
    } else {
        auto waitNs = std::chrono::nanoseconds(deadlineNs - now);
        if (l->cv.wait_for(ul, waitNs) == std::cv_status::timeout) res = THREAD_TIMED_OUT;
    }
    ul.release();
    checkAcquire(kBitPresenter, kBitPresenter | kBitStandbyLck | kBitBlankSpin | kBitLifeSpin);
    return res;
}

struct TaskObj {
    std::atomic<bool> active{true};
    std::atomic<int> refs{1};
};
using task_t = TaskObj *;
static bool task_is_active(task_t t) { return t && t->active.load(std::memory_order_acquire); }
static void task_reference(task_t t) { if (t) t->refs.fetch_add(1, std::memory_order_relaxed); }
static void task_deallocate(task_t t) { if (t) { int prev = t->refs.fetch_sub(1, std::memory_order_acq_rel); assert(prev > 0); } }

struct OSObject {
    std::atomic<int> refs{1};
    bool heapOwned = false;
    virtual ~OSObject() = default;
    void retain() { refs.fetch_add(1, std::memory_order_relaxed); }
    void release() {
        int prev = refs.fetch_sub(1, std::memory_order_acq_rel);
        assert(prev > 0);
        if (prev == 1 && heapOwned) delete this;
    }
};
#define OSSafeReleaseNULL(p) do { if (p) { (p)->release(); (p) = nullptr; } } while (0)
#define OSDynamicCast(Type, expr) (dynamic_cast<Type *>(expr))

struct IOService : OSObject {};
struct OriginalLegacySwapRequest { alignas(8) unsigned char raw[4096]; };

struct IOMemoryMap : OSObject {
    uint64_t va = 0x100000;
    uint64_t len = 4096;
    uint64_t getVirtualAddress() const { return va; }
    uint64_t getLength() const { return len; }
};
struct IOMemoryDescriptor : OSObject {
    uint64_t len = 4096;
    std::atomic<int> prepared{0};
    std::function<IOMemoryMap *(task_t)> mapHook;
    uint64_t getLength() const { return len; }
    void complete() { prepared.fetch_sub(1, std::memory_order_acq_rel); }
    IOMemoryMap *createMappingInTask(task_t t, uint64_t, uint32_t) {
        if (mapHook) return mapHook(t);
        auto *m = new IOMemoryMap();
        m->heapOwned = true;
        m->len = len;
        return m;
    }
};

struct IOTimerEventSource : OSObject {
    std::atomic<unsigned> setCalls{0}, cancelCalls{0};
    std::atomic<unsigned> lastTimeoutUs{0};
    void setTimeoutUS(unsigned us) { lastTimeoutUs.store(us); setCalls.fetch_add(1); }
    void cancelTimeout() { cancelCalls.fetch_add(1); }
};
struct IOInterruptEventSource : OSObject {
    void disable() {}
};

struct IOWorkLoop {
    std::recursive_mutex mtx;
    std::atomic<std::thread::id> owner{};
    std::atomic<int> depth{0};
    using Action = IOReturn (*)(OSObject *, void *, void *, void *, void *);
    bool inGate() const {
        return depth.load(std::memory_order_acquire) > 0 &&
               owner.load(std::memory_order_acquire) == std::this_thread::get_id();
    }
    IOReturn runAction(Action act, OSObject *target, void *a0 = nullptr, void *a1 = nullptr, void *a2 = nullptr, void *a3 = nullptr) {
        const bool nested = inGate();
        if (!nested) checkAcquire(kBitWorkLoop, kBitWorkLoop | kBitPresenter | kBitStandbyLck | kBitBlankSpin | kBitLifeSpin);
        mtx.lock();
        if (depth.fetch_add(1, std::memory_order_acq_rel) == 0)
            owner.store(std::this_thread::get_id(), std::memory_order_release);
        IOReturn r = act(target, a0, a1, a2, a3);
        if (depth.fetch_sub(1, std::memory_order_acq_rel) == 1)
            owner.store(std::thread::id{}, std::memory_order_release);
        mtx.unlock();
        if (!nested) checkRelease(kBitWorkLoop);
        return r;
    }
    void removeEventSource(OSObject *) {}
};

struct ThreadCall {
    thread_call_func_t fn = nullptr;
    thread_call_param_t p0 = nullptr;
    std::mutex mtx;
    std::condition_variable cv;
    bool pending = false;
    bool running = false;
    bool stopWorker = false;
    bool manualHold = false;
    std::thread worker;
    ThreadCall(thread_call_func_t f, thread_call_param_t arg) : fn(f), p0(arg) {
        worker = std::thread([this]() {
            for (;;) {
                std::unique_lock<std::mutex> ul(mtx);
                cv.wait(ul, [&]() { return stopWorker || (pending && !manualHold); });
                if (stopWorker && !pending) break;
                if (!pending || manualHold) continue;
                pending = false;
                running = true;
                ul.unlock();
                fn(p0, nullptr);
                ul.lock();
                running = false;
                cv.notify_all();
            }
        });
    }
    ~ThreadCall() {
        {
            std::lock_guard<std::mutex> lg(mtx);
            stopWorker = true;
            manualHold = false;
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
    }
};
using thread_call_t = ThreadCall *;
static thread_call_t thread_call_allocate(thread_call_func_t fn, thread_call_param_t p0) {
    return new ThreadCall(fn, p0);
}
static void thread_call_free(thread_call_t c) { delete c; }
static bool thread_call_enter(thread_call_t c) {
    std::lock_guard<std::mutex> lg(c->mtx);
    if (c->pending) return true;
    c->pending = true;
    c->cv.notify_one();
    return false;
}
static void waitCallIdle(thread_call_t c) {
    if (!c) return;
    std::unique_lock<std::mutex> ul(c->mtx);
    c->cv.wait(ul, [&]() { return !c->pending && !c->running; });
}

// Global hooks & telemetry matching NativeLegacyDisplay.cpp + NativeGOPPresenter.cpp.
static uint32_t gBlankIntentLock = 0;
static IOLock *gStandbyNotifyLock = nullptr;
static IOLock *standbyNotifyLock() {
    IOLock *lock = __atomic_load_n(&gStandbyNotifyLock, __ATOMIC_ACQUIRE);
    if (lock) return lock;
    IOLock *fresh = IOLockAlloc();
    fresh->rankBit = kBitStandbyLck;
    IOLock *expected = nullptr;
    if (__atomic_compare_exchange_n(&gStandbyNotifyLock, &expected, fresh, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
        return fresh;
    IOLockFree(fresh);
    return expected;
}
static std::function<void()> gOnStandbySpinWait;
static void standbySpinWait() {
    assert((tLockMask & (kBitWorkLoop | kBitStandbyLck | kBitPresenter)) == 0u ||
           (tLockMask & (kBitBlankSpin | kBitLifeSpin)) == 0u);
    if (gOnStandbySpinWait) gOnStandbySpinWait();
    std::this_thread::yield();
}
struct StandbySpinGuard {
    uint32_t &lock;
    uint32_t rankBit;
    explicit StandbySpinGuard(uint32_t &word) : lock(word),
        rankBit((&word == &gBlankIntentLock) ? kBitBlankSpin : kBitLifeSpin) {
        if (rankBit == kBitBlankSpin) checkAcquire(kBitBlankSpin, kBitBlankSpin | kBitLifeSpin);
        else checkAcquire(kBitLifeSpin, kBitLifeSpin);
        while (__atomic_exchange_n(&lock, 1u, __ATOMIC_ACQUIRE)) std::this_thread::yield();
    }
    ~StandbySpinGuard() {
        __atomic_store_n(&lock, 0u, __ATOMIC_RELEASE);
        checkRelease(rankBit);
    }
    StandbySpinGuard(const StandbySpinGuard &) = delete;
    StandbySpinGuard &operator=(const StandbySpinGuard &) = delete;
};
static void *currentThreadToken() {
    static thread_local char token;
    return &token;
}
struct ActiveThreadSet {
    static constexpr unsigned kMax = 16u;
    void *slots[kMax] = {};
    uint32_t overflow = 0;
    void enter(void *tok, int &outSlot) {
        outSlot = -1;
        for (unsigned i = 0; i < kMax; ++i) {
            void *expected = nullptr;
            if (__atomic_compare_exchange_n(&slots[i], &expected, tok, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                outSlot = int(i);
                return;
            }
        }
        __atomic_add_fetch(&overflow, 1u, __ATOMIC_ACQ_REL);
    }
    void leave(int slot) {
        if (slot >= 0) __atomic_store_n(&slots[slot], nullptr, __ATOMIC_RELEASE);
        else __atomic_sub_fetch(&overflow, 1u, __ATOMIC_ACQ_REL);
    }
    bool contains(void *tok) const {
        if (__atomic_load_n(&overflow, __ATOMIC_ACQUIRE) != 0u) return true;
        for (unsigned i = 0; i < kMax; ++i) {
            if (__atomic_load_n(&slots[i], __ATOMIC_ACQUIRE) == tok) return true;
        }
        return false;
    }
};

static volatile uint32_t native_legacy_panel_off = 0;
static volatile uint32_t gSystemSleeping = 0;
static volatile uint32_t *pSystemSleeping = &gSystemSleeping;
#define sheng_system_sleeping (*pSystemSleeping)
static bool gPanelBlanked = false;
static uint64_t gNextDisplayId = 0;
static uint64_t gBlankIntentOwner = 0;
static uint64_t gBlankIntentEpoch = 0;
static uint64_t gAwakeStandbyEpoch = 0;
static bool gBlankIntentStandbyOff = false;
static bool gPhysicalStandbyOff = false;
static bool gStandbyEntryPending = false;
static uint32_t gPhysicalWakeInFlight = 0;
static uint32_t gActiveGpuPresenters = 0;
static inline bool standbyHardwareBarriersActive() {
    return __atomic_load_n(&gPhysicalWakeInFlight, __ATOMIC_SEQ_CST) != 0u;
}
static std::mutex gTimelineMtx;
static std::vector<std::string> gTimeline;
static void noteTimeline(const char *ev) {
    std::lock_guard<std::mutex> lg(gTimelineMtx);
    gTimeline.emplace_back(ev);
}
static void standbySpinWait();

static IOWorkLoop *gActiveLoop = nullptr;
static std::atomic<unsigned> gNotifyTrueCalls{0}, gNotifyFalseCalls{0}, gWaitAwakeCalls{0};
static std::atomic<bool> gWaitAwakeReturn{true};
static std::atomic<bool> gMmioReadyReturn{true};
static std::function<bool()> gWaitAwakeHook;
static std::function<void(bool)> gNotifyHook;

static void sheng_display_standby_notify_fn(bool off) {
    // Must hold gStandbyNotifyLock, NEVER spinlocks!
    assert((tLockMask & kBitStandbyLck) != 0u);
    assert((tLockMask & (kBitBlankSpin | kBitLifeSpin)) == 0u);
    if (off) gNotifyTrueCalls.fetch_add(1, std::memory_order_acq_rel);
    else gNotifyFalseCalls.fetch_add(1, std::memory_order_acq_rel);
    if (gNotifyHook) gNotifyHook(off);
}
static bool sheng_display_standby_mmio_ready_fn() {
    return gMmioReadyReturn.load(std::memory_order_acquire);
}
static bool sheng_display_standby_wait_awake_fn() {
    // CRITICAL INVARIANT: wait_awake() MUST run strictly OFF workLoopGate and holding ZERO locks!
    assert(tLockMask == 0u && "wait_awake() called while holding a lock!");
    assert((!gActiveLoop || !gActiveLoop->inGate()) && "wait_awake() called on workLoopGate!");
    gWaitAwakeCalls.fetch_add(1, std::memory_order_acq_rel);
    if (gWaitAwakeHook) return gWaitAwakeHook();
    return gWaitAwakeReturn.load(std::memory_order_acquire);
}
static void (*pStandbyNotify)(bool) = sheng_display_standby_notify_fn;
static bool (*pStandbyMmioReady)(void) = nullptr;
static bool (*pStandbyWaitAwake)(void) = sheng_display_standby_wait_awake_fn;
#define sheng_display_standby_notify (*pStandbyNotify)
#define sheng_display_standby_mmio_ready (*pStandbyMmioReady)
#define sheng_display_standby_wait_awake (*pStandbyWaitAwake)

static bool native_gop_gpu_withdraw_fn(IOService *presenter, void *display);
static bool (*pGopWithdraw)(IOService *, void *) = native_gop_gpu_withdraw_fn;
#define native_gop_gpu_withdraw (*pGopWithdraw)

static void (*pAdrenoRegWake)(void (*)(void *), void *) = nullptr;
static void (*pDpuSetSlot)(unsigned, uint64_t) = nullptr;
#define native_adreno_register_display_wake (*pAdrenoRegWake)
#define native_dpu_set_scanout_slot (*pDpuSetSlot)

static std::atomic<uint64_t> native_legacy_early_failures{0};
static std::atomic<uint64_t> gTransferSuccesses{0}, gGpuFallbacks{0};
static void native_legacy_transfer_observed(IOReturn st, const void *, uint64_t) {
    if (st == kIOReturnSuccess) gTransferSuccesses.fetch_add(1);
}
static void native_legacy_gpu_fallback_observed(int) { gGpuFallbacks.fetch_add(1); }
static void native_legacy_pm_observed(unsigned, IOReturn, unsigned long) {}
struct Phase1Write { Phase1Write() {} ~Phase1Write() {} };
static void obsInc(unsigned) {}

static const NativeDpuBackendOps *gDpuBackendOps = nullptr;
class NativeLegacyDisplay;
static NativeLegacyDisplay *gDirectDisplay = nullptr;
static IOLock *gSnapshotLock = nullptr;

// Presenter stats globals.
static volatile uint64_t native_gop_gpu_offers = 0, native_gop_gpu_completions = 0;
static volatile uint64_t native_gop_gpu_failures = 0, native_gop_gpu_abandoned = 0;
static volatile uint64_t native_gop_wait_stats[7] = {};
static volatile uint64_t native_gop_wait_ring[64][3] = {};
static volatile uint32_t native_gop_wait_ring_count = 0;
static volatile uint32_t native_gop_wait_reasons[4] = {};

static bool native_legacy_gpu_offer_admit(void *display);
static void native_legacy_gpu_bind(void *display, IOService *presenter);
static void native_legacy_gpu_delivered(void *display);
static void native_legacy_gpu_complete(void *display, int status);

class NativeGOPClient {};
class NativeGOPPresenter : public IOService {
public:
    IOLock *gate = nullptr;
    bool online = true;
    bool gpuMode = true, gpuClient = false;
    NativeGOPClient *gpuConnection = nullptr;
    struct {
        bool offered, delivered;
        uint64_t sequence;
        void *display;
        IOMemoryDescriptor *memory;
        IOMemoryMap *map;
        uint64_t stride;
        uint32_t width, height, format;
        task_t task;
    } swap = {};
    uint64_t swapSequence = 0;
    struct Kept { IOMemoryDescriptor *memory; IOMemoryMap *map; task_t task; uint32_t id; uint64_t used; };
    static constexpr unsigned kKept = 6;
    Kept kept[kKept] = {};
    uint32_t keptId = 0;
    uint64_t keptUse = 0;
    NativeGOPPresenter() {
        gate = IOLockAlloc();
        gate->rankBit = kBitPresenter;
    }
    ~NativeGOPPresenter() override {
        if (gate) { IOLockFree(gate); gate = nullptr; }
    }
    bool offer(void *display, IOMemoryDescriptor *memory, uint64_t stride, uint32_t width, uint32_t height, uint32_t format);
    bool withdraw(void *display);
    IOReturn waitSwap(task_t task, uint64_t timeoutMs, NGPSwap *out, NativeGOPClient *client = nullptr);
    IOReturn completeSwap(uint64_t sequence, int status);
    void failSwapLocked(IOReturn status, bool withdrawn = false);
    void abandonSwap(NativeGOPClient *client = nullptr);
};

class IOMobileFramebufferLegacy : public IOService {
public:
    std::atomic<unsigned> pmStopCalls{0}, ackCalls{0}, baseStopCalls{0};
    std::function<IOReturn()> ackHook;
    virtual IOReturn setPowerState(unsigned long, IOService *) { return kIOReturnSuccess; }
    virtual void stop(IOService *) { baseStopCalls.fetch_add(1); }
    void PMstop() {
        assert(tLockMask == 0u && "PMstop() called while holding lock!");
        assert((!gActiveLoop || !gActiveLoop->inGate()) && "PMstop() called on workLoopGate!");
        noteTimeline("pmStop");
        pmStopCalls.fetch_add(1);
    }
    IOReturn acknowledgeSetPowerState() {
        assert(tLockMask == 0u && "acknowledgeSetPowerState() called while holding lock!");
        assert((!gActiveLoop || !gActiveLoop->inGate()) && "acknowledgeSetPowerState() called on workLoopGate!");
        noteTimeline("ack");
        ackCalls.fetch_add(1);
        return ackHook ? ackHook() : kIOReturnSuccess;
    }
};

class NativeLegacyDisplay : public IOMobileFramebufferLegacy {
public:
    IOWorkLoop *loop = nullptr;
    IOMemoryMap *bootMapping = nullptr;
    bool primary = true;
    bool logicalPM = true;
    bool transferred = false;
    bool shadowValid = false;
    bool gpuBypass = false;
    bool gpuBypassNext = false;
    bool gpuRetired = false;
    bool gpuPrevShadowValid = false;
    bool directOn = false;
    bool directBoot = true;
    bool backendActive = false;
    bool hasBackendLayout = false;
    bool phase1 = false;
    bool latchCoarseWake = false;
    bool fenceCaptured = false, fenceSlow = false, traceGpuComplete = false, timedKickDeferred = false;
    bool stagedReady = false;
    int pendingSlot = -1;
    uint32_t fenceTarget = 0, fenceTarget1 = 0, unconfirmedSlotMask = 0;
    uint64_t fenceSince = 0, vsyncPllAnchor = 0, measuredPeriod = 0, lastConfirmedLatchAbs = 0;
    uint64_t gpuLength = 0, vblankOwnerId = 0;
    const OriginalLegacySwapRequest *validated[8] = {};
    uint64_t validatedAt[8] = {}, validatedAtMach[8] = {}, traceRequestIds[8] = {};
    struct ConfirmedDeferred { const OriginalLegacySwapRequest *request; uint64_t confirmedTime; } confirmedDeferred[4] = {};
    const OriginalLegacySwapRequest *pendingReq = nullptr;
    const OriginalLegacySwapRequest *nextQueuedReq = nullptr;
    const OriginalLegacySwapRequest *latchRequest = nullptr;
    const OriginalLegacySwapRequest *stagedRequest = nullptr;
    const OriginalLegacySwapRequest *fenceFor = nullptr;
    const OriginalLegacySwapRequest *gpuRequest = nullptr;
    IOService *gpuPresenter = nullptr;
    bool gpuDelivered = false;
    bool hasActiveGpuPresenter() const {
        return gpuPresenter != nullptr || __atomic_load_n(&gActiveGpuPresenters, __ATOMIC_SEQ_CST) != 0u;
    }
    void addValidated(const OriginalLegacySwapRequest *r) { validated[0] = r; }
    IOTimerEventSource *latchTimer = nullptr;
    IOTimerEventSource *fenceTimer = nullptr;
    IOInterruptEventSource *fenceWakeSource = nullptr;
    struct Taken { const OriginalLegacySwapRequest *request; uint64_t seq; } takenSwaps[8] = {};
    struct DirectSlot { OSObject *surface; IOMemoryDescriptor *memory; IOMemoryDescriptor *compMemory; };
    static constexpr unsigned kDirectSlots = 4;
    struct ValidatedPlan { bool blank; uint32_t background; };
    void mlStoreValidatedPlan(const OriginalLegacySwapRequest *, const ValidatedPlan &) {}
    struct MultiLayerState {
        static constexpr unsigned kPlanSlots = 32;
        static constexpr unsigned kMaxSlots = 12;
        DirectSlot slots[kMaxSlots] = {};
        int shownSlots[native_dpu::kMaxLayers] = {-1,-1,-1,-1};
        int curLayerState[native_dpu::kMaxLayers] = {};
        int nextLayerState[native_dpu::kMaxLayers] = {};
        int valLayerState[native_dpu::kMaxLayers] = {};
        uint32_t curBackground = 0, nextBackground = 0, valBackground = 0;
    };
    MultiLayerState *ml = nullptr;
    struct E1Snapshot {} pendingE1;
    native_timed_present::PeriodEstimator periodEst = {};
    native_display::ScanReturn scanReturn;
    native_display::SnapshotPin snapshotPin;
    std::atomic<unsigned> kickCalls{0}, latchCalls{0}, flipStagedCalls{0}, finishTransferCalls{0}, directToBootCalls{0};
    bool mlCopyValidatedPlan(const OriginalLegacySwapRequest *, ValidatedPlan *) const { return false; }
    IOInterruptState mlLock() const { return 0; }
    void mlUnlock(IOInterruptState) const {}
    void resetMultiLayerOnCancel() {}
    void mlClearAllSlotAnchors() {}
    void disarmFenceWatch() {}
    void clearStaged() { stagedRequest = nullptr; stagedReady = false; }
    void stopVsync() {}
    void directToBoot() { directToBootCalls.fetch_add(1); directBoot = true; }
    IOWorkLoop *getWorkLoop() const { return loop; }
    bool isValidated(const OriginalLegacySwapRequest *r) const {
        for (auto *e : validated) if (e && e == r) return true;
        return false;
    }
    const OriginalLegacySwapRequest *pendingSwapRequest() const { return pendingReq; }
    const OriginalLegacySwapRequest *queuedAfter(const OriginalLegacySwapRequest *r) const {
        return (r == pendingReq) ? nextQueuedReq : nullptr;
    }
    void latchTick() { latchCalls.fetch_add(1); }
    void flipStagedNow() { flipStagedCalls.fetch_add(1); }
    void kickSwapQueue() { kickCalls.fetch_add(1); }
    void finishTransfer(const OriginalLegacySwapRequest *, bool, uint64_t) {
        finishTransferCalls.fetch_add(1);
        transferred = false;
    }
    NativeLegacyDisplay() {
        // Zero-init all PM fields just like IOKit OSObject::operator new.
        displayId = 0; startupGen = 0; blankIntentSeq = 0;
        lifecycleLock = 0; lifecycleState = 0;
        primarySingletonClaimed = false; blankIntentRevoked = false;
        panelPowerOff = false; standbyRequested = false;
        displayAwakeConfirmed = false; notifyOnlyWakePending = false;
        wakePollArmed = false; wakePollAttempts = 0;
        latchSuspended = false; latchLateLogged = false; stopDetachPending = false;
        pmTransitionClosing = false;
        pmStopping = false; asyncStopPending = false;
        wakeTimer = nullptr; asyncStopCall = nullptr; deferredStopProvider = nullptr;
        standbyEntryCall = nullptr; standbyEntryInFlight = 0; standbyEntryGen = 0;
        standbyEntryEpoch = 0; standbyEntryThread = nullptr;
        pmOffWaiters = 0; pmOffPendingAcks = 0; pmOffAckEpoch = 0;
        pmWakeCall = nullptr; pmWakeInFlight = 0; pmWakeWaiters = 0;
        pmWakeGen = 0; pmWakeEpoch = 0; pmWakePendingAcks = 0; pmWakeAckEpoch = 0;
        pmActiveCalls = 0; pmReadyToAck = 0;
    }
    ~NativeLegacyDisplay() override {
        if (asyncStopCall) { thread_call_free(asyncStopCall); asyncStopCall = nullptr; }
        if (standbyEntryCall) { thread_call_free(standbyEntryCall); standbyEntryCall = nullptr; }
        if (pmWakeCall) { thread_call_free(pmWakeCall); pmWakeCall = nullptr; }
        if (primarySingletonClaimed) releasePrimarySingleton();
    }
#include "pm_methods.inc"
};

#include "pres_methods.inc"

static bool native_gop_gpu_withdraw_fn(IOService *presenter, void *display) {
    return native_gop_gpu_withdraw_impl(presenter, display);
}
static bool native_legacy_gpu_offer_admit(void *display) {
    return display && static_cast<NativeLegacyDisplay *>(display)->admitGpuOffer();
}
static void native_legacy_gpu_bind(void *display, IOService *presenter) {
    if (display && presenter) static_cast<NativeLegacyDisplay *>(display)->bindGpuPresenter(presenter);
}
static void native_legacy_gpu_delivered(void *display) {
    if (display) static_cast<NativeLegacyDisplay *>(display)->markGpuDelivered();
}
static void native_legacy_gpu_complete(void *display, int status) {
    if (display) static_cast<NativeLegacyDisplay *>(display)->gpuComplete(status);
}

static void resetGlobals() {
    native_legacy_panel_off = 0;
    sheng_system_sleeping = 0;
    gPanelBlanked = false;
    gBlankIntentOwner = 0;
    gBlankIntentStandbyOff = false;
    gPhysicalStandbyOff = false;
    gStandbyEntryPending = false;
    gPhysicalWakeInFlight = 0;
    gActiveGpuPresenters = 0;
    gNotifyTrueCalls = 0;
    gNotifyFalseCalls = 0;
    gWaitAwakeCalls = 0;
    gWaitAwakeReturn = true;
    gMmioReadyReturn = true;
    pStandbyNotify = sheng_display_standby_notify_fn;
    pStandbyMmioReady = nullptr;
    pStandbyWaitAwake = sheng_display_standby_wait_awake_fn;
    gWaitAwakeHook = nullptr;
    gNotifyHook = nullptr;
    gOnStandbySpinWait = nullptr;
    {
        std::lock_guard<std::mutex> lg(gTimelineMtx);
        gTimeline.clear();
    }
    gTransferSuccesses = 0;
    gGpuFallbacks = 0;
    native_legacy_early_failures = 0;
}

static void initActiveDisplay(NativeLegacyDisplay &d, IOWorkLoop &wl, IOMemoryMap &bootMap, IOTimerEventSource &wt) {
    d.loop = &wl;
    gActiveLoop = &wl;
    d.bootMapping = &bootMap;
    bootMap.retain();
    d.wakeTimer = &wt;
    wt.retain();
    d.primary = true;
    d.logicalPM = true;
    assert(d.tryClaimPrimarySingleton());
    d.lifecycleState = NativeLegacyDisplay::kLifeActive;
}

int main() {
    // 1. On-gate waitDisplayAwake() MUST NOT invoke wait_awake() on workLoopGate:
    //    offloads to pmWakeCall off-gate, returns Deferred, then resumes pending swap on wake.
    {
        resetGlobals();
        IOWorkLoop wl;
        IOMemoryMap bootMap;
        IOTimerEventSource wt;
        NativeLegacyDisplay d;
        initActiveDisplay(d, wl, bootMap, wt);
        OriginalLegacySwapRequest req{};
        d.pendingReq = &req;
        d.displayAwakeConfirmed = false;
        gPhysicalStandbyOff = true;

        // Hold pmWakeCall so wakePollArmed can be inspected deterministically without racing (M9).
        assert(d.ensurePmCalloutsAllocated());
        {
            std::lock_guard<std::mutex> lg(d.pmWakeCall->mtx);
            d.pmWakeCall->manualHold = true;
        }
        NativeLegacyDisplay::WakeStatus ws = NativeLegacyDisplay::WakeStatus::Failed;
        wl.runAction([](OSObject *o, void *out, void *, void *, void *) -> IOReturn {
            auto *disp = static_cast<NativeLegacyDisplay *>(o);
            *static_cast<NativeLegacyDisplay::WakeStatus *>(out) = disp->waitDisplayAwake();
            assert(disp->wakePollArmed);
            return kIOReturnSuccess;
        }, &d, &ws);
        assert(ws == NativeLegacyDisplay::WakeStatus::Deferred);
        assert(wt.setCalls.load() >= 1);
        {
            std::lock_guard<std::mutex> lg(d.pmWakeCall->mtx);
            d.pmWakeCall->manualHold = false;
        }
        d.pmWakeCall->cv.notify_all();
        waitCallIdle(d.pmWakeCall);
        assert(gWaitAwakeCalls.load() == 1);
        wl.runAction([](OSObject *o, void *, void *, void *, void *) -> IOReturn {
            auto *disp = static_cast<NativeLegacyDisplay *>(o);
            assert(disp->displayAwakeConfirmed && !gPhysicalStandbyOff && !disp->wakePollArmed);
            return kIOReturnSuccess;
        }, &d);
        assert(d.kickCalls.load() == 1);

        // 2. Fast path: already confirmed awake returns Ready on-gate with ZERO additional wait_awake() calls.
        wl.runAction([](OSObject *o, void *out, void *, void *, void *) -> IOReturn {
            *static_cast<NativeLegacyDisplay::WakeStatus *>(out) =
                static_cast<NativeLegacyDisplay *>(o)->waitDisplayAwake();
            return kIOReturnSuccess;
        }, &d, &ws);
        assert(ws == NativeLegacyDisplay::WakeStatus::Ready);
        assert(gWaitAwakeCalls.load() == 1);

        // 3. System sleep blocks waitDisplayAwake() and displayMmioReady() without calling wait_awake().
        sheng_system_sleeping = 1;
        assert(!d.displayMmioReady());
        wl.runAction([](OSObject *o, void *out, void *, void *, void *) -> IOReturn {
            *static_cast<NativeLegacyDisplay::WakeStatus *>(out) =
                static_cast<NativeLegacyDisplay *>(o)->waitDisplayAwake();
            return kIOReturnSuccess;
        }, &d, &ws);
        assert(ws == NativeLegacyDisplay::WakeStatus::Failed);
        assert(gWaitAwakeCalls.load() == 1);
        sheng_system_sleeping = 0;

        // 3b. When sheng_display_standby_mmio_ready is linked and returns false, fast path MUST NOT
        //     return Ready; waitDisplayAwake() defers off-gate instead.
        pStandbyMmioReady = sheng_display_standby_mmio_ready_fn;
        gMmioReadyReturn = false;
        assert(!d.displayMmioReady());
        wl.runAction([](OSObject *o, void *out, void *, void *, void *) -> IOReturn {
            *static_cast<NativeLegacyDisplay::WakeStatus *>(out) =
                static_cast<NativeLegacyDisplay *>(o)->waitDisplayAwake();
            return kIOReturnSuccess;
        }, &d, &ws);
        assert(ws == NativeLegacyDisplay::WakeStatus::Deferred);
        waitCallIdle(d.pmWakeCall);
        assert(gWaitAwakeCalls.load() == 2);
        gMmioReadyReturn = true;
        assert(d.displayMmioReady());
        pStandbyMmioReady = nullptr;

        d.stop(nullptr);
        assert(d.pmStopCalls.load() == 1);
        assert(d.refs.load() == 1);
    }

    // 4. Multi-threaded concurrency: PM-off (setPowerState(0)) during in-flight off-gate wait_awake()
    //    MUST NOT call sheng_display_standby_notify(true) while wait_awake() is running, MUST release
    //    workLoopGate & gStandbyNotifyLock while waiting, and stale wake completion MUST NOT clobber standby-off!
    {
        resetGlobals();
        IOWorkLoop wl;
        IOMemoryMap bootMap;
        IOTimerEventSource wt;
        NativeLegacyDisplay d;
        initActiveDisplay(d, wl, bootMap, wt);
        d.displayAwakeConfirmed = false;
        gPhysicalStandbyOff = true;

        std::mutex syncMtx;
        std::condition_variable syncCv;
        bool inWaitAwake = false;
        bool releaseWaitAwake = false;
        gWaitAwakeHook = [&]() {
            std::unique_lock<std::mutex> ul(syncMtx);
            inWaitAwake = true;
            syncCv.notify_all();
            syncCv.wait(ul, [&]() { return releaseWaitAwake; });
            return true;
        };

        // Trigger off-gate wake from workLoop.
        wl.runAction([](OSObject *o, void *, void *, void *, void *) -> IOReturn {
            assert(static_cast<NativeLegacyDisplay *>(o)->waitDisplayAwake() == NativeLegacyDisplay::WakeStatus::Deferred);
            return kIOReturnSuccess;
        }, &d);
        {
            std::unique_lock<std::mutex> ul(syncMtx);
            syncCv.wait(ul, [&]() { return inWaitAwake; });
        }
        assert(__atomic_load_n(&gPhysicalWakeInFlight, __ATOMIC_SEQ_CST) == 1u);

        // Launch off-gate setPowerState(0) while wait_awake() is paused in-flight,
        // using a deterministic rendezvous inside standbySpinWait() instead of sleeping (M9).
        std::mutex spinMtx;
        std::condition_variable spinCv;
        bool pmOffWaiting = false;
        gOnStandbySpinWait = [&]() {
            std::lock_guard<std::mutex> lg(spinMtx);
            if (!pmOffWaiting && __atomic_load_n(&gPhysicalWakeInFlight, __ATOMIC_SEQ_CST) != 0u) {
                pmOffWaiting = true;
                spinCv.notify_all();
            }
        };
        std::atomic<bool> pmOffDone{false};
        std::thread pmOffThread([&]() {
            assert(d.setPowerState(0, nullptr) == kIOReturnSuccess);
            pmOffDone.store(true, std::memory_order_release);
        });
        {
            std::unique_lock<std::mutex> ul(spinMtx);
            spinCv.wait(ul, [&]() { return pmOffWaiting; });
        }
        gOnStandbySpinWait = nullptr;
        assert(!pmOffDone.load(std::memory_order_acquire));
        assert(gNotifyTrueCalls.load() == 0 && "standby_notify(true) fired while wait_awake() still in-flight!");
        // Verify workLoopGate is NOT held by pmOffThread while waiting!
        bool gateFree = false;
        wl.runAction([](OSObject *, void *f, void *, void *, void *) -> IOReturn {
            *static_cast<bool *>(f) = true;
            return kIOReturnSuccess;
        }, &d, &gateFree);
        assert(gateFree);

        // Release wait_awake() -> both wake worker and pmOffThread finish cleanly; standby-off wins!
        {
            std::lock_guard<std::mutex> lg(syncMtx);
            releaseWaitAwake = true;
        }
        syncCv.notify_all();
        pmOffThread.join();
        waitCallIdle(d.pmWakeCall);
        assert(pmOffDone.load());
        assert(gNotifyTrueCalls.load() == 1);
        assert(d.panelPowerOff && d.standbyRequested && gPhysicalStandbyOff && !d.displayAwakeConfirmed);
        assert(native_legacy_panel_off == 1u);

        d.stop(nullptr);
        assert(d.refs.load() == 1);
    }

    // 5. Gated setPowerState(0) during in-flight wait_awake() returns kPmAsyncAckUs without blocking gate,
    //    and delivers acknowledgeSetPowerState() off-gate once wait_awake() completes & standby-off commits.
    {
        resetGlobals();
        IOWorkLoop wl;
        IOMemoryMap bootMap;
        IOTimerEventSource wt;
        NativeLegacyDisplay d;
        initActiveDisplay(d, wl, bootMap, wt);
        d.displayAwakeConfirmed = false;
        gPhysicalStandbyOff = true;

        std::mutex syncMtx;
        std::condition_variable syncCv;
        bool inWaitAwake = false, releaseWaitAwake = false;
        gWaitAwakeHook = [&]() {
            std::unique_lock<std::mutex> ul(syncMtx);
            inWaitAwake = true;
            syncCv.notify_all();
            syncCv.wait(ul, [&]() { return releaseWaitAwake; });
            return true;
        };

        wl.runAction([](OSObject *o, void *, void *, void *, void *) -> IOReturn {
            assert(static_cast<NativeLegacyDisplay *>(o)->waitDisplayAwake() == NativeLegacyDisplay::WakeStatus::Deferred);
            return kIOReturnSuccess;
        }, &d);
        {
            std::unique_lock<std::mutex> ul(syncMtx);
            syncCv.wait(ul, [&]() { return inWaitAwake; });
        }

        // Gated PM-off returns kPmAsyncAckUs immediately!
        IOReturn pmRes = 0;
        wl.runAction([](OSObject *o, void *r, void *, void *, void *) -> IOReturn {
            *static_cast<IOReturn *>(r) = static_cast<NativeLegacyDisplay *>(o)->setPowerState(0, nullptr);
            return kIOReturnSuccess;
        }, &d, &pmRes);
        assert(pmRes == NativeLegacyDisplay::kPmAsyncAckUs);
        assert(gNotifyTrueCalls.load() == 0);
        assert(d.ackCalls.load() == 0);

        {
            std::lock_guard<std::mutex> lg(syncMtx);
            releaseWaitAwake = true;
        }
        syncCv.notify_all();
        waitCallIdle(d.pmWakeCall);
        waitCallIdle(d.standbyEntryCall);
        assert(gNotifyTrueCalls.load() == 1);
        assert(d.ackCalls.load() == 1);
        assert(gPhysicalStandbyOff && d.panelPowerOff);

        // 6. Gated setPowerState(1) requiring physical wake returns kPmAsyncAckUs and acks off-gate after wait_awake().
        gWaitAwakeHook = nullptr;
        gWaitAwakeReturn = true;
        wl.runAction([](OSObject *o, void *r, void *, void *, void *) -> IOReturn {
            *static_cast<IOReturn *>(r) = static_cast<NativeLegacyDisplay *>(o)->setPowerState(1, nullptr);
            return kIOReturnSuccess;
        }, &d, &pmRes);
        assert(pmRes == NativeLegacyDisplay::kPmAsyncAckUs);
        waitCallIdle(d.pmWakeCall);
        assert(d.ackCalls.load() == 2);
        assert(!d.panelPowerOff && !d.standbyRequested && !gPhysicalStandbyOff && d.displayAwakeConfirmed);

        d.stop(nullptr);
        assert(d.refs.load() == 1);
    }

    // 7. PM-on superseding pending gated PM-off promotes and flushes superseded ack without leaking.
    {
        resetGlobals();
        IOWorkLoop wl;
        IOMemoryMap bootMap;
        IOTimerEventSource wt;
        NativeLegacyDisplay d;
        initActiveDisplay(d, wl, bootMap, wt);
        // Simulate an in-flight wake barrier so gated PM-off returns async ack.
        __atomic_store_n(&gPhysicalWakeInFlight, 1u, __ATOMIC_SEQ_CST);
        d.ensurePmCalloutsAllocated();
        {
            std::lock_guard<std::mutex> lg(d.standbyEntryCall->mtx);
            d.standbyEntryCall->manualHold = true;
        }
        IOReturn pmOffRes = 0;
        wl.runAction([](OSObject *o, void *r, void *, void *, void *) -> IOReturn {
            *static_cast<IOReturn *>(r) = static_cast<NativeLegacyDisplay *>(o)->setPowerState(0, nullptr);
            return kIOReturnSuccess;
        }, &d, &pmOffRes);
        assert(pmOffRes == NativeLegacyDisplay::kPmAsyncAckUs);
        assert(d.ackCalls.load() == 0);

        // Release barrier and issue off-gate PM-on before standbyEntryCall runs -> promotes & flushes the superseded PM-off ack!
        __atomic_store_n(&gPhysicalWakeInFlight, 0u, __ATOMIC_SEQ_CST);
        assert(d.setPowerState(1, nullptr) == kIOReturnSuccess);
        {
            std::lock_guard<std::mutex> lg(d.standbyEntryCall->mtx);
            d.standbyEntryCall->manualHold = false;
        }
        d.standbyEntryCall->cv.notify_all();
        waitCallIdle(d.standbyEntryCall);
        assert(d.ackCalls.load() == 1);
        assert(!d.panelPowerOff && !d.standbyRequested && d.displayAwakeConfirmed);
        d.stop(nullptr);
        assert(d.refs.load() == 1);
    }

    // 8. Blank-vs-unblank race (publishValidationBlankIntent + notifyStandbyIfStillBlanked) + PM-on while blanked.
    {
        resetGlobals();
        IOWorkLoop wl;
        IOMemoryMap bootMap;
        IOTimerEventSource wt;
        NativeLegacyDisplay d;
        initActiveDisplay(d, wl, bootMap, wt);
        OriginalLegacySwapRequest blankReq{}, activeReq{};
        int fakeSurf = 1;
        void *surfPtr = &fakeSurf;
        std::memcpy(activeReq.raw + kRequestSurfaces, &surfPtr, sizeof(surfPtr));

        // 8a: Blank validated, then non-blank validated BEFORE blank completes -> blank completion MUST NOT enter standby.
        d.publishValidationBlankIntent(true);
        assert(gPanelBlanked && native_legacy_panel_off == 1u);
        d.publishValidationBlankIntent(false);
        assert(!gPanelBlanked && native_legacy_panel_off == 0u);
        wl.runAction([](OSObject *o, void *req, void *, void *, void *) -> IOReturn {
            static_cast<NativeLegacyDisplay *>(o)->notifyStandbyIfStillBlanked(
                static_cast<const OriginalLegacySwapRequest *>(req));
            return kIOReturnSuccess;
        }, &d, &blankReq);
        assert(!d.standbyRequested && gNotifyTrueCalls.load() == 0);

        // 8b: Blank validated with active successor already queued -> blank completion MUST NOT enter standby.
        d.publishValidationBlankIntent(true);
        d.validated[0] = &blankReq;
        d.validated[1] = &activeReq;
        d.pendingReq = &blankReq;
        d.nextQueuedReq = &activeReq;
        wl.runAction([](OSObject *o, void *req, void *, void *, void *) -> IOReturn {
            static_cast<NativeLegacyDisplay *>(o)->notifyStandbyIfStillBlanked(
                static_cast<const OriginalLegacySwapRequest *>(req));
            return kIOReturnSuccess;
        }, &d, &blankReq);
        assert(!d.standbyRequested && gNotifyTrueCalls.load() == 0);

        // 8c: Blank validated with NO successor -> blank completion enters standby cleanly.
        d.nextQueuedReq = nullptr;
        wl.runAction([](OSObject *o, void *req, void *, void *, void *) -> IOReturn {
            static_cast<NativeLegacyDisplay *>(o)->notifyStandbyIfStillBlanked(
                static_cast<const OriginalLegacySwapRequest *>(req));
            return kIOReturnSuccess;
        }, &d, &blankReq);
        assert(d.standbyRequested && gPhysicalStandbyOff && gNotifyTrueCalls.load() == 1);

        // 8d: setPowerState(0) then setPowerState(1) while gPanelBlanked == true MUST keep panel off/blanked!
        assert(d.setPowerState(0, nullptr) == kIOReturnSuccess);
        const unsigned wakeBefore = gWaitAwakeCalls.load();
        assert(d.setPowerState(1, nullptr) == kIOReturnSuccess);
        assert(!d.panelPowerOff && gPanelBlanked && native_legacy_panel_off == 1u && gWaitAwakeCalls.load() == wakeBefore);

        d.stop(nullptr);
        assert(d.refs.load() == 1);
    }

    // 9. Transient wait_awake() failure arms wakePollArmed without recursively respawning pmWakeCall,
    //    and wakePollTick() respects the kMaxWakePollAttempts retry cap with a pending latch (M1/M9).
    {
        resetGlobals();
        IOWorkLoop wl;
        IOMemoryMap bootMap;
        IOTimerEventSource wt;
        NativeLegacyDisplay d;
        initActiveDisplay(d, wl, bootMap, wt);
        OriginalLegacySwapRequest pendingLatchReq{};
        d.latchRequest = &pendingLatchReq;
        d.displayAwakeConfirmed = false;
        gPhysicalStandbyOff = true;
        gWaitAwakeReturn = false;

        wl.runAction([](OSObject *o, void *, void *, void *, void *) -> IOReturn {
            assert(static_cast<NativeLegacyDisplay *>(o)->waitDisplayAwake() == NativeLegacyDisplay::WakeStatus::Deferred);
            return kIOReturnSuccess;
        }, &d);
        waitCallIdle(d.pmWakeCall);
        assert(gWaitAwakeCalls.load() == 1);
        wl.runAction([](OSObject *o, void *, void *, void *, void *) -> IOReturn {
            auto *disp = static_cast<NativeLegacyDisplay *>(o);
            assert(!disp->displayAwakeConfirmed && disp->wakePollArmed && gPhysicalStandbyOff);
            assert(disp->wakePollAttempts == 1u);
            // Exhaust retry cap: next wakePollTick() MUST stop re-arming instead of spinning forever.
            disp->wakePollAttempts = NativeLegacyDisplay::kMaxWakePollAttempts;
            disp->wakePollTick();
            assert(!disp->wakePollArmed);
            return kIOReturnSuccess;
        }, &d);

        d.stop(nullptr);
        assert(d.refs.load() == 1);
    }

    // 10. Reentrant stop() triggered from acknowledgeSetPowerState() defers cleanly to asyncStopCall,
    //     and ordered timeline proves all acks complete BEFORE PMstop() (M9).
    {
        resetGlobals();
        IOWorkLoop wl;
        IOMemoryMap bootMap;
        IOTimerEventSource wt;
        NativeLegacyDisplay d;
        initActiveDisplay(d, wl, bootMap, wt);
        d.ensurePmCalloutsAllocated();
        d.pmReadyToAck = 1;
        bool triggeredStop = false;
        d.ackHook = [&]() -> IOReturn {
            if (!triggeredStop) {
                triggeredStop = true;
                wl.runAction([](OSObject *o, void *, void *, void *, void *) -> IOReturn {
                    static_cast<NativeLegacyDisplay *>(o)->stop(nullptr);
                    return kIOReturnSuccess;
                }, &d);
            }
            return kIOReturnSuccess;
        };
        d.flushReadyPmAcksOffGate();
        waitCallIdle(d.asyncStopCall);
        assert(triggeredStop && d.ackCalls.load() == 1 && d.pmStopCalls.load() == 1);
        {
            std::lock_guard<std::mutex> lg(gTimelineMtx);
            assert(gTimeline.size() == 2 && gTimeline[0] == "ack" && gTimeline[1] == "pmStop");
        }
        assert(d.lifecycleState == NativeLegacyDisplay::kLifeStopped && d.refs.load() == 1);
    }

    // 10b. B1: post-revoke setPowerState(0) arriving while stop() is between revoke and pmStopping
    //      MUST be admitted, record gStandbyEntryPending + pmOffPendingAcks, commit physical standby,
    //      and ack BEFORE PMstop(). Also tests M4 ack retry on transient kIOReturnNoMemory.
    {
        resetGlobals();
        IOWorkLoop wl;
        IOMemoryMap bootMap;
        IOTimerEventSource wt;
        NativeLegacyDisplay d;
        initActiveDisplay(d, wl, bootMap, wt);
        d.ensurePmCalloutsAllocated();
        // Simulate stop() having set kLifeStopping + pmTransitionClosing=true + blankIntentRevoked=true
        // while keeping PmCallGuard open (pmStopping==false) just before final PM drain:
        d.lifecycleState = NativeLegacyDisplay::kLifeStopping;
        d.pmTransitionClosing = true;
        d.blankIntentRevoked = true;
        assert(d.setPowerState(0, nullptr) == NativeLegacyDisplay::kPmAsyncAckUs);
        assert(gStandbyEntryPending && d.pmOffPendingAcks == 1u);
        // Inject transient kIOReturnNoMemory on first ack attempt (M4): debt MUST be restored & retried!
        unsigned ackAttempt = 0;
        d.ackHook = [&]() -> IOReturn {
            return (++ackAttempt == 1) ? kIOReturnNoMemory : kIOReturnSuccess;
        };
        {
            StandbySpinGuard lguard(d.lifecycleLock);
            d.promotePmAcksLocked(d.pmOffPendingAcks);
        }
        d.flushReadyPmAcksOffGate();
        assert(ackAttempt == 2 && d.pmReadyToAck == 0u);
        d.ackHook = nullptr;
        d.blankIntentRevoked = false;
        d.lifecycleState = NativeLegacyDisplay::kLifeActive;
        d.pmTransitionClosing = false;
        d.stop(nullptr);
        assert(d.pmStopCalls.load() == 1 && d.refs.load() == 1);
    }

    // 10c. B2: stop() while asleep/unready with backendActive MUST NOT invoke ops->stop() MMIO and
    //      MUST retain occupied ml->slots[] descriptors pinned (stopDetachPending == true).
    {
        resetGlobals();
        IOWorkLoop wl;
        IOMemoryMap bootMap;
        IOTimerEventSource wt;
        NativeLegacyDisplay d;
        initActiveDisplay(d, wl, bootMap, wt);
        static unsigned backendStopCalls = 0;
        backendStopCalls = 0;
        NativeDpuBackendOps ops{};
        ops.stop = [](void *) { ++backendStopCalls; };
        gDpuBackendOps = &ops;
        d.backendActive = true;
        d.directBoot = false;
        d.panelPowerOff = true;
        d.standbyRequested = true;
        NativeLegacyDisplay::MultiLayerState fakeMl{};
        IOMemoryDescriptor liveMem;
        liveMem.prepared.store(1);
        OSObject liveSurf;
        liveSurf.retain();
        liveMem.retain();
        fakeMl.slots[0] = {&liveSurf, &liveMem, nullptr};
        d.ml = &fakeMl;
        d.stop(nullptr);
        assert(backendStopCalls == 0);
        assert(d.stopDetachPending && d.backendActive);
        assert(liveMem.prepared.load() == 1 && liveMem.refs.load() == 2 && liveSurf.refs.load() == 2);
        d.ml = nullptr;
        gDpuBackendOps = nullptr;
        liveMem.complete();
        liveMem.release();
        liveSurf.release();
        assert(d.refs.load() == 1);
    }

    // 10d. M2: gPhysicalStandbyOff MUST persist across singleton turnover until explicit wake!
    {
        resetGlobals();
        IOWorkLoop wl;
        IOMemoryMap bootMap;
        IOTimerEventSource wt;
        {
            NativeLegacyDisplay d1;
            initActiveDisplay(d1, wl, bootMap, wt);
            assert(d1.setPowerState(0, nullptr) == kIOReturnSuccess);
            assert(gPhysicalStandbyOff);
            d1.stop(nullptr);
        }
        assert(gPhysicalStandbyOff);
        NativeLegacyDisplay d2;
        initActiveDisplay(d2, wl, bootMap, wt);
        assert(gPhysicalStandbyOff && !d2.displayAwakeConfirmed);
        d2.stop(nullptr);
        assert(d2.refs.load() == 1);
    }

    // 10e. M3: PM-on with a queued non-blank swap overrides a later black frame's gPanelBlanked=true!
    {
        resetGlobals();
        IOWorkLoop wl;
        IOMemoryMap bootMap;
        IOTimerEventSource wt;
        NativeLegacyDisplay d;
        initActiveDisplay(d, wl, bootMap, wt);
        OriginalLegacySwapRequest activeReq{};
        int fakeSurf = 1;
        void *surfPtr = &fakeSurf;
        std::memcpy(activeReq.raw + kRequestSurfaces, &surfPtr, sizeof(surfPtr));
        d.validated[0] = &activeReq;
        d.pendingReq = &activeReq;
        assert(d.publishValidationBlankIntent(true, true, nullptr, nullptr));
        assert(gPanelBlanked);
        assert(d.setPowerState(0, nullptr) == kIOReturnSuccess);
        assert(d.setPowerState(1, nullptr) == kIOReturnSuccess);
        assert(!gPanelBlanked && native_legacy_panel_off == 0u && d.displayAwakeConfirmed);
        // M5: publishValidationBlankIntent() after revoke MUST return false and NOT store a stale request!
        OriginalLegacySwapRequest staleReq{};
        d.validated[0] = nullptr;
        d.blankIntentRevoked = true;
        assert(!d.publishValidationBlankIntent(false, true, &staleReq, nullptr));
        assert(d.validated[0] == nullptr);
        d.blankIntentRevoked = false;
        d.stop(nullptr);
        assert(d.refs.load() == 1);
    }

    // 11-16. Real NativeGOPPresenter + NativeLegacyDisplay GOP copy protection end-to-end!
    {
        resetGlobals();
        IOWorkLoop wl;
        IOMemoryMap bootMap;
        IOTimerEventSource wt;
        NativeLegacyDisplay d;
        initActiveDisplay(d, wl, bootMap, wt);
        NativeGOPPresenter pres;
        NativeGOPClient primaryClient, secondaryClient;
        TaskObj clientTask;
        IOMemoryDescriptor surfMem;
        OriginalLegacySwapRequest req1{}, req2{};

        // 11. admitGpuOffer() rejects when sleeping or powered off.
        sheng_system_sleeping = 1;
        assert(!d.admitGpuOffer());
        sheng_system_sleeping = 0;
        d.panelPowerOff = true;
        assert(!d.admitGpuOffer());
        d.panelPowerOff = false;
        assert(d.admitGpuOffer());

        // 12. Pre-delivery cancellation: withdraw() returns true even if waitSwap() is mid-mapping off-gate;
        //     waitSwap() sees !swap.offered on re-entry and returns kIOReturnTimeout without touching display!
        pres.gpuClient = true;
        pres.gpuConnection = &primaryClient;
        d.gpuRequest = &req1;
        d.transferred = true;
        const int dispRefsBefore = d.refs.load();
        const int presRefsBefore = pres.refs.load();
        struct OfferCtx { NativeGOPPresenter *p; IOMemoryDescriptor *m; } octx{&pres, &surfMem};
        wl.runAction([](OSObject *o, void *ctx, void *, void *, void *) -> IOReturn {
            auto *oc = static_cast<OfferCtx *>(ctx);
            assert(oc->p->offer(o, oc->m, 4096, 64, 16, NGP_BGRX8888));
            return kIOReturnSuccess;
        }, &d, &octx);
        assert(d.gpuPresenter == &pres);
        assert(d.refs.load() == dispRefsBefore + 1);
        assert(pres.refs.load() == presRefsBefore + 1);
        assert(!d.admitGpuOffer()); // cannot admit second offer while gpuPresenter bound!

        std::mutex mapMtx;
        std::condition_variable mapCv;
        bool inMap = false, releaseMap = false;
        surfMem.mapHook = [&](task_t) -> IOMemoryMap * {
            std::unique_lock<std::mutex> ul(mapMtx);
            inMap = true;
            mapCv.notify_all();
            mapCv.wait(ul, [&]() { return releaseMap; });
            return nullptr; // Simulate mapping failure racing with withdrawal -> withdrawal MUST win!
        };
        IOReturn waitRes = kIOReturnSuccess;
        NGPSwap outSwap{};
        std::thread waitThread([&]() {
            waitRes = pres.waitSwap(&clientTask, 500, &outSwap, &primaryClient);
        });
        {
            std::unique_lock<std::mutex> ul(mapMtx);
            mapCv.wait(ul, [&]() { return inMap; });
        }
        // Cancel on display workLoop BEFORE swap.map is published -> withdraw returns true
        // and undelivered withdrawal restores prior shadowValid (m2)!
        d.shadowValid = false;
        d.gpuPrevShadowValid = true;
        wl.runAction([](OSObject *o, void *, void *, void *, void *) -> IOReturn {
            static_cast<NativeLegacyDisplay *>(o)->cancelGpuSwap();
            return kIOReturnSuccess;
        }, &d);
        assert(d.gpuPresenter == nullptr && d.gpuRequest == nullptr && d.shadowValid);
        assert(d.refs.load() == dispRefsBefore && pres.refs.load() == presRefsBefore);
        {
            std::lock_guard<std::mutex> lg(mapMtx);
            releaseMap = true;
        }
        mapCv.notify_all();
        waitThread.join();
        assert(waitRes == kIOReturnTimeout);
        assert(d.refs.load() == dispRefsBefore && pres.refs.load() == presRefsBefore);
        surfMem.mapHook = nullptr;

        // 13. Post-delivery cancellation (live task): withdraw() returns false -> gpuPresenter stays bound
        //     protecting bootMapping; late completeSwap() releases gpuPresenter + display ref, clears shadowValid,
        //     and re-kicks pending swap WITHOUT retiring the new head!
        pres.gpuClient = true;
        pres.gpuConnection = &primaryClient;
        d.gpuRequest = &req1;
        d.shadowValid = true;
        d.transferred = true;
        // Non-vacuous admission-negative case: null descriptor rejected without binding (m5).
        wl.runAction([](OSObject *o, void *ctx, void *, void *, void *) -> IOReturn {
            auto *p = static_cast<NativeGOPPresenter *>(ctx);
            assert(!p->offer(o, nullptr, 4096, 64, 16, NGP_BGRX8888));
            return kIOReturnSuccess;
        }, &d, &pres);
        assert(d.gpuPresenter == nullptr);
        // Real offer with surfMem:
        wl.runAction([](OSObject *o, void *c, void *, void *, void *) -> IOReturn {
            auto *oc = static_cast<OfferCtx *>(c);
            assert(oc->p->offer(o, oc->m, 4096, 64, 16, NGP_BGRX8888));
            return kIOReturnSuccess;
        }, &d, &octx);
        NGPSwap delivered{};
        assert(pres.waitSwap(&clientTask, 500, &delivered, &primaryClient) == kIOReturnSuccess);
        assert(d.gpuDelivered);

        // 16. Secondary client disconnect MUST NOT abandon active primaryClient swap!
        pres.abandonSwap(&secondaryClient);
        assert(pres.swap.offered && pres.gpuClient && pres.gpuConnection == &primaryClient);

        // Cancel after delivery -> withdraw() sees swap.map && task_is_active -> returns false!
        wl.runAction([](OSObject *o, void *, void *, void *, void *) -> IOReturn {
            static_cast<NativeLegacyDisplay *>(o)->cancelGpuSwap();
            return kIOReturnSuccess;
        }, &d);
        assert(d.gpuRequest == nullptr);
        assert(d.gpuPresenter == &pres); // Still held!
        assert(d.refs.load() == dispRefsBefore + 1);
        d.transferred = false;
        d.pendingReq = &req2;
        d.kickCalls = 0;
        d.finishTransferCalls = 0;

        // Late completeSwap() arrives -> releases gpuPresenter, clears shadowValid, kicks req2, does NOT retire req2!
        assert(pres.completeSwap(delivered.sequence, 0) == kIOReturnSuccess);
        assert(d.gpuPresenter == nullptr && !d.gpuDelivered && !d.shadowValid);
        assert(d.kickCalls.load() == 1 && d.finishTransferCalls.load() == 0);
        assert(d.refs.load() == dispRefsBefore && pres.refs.load() == presRefsBefore);
        // Clean kept cache from presenter for ASan/LSan hygiene.
        pres.abandonSwap(&primaryClient);

        // 14. Post-delivery dead-task orphan: task_is_active == false -> withdraw() reclaims cleanly
        //     with withdrawn=true (zero double-complete) and releases both refs!
        TaskObj dyingTask;
        pres.gpuClient = true;
        pres.gpuConnection = &primaryClient;
        d.gpuRequest = &req1;
        wl.runAction([](OSObject *o, void *c, void *, void *, void *) -> IOReturn {
            auto *oc = static_cast<OfferCtx *>(c);
            assert(oc->p->offer(o, oc->m, 4096, 64, 16, NGP_BGRX8888));
            return kIOReturnSuccess;
        }, &d, &octx);
        NGPSwap orphan{};
        assert(pres.waitSwap(&dyingTask, 500, &orphan, &primaryClient) == kIOReturnSuccess);
        dyingTask.active.store(false, std::memory_order_release);
        wl.runAction([](OSObject *o, void *, void *, void *, void *) -> IOReturn {
            static_cast<NativeLegacyDisplay *>(o)->cancelGpuSwap();
            return kIOReturnSuccess;
        }, &d);
        assert(d.gpuPresenter == nullptr && !pres.swap.offered && !pres.gpuClient);
        assert(d.refs.load() == dispRefsBefore && pres.refs.load() == presRefsBefore);
        assert(dyingTask.refs.load() == 1); // kept cache task_deallocate balanced!

        // 15. Mapping failure inside waitSwap() unwedges presenter via failSwapLocked(kIOReturnNoMemory)
        //     and triggers gpuComplete(kIOReturnNoMemory) -> gpuBypassNext=true CPU fallback (m2)!
        pres.gpuClient = true;
        pres.gpuConnection = &primaryClient;
        d.gpuRequest = &req1;
        d.gpuBypass = false;
        d.gpuBypassNext = false;
        d.transferred = true;
        surfMem.mapHook = [](task_t) -> IOMemoryMap * { return nullptr; };
        wl.runAction([](OSObject *o, void *c, void *, void *, void *) -> IOReturn {
            auto *oc = static_cast<OfferCtx *>(c);
            assert(oc->p->offer(o, oc->m, 4096, 64, 16, NGP_BGRX8888));
            return kIOReturnSuccess;
        }, &d, &octx);
        NGPSwap failedMap{};
        assert(pres.waitSwap(&clientTask, 500, &failedMap, &primaryClient) == kIOReturnNoMemory);
        assert(!pres.swap.offered && !pres.gpuClient);
        assert(d.gpuPresenter == nullptr && d.gpuRequest == nullptr && d.gpuBypassNext && !d.transferred);
        assert(d.refs.load() == dispRefsBefore && pres.refs.load() == presRefsBefore);
        surfMem.mapHook = nullptr;

        // 17. Post-delivery live cancel followed later by client task death: a second cancelGpuSwap()
        //     (when gpuRequest is already null but gpuPresenter is still held) MUST reclaim the dead orphan!
        //     Also verifies M6 global writer exclusion across singleton turnover while presenter stays live!
        TaskObj lateCrashTask;
        pres.gpuClient = true;
        pres.gpuConnection = &primaryClient;
        d.gpuRequest = &req1;
        wl.runAction([](OSObject *o, void *c, void *, void *, void *) -> IOReturn {
            auto *oc = static_cast<OfferCtx *>(c);
            assert(oc->p->offer(o, oc->m, 4096, 64, 16, NGP_BGRX8888));
            return kIOReturnSuccess;
        }, &d, &octx);
        NGPSwap lateCrashSwap{};
        assert(pres.waitSwap(&lateCrashTask, 500, &lateCrashSwap, &primaryClient) == kIOReturnSuccess);
        // First cancel while task is still live: gpuRequest clears, gpuPresenter remains bound.
        wl.runAction([](OSObject *o, void *, void *, void *, void *) -> IOReturn {
            static_cast<NativeLegacyDisplay *>(o)->cancelGpuSwap();
            return kIOReturnSuccess;
        }, &d);
        assert(d.gpuRequest == nullptr && d.gpuPresenter == &pres);
        // M6: global writer exclusion blocks a replacement display while old presenter remains live!
        {
            NativeLegacyDisplay dOther;
            dOther.primary = true;
            assert(__atomic_load_n(&gActiveGpuPresenters, __ATOMIC_SEQ_CST) == 1u);
            assert(dOther.hasActiveGpuPresenter() && !dOther.admitGpuOffer());
        }
        // Task subsequently crashes; next cancelGpuSwap() MUST withdraw and unwedge gpuPresenter!
        lateCrashTask.active.store(false, std::memory_order_release);
        wl.runAction([](OSObject *o, void *, void *, void *, void *) -> IOReturn {
            static_cast<NativeLegacyDisplay *>(o)->cancelGpuSwap();
            return kIOReturnSuccess;
        }, &d);
        assert(d.gpuPresenter == nullptr && !pres.swap.offered && !pres.gpuClient);
        assert(__atomic_load_n(&gActiveGpuPresenters, __ATOMIC_SEQ_CST) == 0u);
        assert(d.refs.load() == dispRefsBefore && pres.refs.load() == presRefsBefore);
        assert(lateCrashTask.refs.load() == 1);

        d.stop(nullptr);
        assert(d.refs.load() == 1);
    }

    if (gStandbyNotifyLock) { IOLockFree(gStandbyNotifyLock); gStandbyNotifyLock = nullptr; }
    std::puts("PASS: PM standby lock-DAG, off-gate wait_awake() serialization, async PM acks, B1-B3/M1-M6/m2-m5 regressions, and NativeGOPPresenter copy protection (22 scenarios)");
    return 0;
}
'''

with tempfile.TemporaryDirectory(prefix='gop-pm-standby-') as directory:
    root = Path(directory)
    (root / 'pm_methods.inc').write_text('\n'.join([pm_core, stop_methods, pm_power, finish_gpu]))
    (root / 'pres_methods.inc').write_text(pres_methods_host)
    (root / 'test.cpp').write_text(harness)
    subprocess.run([
        os.environ.get('CXX', 'c++'), '-std=c++17', '-O2', '-Wall', '-Wextra', '-Werror',
        '-fsanitize=address,undefined', '-fno-omit-frame-pointer', '-pthread',
        '-I', str(repo),
        str(root / 'test.cpp'), '-o', str(root / 'test'),
    ], check=True)
    subprocess.run([str(root / 'test')], check=True)
