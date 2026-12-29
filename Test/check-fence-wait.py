#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Run the display's actual fence-wait (including dual-ring both_rings_fences) and cancellation methods with a fake GPU."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile

source = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / 'NativeLegacyDisplay.cpp'
text = source.read_text()
methods = []
for start, end, keep in [('    bool gpuWrote(', '    static void fenceFired(', ''),
                         ('    bool cancelSwapsAfterTimeout()', '\n    }\n#endif', '\n    }')]:
    at = text.index(start)
    methods.append(text[at:text.index(end, at)].replace(' override', '') + keep)

harness = r'''
#include <cassert>
#include <cstdint>
#include <cstdio>
#include "NativeDpuBackend.h"
#include "NativeTimedPresent.h"
#include "NativeScanReturn.h"
#include "NativeSnapshotPin.h"

struct OriginalLegacySwapRequest {};
struct OSObject {};
struct IOMemoryDescriptor { uint64_t len = 4096; uint64_t getLength() const { return len; } };
static uint64_t clockNow = 1000000;
static uint64_t mach_absolute_time() { return clockNow; }
static void absolutetime_to_nanoseconds(uint64_t time, uint64_t *out) { *out = time; }
static uint64_t nowUs() { return clockNow / 1000; }
static uint32_t native_legacy_direct[14];
static uint64_t native_legacy_e1_stats[16];
static uint64_t native_legacy_last_display_wait;
static uint64_t native_legacy_swap_timeouts;
static const NativeDpuBackendOps *gDpuBackendOps = nullptr;

struct NativeAdrenoSurfaceFenceInfo {
    uint32_t global_submitted, global_retired;
    uint32_t ring_done[2], surf_target[2];
    uint32_t recovery_epoch, detail_state, flags;
};

static bool queryKnown, bothKnown;
static uint32_t querySubmitted, queryRetired, queryReason;
static uint32_t qR0Sub, qR0Hw, qR1Sub, qR1Hw;

static bool detail(uint32_t *submitted, uint32_t *retired, uint32_t *extra) {
    extra[2] = queryReason;
    if (queryKnown) { *submitted = querySubmitted; *retired = queryRetired; }
    return queryKnown;
}
static bool legacy(uint32_t *submitted, uint32_t *retired) {
    uint32_t extra[3] = {};
    return detail(submitted, retired, extra);
}
static bool bothRingsFn(uint32_t *r0s, uint32_t *r0h, uint32_t *r1s, uint32_t *r1h) {
    if (!bothKnown) return false;
    *r0s = qR0Sub; *r0h = qR0Hw; *r1s = qR1Sub; *r1h = qR1Hw;
    return true;
}

static bool (*querySurf)(uint64_t, uint64_t, uint64_t, NativeAdrenoSurfaceFenceInfo *) = nullptr;
static bool (*queryBoth)(uint32_t *, uint32_t *, uint32_t *, uint32_t *) = nullptr;
static bool (*queryDetail)(uint32_t *, uint32_t *, uint32_t *) = detail;
static bool (*queryLegacy)(uint32_t *, uint32_t *) = legacy;
static bool (*queryLockfree)(uint32_t[2], uint32_t *) = nullptr;
static void (*armWatch)(uint32_t, uint32_t, uint32_t, bool) = nullptr;
static void (*noteDisplayWait)(void) = nullptr;

#define native_adreno_surface_fence (*querySurf)
#define native_adreno_both_rings_fences (*queryBoth)
#define native_adreno_fences_detail (*queryDetail)
#define native_adreno_fences (*queryLegacy)
#define native_adreno_ring_done_lockfree (*queryLockfree)
#define native_adreno_arm_display_watch (*armWatch)
#define sheng_gpu_note_display_wait (*noteDisplayWait)

enum { GpuTraceDisplayFence = 22 };
static unsigned lastReason;
template<class... Args> static void gpuTraceEvent(unsigned, unsigned, uint64_t, unsigned reason, Args...) { lastReason = reason; }
struct Phase1Write { Phase1Write() {} ~Phase1Write() {} };
static void obsInc(unsigned) {}
struct Timer {
    unsigned delay = 0, polls = 0;
    void setTimeoutUS(unsigned us) { delay = us; ++polls; }
    void cancelTimeout() { delay = 0; }
};

struct Display {
    struct DirectSlot { OSObject *surface; IOMemoryDescriptor *memory; uint32_t iova; uint32_t pages; uint64_t used, physical, midPhysical, lastPhysical, anchorPhysical; };
    struct E1Snapshot { bool valid; uint32_t globalTarget, surfTarget[2]; uint64_t startUs, surfReadyUs, globalReadyUs; uint16_t flags; uint32_t fenceWaitUs; };
    struct Taken { const OriginalLegacySwapRequest *request; uint64_t seq; };
    const OriginalLegacySwapRequest *fenceFor = nullptr, *gpuRequest = nullptr, *latchRequest = nullptr, *validated[8] = {};
    uint64_t validatedAt[8] = {}, validatedAtMach[8] = {}, traceRequestIds[8] = {};
    uint32_t fenceTarget = 0, fenceTarget1 = 0, lastFenceWaitUs = 0;
    uint64_t fenceSince = 0, vsyncPllAnchor = 0, measuredPeriod = 0, lastConfirmedLatchAbs = 0, pendingSwapTime = 0;
    int pendingSlot = -1;
    bool fenceCaptured = false, fenceSlow = false, traceGpuComplete = false, gpuRetired = false, transferred = false;
    bool gopSurfaceFence = false, gopFenceIrq = false, e1HaveSurf = false, fenceWatchArmed = false;
    bool phase1 = false, latchCoarseWake = false, timedKickDeferred = false, hasBackendLayout = false;
    bool wakePollArmed = false, latchSuspended = false, latchLateLogged = false, gpuBypass = false, gpuBypassNext = false;
    unsigned wakePollAttempts = 0;
    uint32_t unconfirmedSlotMask = 0;
    struct ConfirmedDeferred { const OriginalLegacySwapRequest *request; uint64_t confirmedTime; } confirmedDeferred[4] = {};
    struct MultiLayerState { int pendingSlots[native_dpu::kMaxLayers]; } *ml = nullptr;
    uint32_t e1SurfTarget[2] = {0, 0}, e1SurfEpoch = 0;
    uint64_t e1StartUs = 0, e1SurfReadyUs = 0, e1GlobalReadyUs = 0;
    uint16_t e1Flags = 0;
    E1Snapshot pendingE1 = {};
    Taken takenSwaps[8] = {};
    native_timed_present::PeriodEstimator periodEst = {};
    native_display::ScanReturn scanReturn;
    native_display::SnapshotPin snapshotPin;
    Timer fenceTimerObj, latchTimerObj, wakeTimerObj;
    Timer *fenceTimer = &fenceTimerObj, *latchTimer = &latchTimerObj, *wakeTimer = &wakeTimerObj;
    Timer &timer = fenceTimerObj;
    void *fenceWakeSource = nullptr;
    unsigned waits = 0, passed = 0, cancelGpuCalls = 0;
    void disarmFenceWatch() { fenceWatchArmed = false; }
    void clearStaged() {}
    void resetMultiLayerOnCancel() {}
    void cancelGpuSwap() { ++cancelGpuCalls; gpuRequest = nullptr; gpuRetired = false; }
    uint64_t traceId(const OriginalLegacySwapRequest *) { return 1; }
    void stat(unsigned) {}
    void note(unsigned event, int, const OriginalLegacySwapRequest *) { if (event == 2) ++waits; if (event == 3) ++passed; }
#include "methods.inc"
};

static void query(bool known, uint32_t submitted = 0, uint32_t retired = 0, uint32_t reason = 2) {
    queryKnown = known; querySubmitted = submitted; queryRetired = retired; queryReason = reason;
}

int main() {
    OriginalLegacySwapRequest a, b;
    Display d;
    // Known pending target, then a busy query.
    query(true, 89, 88);
    assert(!d.gpuWrote(&a) && d.fenceTarget == 89 && d.timer.delay == 200);
    query(false, 0, 0, 1);
    assert(!d.gpuWrote(&a) && !d.traceGpuComplete && lastReason == 4);
    assert(d.fenceFor == &a && d.fenceTarget == 89 && d.waits == 1);
    query(true, 99, 88); assert(!d.gpuWrote(&a) && d.fenceTarget == 89);
    query(true, 99, 89); assert(d.gpuWrote(&a) && d.traceGpuComplete && d.passed == 1);

    // Dual-ring consumer (native_adreno_both_rings_fences): waits until BOTH ring 0 and ring 1 retire.
    queryBoth = bothRingsFn;
    bothKnown = true; qR0Sub = 10; qR0Hw = 9; qR1Sub = 20; qR1Hw = 19;
    assert(!d.gpuWrote(&b) && d.fenceTarget == 10 && d.fenceTarget1 == 20);
    qR0Hw = 10; qR1Hw = 19; // ring 0 done, ring 1 still pending -> not ready!
    assert(!d.gpuWrote(&b));
    qR0Hw = 10; qR1Hw = 20; // both rings done -> ready!
    assert(d.gpuWrote(&b) && d.traceGpuComplete);
    queryBoth = nullptr;

    // Cancellation uses 3 distinct armed timers and non-zero/opposite seeded fields (m6).
    query(true, 150, 149); assert(!d.gpuWrote(&b) && d.fenceTarget == 150);
    d.fenceTarget1 = 77;
    d.traceGpuComplete = true;
    d.fenceTimerObj.delay = 200;
    d.latchTimerObj.delay = 500;
    d.wakeTimerObj.delay = 10000;
    d.pendingSlot = 2;
    d.latchRequest = &b;
    d.confirmedDeferred[0] = {&a, 999};
    d.unconfirmedSlotMask = 0;
    d.validated[0] = &b; d.gpuRequest = &b; d.transferred = true; d.gpuRetired = true;
    d.wakePollArmed = true; d.wakePollAttempts = 9; d.latchSuspended = true; d.latchLateLogged = true;
    d.gpuBypass = true; d.gpuBypassNext = true;
    assert(d.cancelSwapsAfterTimeout());
    assert(!d.fenceTimerObj.delay && !d.latchTimerObj.delay && !d.wakeTimerObj.delay);
    assert(!d.fenceFor && !d.fenceCaptured && !d.fenceTarget1 && !d.traceGpuComplete);
    assert(!d.validated[0] && !d.gpuRequest && !d.transferred && !d.gpuRetired);
    assert(!d.wakePollArmed && d.wakePollAttempts == 0 && !d.latchSuspended && !d.latchLateLogged);
    assert(!d.gpuBypass && !d.gpuBypassNext && !d.confirmedDeferred[0].request && d.cancelGpuCalls == 1);
    assert((d.unconfirmedSlotMask & (1u << 2)) != 0u);
    d.unconfirmedSlotMask = 0u;

    // Legacy & CPU-only fallback.
    queryDetail = nullptr;
    query(true, 170, 169); assert(!d.gpuWrote(&a));
    query(true, 171, 170); assert(d.gpuWrote(&a));
    queryLegacy = nullptr; assert(d.gpuWrote(&b) && !d.traceGpuComplete && lastReason == 0);
    std::puts("PASS: actual display methods (single-ring, dual-ring both_rings_fences, cancellation, CPU-only fallback)");
}
'''

with tempfile.TemporaryDirectory(prefix='gop-fence-wait-') as directory:
    root = Path(directory)
    (root / 'methods.inc').write_text('\n'.join(methods))
    (root / 'test.cpp').write_text(harness)
    subprocess.run([os.environ.get('CXX', 'c++'), '-std=c++17', '-Wall', '-Wextra', '-Werror',
                    '-fsanitize=address,undefined', '-fno-omit-frame-pointer',
                    '-I', str(source.parent),
                    str(root / 'test.cpp'), '-o', str(root / 'test')], check=True)
    subprocess.run([str(root / 'test')], check=True)
