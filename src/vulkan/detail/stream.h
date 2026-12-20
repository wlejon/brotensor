#pragma once

// Per-device command recording: the Vulkan backend's equivalent of a CUDA
// stream.
//
// Every op on a device records into the device's one Stream. Commands go into
// an open command buffer (a "batch"), which is submitted to the graphics queue
// when it holds `batch_limit` commands, when the host needs a result
// (sync / a download / a host write to device memory), or on flush(). Each
// submission signals the device's timeline semaphore with a fresh serial, so
// "has the GPU finished the work recorded up to here" is one integer compare
// (completed() >= serial) and an event is just a serial.
//
// Ordering. A full memory barrier (compute + transfer, write -> read/write)
// separates consecutive commands and starts every command buffer, so the work
// is executed exactly in recording order across batches and graph launches,
// like a single in-order CUDA stream. Later chunks may replace the blanket
// barrier with hazard tracking; nothing outside this file assumes more than
// "in order".
//
// Queue. The graphics (graphics + compute) family is used, not the async
// compute family: on RADV a dispatch chain that changes pipelines costs
// ~0.63 us per kernel on the graphics queue and ~1.8 us on the compute queue
// (vk-spike RESULTS.md).
//
// Threads. One mutex per device serialises recording, submission and the
// command pool. The serial counters are atomics so the allocator can tag a
// free without taking the stream lock (lock order is stream -> allocator,
// never the reverse).
//
// Capture (graph.cpp). A capture belongs to the thread that began it. Its
// commands go into the capture's own command buffer and are never submitted;
// what needs the host to wait (sync, downloads, uploads) throws on it. A
// command, a launch or a capture of any other thread waits until the capture
// has ended (it records for milliseconds), so what another model does on the
// device meanwhile is neither lost in the graph nor replayed with it. The finished command buffers are submitted as-is by
// launch(), as many times as the caller likes: a pre-recorded command buffer
// replayed on the graphics queue costs ~0.74 us per dependent kernel. A capture is cut into
// segments of `batch_limit` commands, the same bound as an eager batch, and
// launch() submits each segment as its own queue submission: the amdgpu
// kernel driver resets the GPU when one submission runs past ~10 s, and a
// whole captured diffusion step (TripoSplat's flow model: two 3.6 s forwards
// at 8 steps) is past that as one command buffer.

#include "vk_fns.h"

#include <array>
#include <atomic>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace brotensor::detail::vulkan {

class DeviceCtx;

struct StreamStats {
    std::uint64_t submits   = 0;   // queue submissions (batches + launches)
    std::uint64_t commands  = 0;   // commands recorded (dispatch/copy/fill/update)
    std::uint64_t launches  = 0;   // graph launches
    std::uint64_t completed = 0;   // timeline value
    std::uint64_t submitted = 0;   // last serial handed to the queue
    std::uint32_t batch_limit = 0;
};

class Stream {
public:
    explicit Stream(DeviceCtx& dev);
    ~Stream();
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;

    // ── Commands (each is ordered after everything recorded before it) ──
    void dispatch(VkPipeline pipe, const void* push, std::uint32_t push_bytes,
                  std::uint32_t gx, std::uint32_t gy, std::uint32_t gz);
    void copy(VkBuffer src, VkDeviceSize src_off, VkBuffer dst,
              VkDeviceSize dst_off, VkDeviceSize bytes);
    // vkCmdFillBuffer: offset and size multiples of 4.
    void fill(VkBuffer dst, VkDeviceSize off, VkDeviceSize bytes, std::uint32_t value);
    // vkCmdUpdateBuffer: the data is copied into the command buffer now, so
    // the caller's memory is free on return. <= 65536 bytes, 4-byte multiples.
    void update(VkBuffer dst, VkDeviceSize off, VkDeviceSize bytes, const void* data);

    // ── Submission / waiting ──
    void flush();                       // submit the open batch, don't wait
    void sync();                        // flush + wait for everything
    void wait(std::uint64_t serial);    // flushes if `serial` is still open
    std::uint64_t completed() const;    // timeline value (GPU progress)
    // Serial whose completion covers every command recorded so far (the open
    // batch's serial while one is open). Lock free.
    std::uint64_t work_serial() const { return work_serial_.load(std::memory_order_acquire); }
    // True when nothing is recorded-but-unsubmitted or still running.
    bool idle() const;

    // ── Capture / replay (graph.cpp) ──
    void begin_capture();               // throws if this thread is capturing already; another's is waited for
    std::vector<VkCommandBuffer> end_capture();   // ends recording, returns the segments
    void abort_capture();
    // Whether the calling thread is the one recording a capture.
    bool capturing() const { return capture_thread_.load(std::memory_order_acquire) == std::this_thread::get_id(); }
    // Submits the segments in order, one submission each; returns the serial
    // the last one signals.
    std::uint64_t launch(const std::vector<VkCommandBuffer>& cbs);
    void free_command_buffers(const std::vector<VkCommandBuffer>& cbs);

    StreamStats stats() const;

    // ── Profiling (profile.h, vk_profile.cpp) ──
    // Between prof_begin() and prof_end() every command recorded outside a
    // capture is bracketed by two timestamp queries, written once the
    // commands before it have finished: when it starts and when it ends. A
    // graph launch gets one pair around its segments (a recorded command
    // buffer carries no queries of the session). prof_begin() waits for the
    // GPU; false when the queue has no timestamps.
    struct ProfRec {
        VkPipeline pipe = VK_NULL_HANDLE;   // dispatches
        const char* kind = "";              // "dispatch", "copy", "fill", "update", "graph"
        double bytes = 0.0;                 // copy / fill / update traffic
        std::uint64_t start_ns = 0, end_ns = 0;
    };
    bool prof_begin();
    // Waits for the GPU and returns the session's records, timed; `dropped`
    // counts commands past the query pool's room.
    std::vector<ProfRec> prof_end(std::uint64_t& dropped);

private:
    // -1 when this command is not timed.
    std::int64_t prof_start_locked(VkCommandBuffer cb);
    void prof_stop_locked(VkCommandBuffer cb, std::int64_t q, const char* kind, VkPipeline pipe, double bytes);
    // Waits, with `lk` let go, until no other thread is recording a capture.
    void await_turn(std::unique_lock<std::mutex>& lk);
    void capture_over_locked();
    // The buffer the calling thread's commands record into, once it is its turn.
    VkCommandBuffer open_locked(std::unique_lock<std::mutex>& lk);
    void before_command_locked(VkCommandBuffer cb);
    void after_command_locked();
    void submit_locked();
    void submit_cb_locked(VkCommandBuffer cb, std::uint64_t serial);
    void wait_value(std::uint64_t value) const;
    void barrier(VkCommandBuffer cb, bool to_host) const;
    void throw_if_capturing(const char* what) const;
    VkCommandBuffer begin_capture_segment_locked();

    static constexpr int kSlots = 4;
    struct Slot {
        VkCommandBuffer cb = VK_NULL_HANDLE;
        std::uint64_t serial = 0;      // serial of its last submission
    };

    DeviceCtx& dev_;
    mutable std::mutex mu_;
    VkCommandPool pool_ = VK_NULL_HANDLE;
    VkSemaphore timeline_ = VK_NULL_HANDLE;
    std::array<Slot, kSlots> slots_{};
    int open_slot_ = -1;                // slot being recorded, -1 if none
    std::uint64_t open_serial_ = 0;     // serial the open batch will signal
    std::uint64_t next_serial_ = 1;
    std::uint64_t submitted_ = 0;
    std::atomic<std::uint64_t> work_serial_{0};
    std::uint32_t ops_in_batch_ = 0;
    std::uint32_t batch_limit_ = 128;
    bool need_barrier_ = false;
    VkPipeline bound_ = VK_NULL_HANDLE;

    std::atomic<std::thread::id> capture_thread_{};  // the one recording, no thread's if none is
    std::condition_variable capture_over_;
    VkCommandBuffer capture_cb_ = VK_NULL_HANDLE;    // segment being recorded
    std::vector<VkCommandBuffer> capture_done_;      // finished segments

    bool prof_ = false;                              // a session is timing commands
    VkQueryPool qpool_ = VK_NULL_HANDLE;
    std::uint32_t qcap_ = 0, qused_ = 0;
    std::uint64_t prof_dropped_ = 0;
    std::vector<ProfRec> prof_recs_;                 // start_ns holds the first query until prof_end

    StreamStats stats_{};
};

}  // namespace brotensor::detail::vulkan
