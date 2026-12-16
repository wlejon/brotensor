#include <brotensor/detail/cpu/thread_pool.h>

#include <exception>

namespace brotensor::detail::cpu {

namespace {
// Set while the calling thread (original caller or a worker) is inside a
// job's fn_ calls. Guards against the reentrancy hazard where fn_ itself
// invokes parallel_for again: without this, every thread currently
// executing fn_ would race to claim the singleton's shared job state for
// the nested call. A nested call instead runs as a plain sequential loop
// on whichever thread hits it.
thread_local bool t_active = false;

struct ActiveGuard {
    ActiveGuard() { t_active = true; }
    ~ActiveGuard() { t_active = false; }
};
}  // namespace

ThreadPool::ThreadPool() {
    unsigned hw = std::thread::hardware_concurrency();
    if (hw == 0) hw = 1;
    // Reserve one logical core for the calling thread, which also drains
    // work instead of idling while it waits for the pool.
    const unsigned num_workers = hw > 1 ? hw - 1 : 0;
    workers_.reserve(num_workers);
    for (unsigned i = 0; i < num_workers; ++i) {
        workers_.emplace_back([this] { worker_loop(); });
    }
}

ThreadPool::~ThreadPool() {
    shutdown();
}

void ThreadPool::shutdown() {
    shutdown_.store(true, std::memory_order_relaxed);
    generation_.fetch_add(1, std::memory_order_release);
    generation_.notify_all();
    for (auto& t : workers_) {
        if (t.joinable()) t.join();
    }
    // Idempotent: an empty vector makes a second call (e.g. the eventual
    // destructor, after an explicit early shutdown()) a no-op.
    workers_.clear();
}

namespace {
std::atomic<ThreadPool*> g_made{nullptr};
}  // namespace

ThreadPool& ThreadPool::instance() {
    static ThreadPool pool;
    g_made.store(&pool, std::memory_order_release);
    return pool;
}

ThreadPool* ThreadPool::existing() {
    return g_made.load(std::memory_order_acquire);
}

void ThreadPool::worker_loop() {
    int seen = 0;
    for (;;) {
        generation_.wait(seen);
        seen = generation_.load(std::memory_order_acquire);
        if (shutdown_.load(std::memory_order_relaxed)) return;

        {
            ActiveGuard guard;
            try {
                for (;;) {
                    const std::size_t i = cursor_.fetch_add(1, std::memory_order_relaxed);
                    if (i >= n_) break;
                    (*fn_)(i);
                }
            } catch (...) {
                // Capture the first worker exception and stop claiming items;
                // the caller joins all workers and rethrows on its own thread.
                if (!has_exc_.exchange(true, std::memory_order_acq_rel)) {
                    exc_ = std::current_exception();
                }
                cursor_.store(n_, std::memory_order_relaxed);
            }
        }
        if (outstanding_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            outstanding_.notify_all();
        }
    }
}

void ThreadPool::run(std::size_t n, const std::function<void(std::size_t)>& fn) {
    if (n == 0) return;
    if (t_active || workers_.empty() || n == 1 ||
        shutdown_.load(std::memory_order_acquire) ||
        busy_.exchange(true, std::memory_order_acquire)) {
        // Nested call, no spare cores, single item, shutting down, or another
        // external thread already owns the pool: run sequentially here.
        for (std::size_t i = 0; i < n; ++i) fn(i);
        return;
    }

    fn_ = &fn;
    n_ = n;
    has_exc_.store(false, std::memory_order_relaxed);
    exc_ = nullptr;
    cursor_.store(0, std::memory_order_relaxed);
    outstanding_.store(static_cast<int>(workers_.size()), std::memory_order_relaxed);

    generation_.fetch_add(1, std::memory_order_release);
    generation_.notify_all();

    std::exception_ptr worker_exc;
    {
        // Wait for all workers and release busy_ even if fn throws on this thread,
        // so workers never dereference a destroyed stack `fn` during stack unwind.
        struct JobCleanup {
            ThreadPool* self;
            std::exception_ptr* out_exc;
            ~JobCleanup() {
                for (;;) {
                    const int rem = self->outstanding_.load(std::memory_order_acquire);
                    if (rem == 0) break;
                    self->outstanding_.wait(rem);
                }
                if (self->has_exc_.load(std::memory_order_acquire)) {
                    *out_exc = self->exc_;
                    self->exc_ = nullptr;
                    self->has_exc_.store(false, std::memory_order_relaxed);
                }
                self->fn_ = nullptr;
                self->n_ = 0;
                self->busy_.store(false, std::memory_order_release);
            }
        } cleanup{this, &worker_exc};

        // The calling thread drains work too instead of idling.
        ActiveGuard guard;
        for (;;) {
            const std::size_t i = cursor_.fetch_add(1, std::memory_order_relaxed);
            if (i >= n_) break;
            fn(i);
        }
    }
    if (worker_exc) std::rethrow_exception(worker_exc);
}

}  // namespace brotensor::detail::cpu
