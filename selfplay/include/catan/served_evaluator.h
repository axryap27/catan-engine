#pragma once
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <vector>

#include "catan/evaluator.h"

// Network evaluation handed to one serving thread: worker threads call forward() as on any
// PositionEvaluator and block; the thread in serve() takes every request waiting, runs them as
// one batch through a BatchForward (az.py's: the net on the GPU through MLX, called from Python's
// own thread) and wakes the workers. While a batch runs the other workers encode and search, so
// the next batch is what they queued meanwhile.
//
// Inputs reach the BatchForward as IEEE half floats (rows x input_bytes() / 4), converted on the
// workers' threads. Encoding and the mask layout are the base evaluator's.

namespace catan {

// n rows of half-float inputs -> logits (n x mask_layout().size(), the network's own layout) and
// P(win) (n).
using BatchForward =
    std::function<void(const uint16_t* inputs, int n, float* logits, float* win_prob)>;

class ServedEvaluator final : public PositionEvaluator {
public:
    // `base` (a float-input evaluator: std::invalid_argument otherwise) must outlive this.
    // max_batch: rows per BatchForward call, except that one request is never split.
    ServedEvaluator(const PositionEvaluator& base, int max_batch);

    bool has_value() const override { return base_.has_value(); }
    InputKind input_kind() const override { return base_.input_kind(); }
    size_t input_bytes() const override { return base_.input_bytes(); }
    const MaskLayout& mask_layout() const override { return base_.mask_layout(); }
    void encode_input(const EvalPosition& p, void* input) const override {
        base_.encode_input(p, input);
    }
    // Blocks until served; masks are ignored. std::runtime_error once serve() has failed.
    void forward(const void* inputs, int n, const uint8_t* masks, float* logits, float* win_prob,
                 EvalScratch& scratch) const override;

    // Serves until `workers` calls of worker_done(). If fn throws, every waiting and later
    // forward() throws, and the exception leaves serve() once all workers are done.
    void serve(const BatchForward& fn, int workers);
    void worker_done();

    int64_t batches() const { return batches_; }
    double seconds() const { return seconds_; }  // spent inside fn
    double idle_seconds() const { return idle_seconds_; }  // serve() waiting for a request
    int64_t rows() const { return rows_; }

private:
    struct Request {
        const uint16_t* inputs;
        int n;
        float* logits;
        float* win_prob;
        bool done = false;
    };
    const PositionEvaluator& base_;
    int max_batch_;
    mutable std::mutex mu_;
    mutable std::condition_variable queued_, served_;
    mutable std::vector<Request*> queue_;
    int done_workers_ = 0;
    bool failed_ = false;
    int64_t batches_ = 0;
    int64_t rows_ = 0;
    double seconds_ = 0, idle_seconds_ = 0;
};

}  // namespace catan
