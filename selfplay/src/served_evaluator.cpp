// Batched evaluation on one serving thread (see served_evaluator.h).

#include "catan/served_evaluator.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <stdexcept>

#include "catan/batch_rollout.h"
#include "catan/encode.h"

using namespace std;

namespace catan {

ServedEvaluator::ServedEvaluator(const PositionEvaluator& base, int max_batch)
    : base_(base), max_batch_(max_batch) {
    if (base.input_kind() != InputKind::GRAPH) {
        throw invalid_argument("ServedEvaluator: needs a float (graph) input");
    }
    if (max_batch < 1) throw invalid_argument("ServedEvaluator: max_batch must be >= 1");
}

void ServedEvaluator::forward(const void* inputs, int n, const uint8_t*, float* logits,
                              float* win_prob, EvalScratch& scratch) const {
    if (n <= 0) return;
    const size_t width = input_bytes() / sizeof(float);
    const int m = mask_layout().size();
    scratch.inputs.resize(width * n * sizeof(uint16_t));
    const auto* in = static_cast<const uint8_t*>(inputs);
    for (size_t i = 0; i < width * n; ++i) {
        float x;
        memcpy(&x, in + i * sizeof x, sizeof x);
        const uint16_t h = float_to_half(x);
        memcpy(scratch.inputs.data() + i * sizeof h, &h, sizeof h);
    }
    scratch.logits.resize(static_cast<size_t>(n) * m);
    scratch.values.resize(n);
    Request r{reinterpret_cast<const uint16_t*>(scratch.inputs.data()), n, scratch.logits.data(),
              scratch.values.data()};
    {
        unique_lock<mutex> lock(mu_);
        if (!failed_) {
            queue_.push_back(&r);
            queued_.notify_one();
            served_.wait(lock, [&] { return r.done || failed_; });
        }
        if (!r.done) throw runtime_error("ServedEvaluator: the serving thread failed");
    }
    for (int i = 0; i < n; ++i) {
        mask_layout().to_engine(scratch.logits.data() + static_cast<size_t>(i) * m,
                                logits + static_cast<size_t>(i) * MASK_SIZE);
        if (win_prob) win_prob[i] = scratch.values[i];
    }
}

void ServedEvaluator::worker_done() {
    const lock_guard<mutex> lock(mu_);
    ++done_workers_;
    queued_.notify_one();
}

void ServedEvaluator::serve(const BatchForward& fn, int workers) {
    const size_t width = input_bytes() / sizeof(float);
    const size_t m = static_cast<size_t>(mask_layout().size());
    vector<uint16_t> inputs;
    vector<float> logits, values;
    vector<Request*> batch;
    exception_ptr error;
    for (;;) {
        batch.clear();
        int rows = 0;
        {
            const auto idle = chrono::steady_clock::now();
            unique_lock<mutex> lock(mu_);
            queued_.wait(lock, [&] {
                return done_workers_ >= workers || (!failed_ && !queue_.empty());
            });
            idle_seconds_ += chrono::duration<double>(chrono::steady_clock::now() - idle).count();
            if (done_workers_ >= workers) break;
            size_t take = 0;
            while (take < queue_.size() &&
                   (take == 0 || rows + queue_[take]->n <= max_batch_)) {
                rows += queue_[take]->n;
                batch.push_back(queue_[take++]);
            }
            queue_.erase(queue_.begin(), queue_.begin() + static_cast<ptrdiff_t>(take));
        }
        const auto t0 = chrono::steady_clock::now();
        try {
            if (batch.size() == 1) {
                fn(batch[0]->inputs, rows, batch[0]->logits, batch[0]->win_prob);
            } else {
                inputs.resize(width * rows);
                logits.resize(m * rows);
                values.resize(rows);
                size_t at = 0;
                for (const Request* r : batch) {
                    copy_n(r->inputs, width * r->n, inputs.data() + width * at);
                    at += static_cast<size_t>(r->n);
                }
                fn(inputs.data(), rows, logits.data(), values.data());
                at = 0;
                for (const Request* r : batch) {
                    copy_n(logits.data() + m * at, m * r->n, r->logits);
                    copy_n(values.data() + at, r->n, r->win_prob);
                    at += static_cast<size_t>(r->n);
                }
            }
        } catch (...) {
            error = current_exception();
        }
        seconds_ += chrono::duration<double>(chrono::steady_clock::now() - t0).count();
        ++batches_;
        rows_ += rows;
        const lock_guard<mutex> lock(mu_);
        if (error) {
            failed_ = true;
        } else {
            for (Request* r : batch) r->done = true;
        }
        served_.notify_all();
    }
    if (error) rethrow_exception(error);
}

}  // namespace catan
