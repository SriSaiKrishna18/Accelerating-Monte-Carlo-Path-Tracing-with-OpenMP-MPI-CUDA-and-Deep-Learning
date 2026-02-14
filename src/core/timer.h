#ifndef TIMER_H
#define TIMER_H

#include <chrono>

/**
 * @brief Simple high-resolution timer for performance measurement
 */
class Timer {
public:
    using Clock = std::chrono::high_resolution_clock;
    using TimePoint = std::chrono::time_point<Clock>;

    Timer() : running_(false), elapsed_(0) {}

    void start() {
        start_time_ = Clock::now();
        running_ = true;
    }

    void stop() {
        if (running_) {
            end_time_ = Clock::now();
            elapsed_ += std::chrono::duration<double>(end_time_ - start_time_).count();
            running_ = false;
        }
    }

    void reset() {
        elapsed_ = 0;
        running_ = false;
    }

    double elapsed_seconds() const {
        if (running_) {
            auto now = Clock::now();
            return elapsed_ + std::chrono::duration<double>(now - start_time_).count();
        }
        return elapsed_;
    }

    double elapsed_milliseconds() const {
        return elapsed_seconds() * 1000.0;
    }

    bool is_running() const { return running_; }

private:
    TimePoint start_time_;
    TimePoint end_time_;
    bool running_;
    double elapsed_;
};

#endif // TIMER_H
