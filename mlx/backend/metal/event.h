// Copyright © 2026 Apple Inc.

#include "mlx/backend/metal/device.h"
#include "mlx/event.h"

namespace mlx::core::metal {

class EventImpl {
 public:
  EventImpl(Device& d);
  ~EventImpl();

  // Wait until `value` is signaled and an earlier failure is in `error()`.
  //
  // The GPU goes on after a command buffer that failed, and signals the event
  // before Metal reports the failure. So this waits for the completion handler
  // of the command buffer that signals, which stores the error and then
  // settles the event.
  void wait(uint64_t value);

  // Wait for the signal alone, also of a command buffer that still runs.
  void wait_signal(uint64_t value);

  void signal(uint64_t value);
  void settle(uint64_t value);

  bool is_settled(uint64_t value) const {
    return settled_.load() >= value;
  }

  auto& error() {
    return error_;
  }

  auto* mtl_event() const {
    return mtl_event_.get();
  }

 private:
  // All streams outlive events so pointers would be always valid.
  std::atomic<Error*> error_;

  NS::SharedPtr<MTL::SharedEvent> mtl_event_;

  std::atomic<uint64_t> settled_{0};
};

} // namespace mlx::core::metal
