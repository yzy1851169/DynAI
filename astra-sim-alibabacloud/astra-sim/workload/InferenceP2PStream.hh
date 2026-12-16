/******************************************************************************
Event adapter for inference PP/EP point-to-point communication.
*******************************************************************************/

#ifndef __ASTRA_SIM_INFERENCE_P2P_STREAM_HH__
#define __ASTRA_SIM_INFERENCE_P2P_STREAM_HH__

#include "astra-sim/system/BaseStream.hh"

namespace AstraSim {
class Workload;

class InferenceP2PStream : public BaseStream {
 public:
  InferenceP2PStream(Sys* sys, Workload* workload);
  void consume(RecvPacketEventHadndlerData* message);
  void sendcallback(SendPacketEventHandlerData* message);
  void init() {}
  void call(EventType type, CallData* data);
  Workload* workload() const { return workload_; }
  void detach() { workload_ = nullptr; }

 private:
  Workload* workload_;
};

}  // namespace AstraSim

#endif  // __ASTRA_SIM_INFERENCE_P2P_STREAM_HH__
