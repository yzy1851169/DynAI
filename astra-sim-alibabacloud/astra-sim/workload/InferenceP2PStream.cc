#include "astra-sim/workload/InferenceP2PStream.hh"

#include "astra-sim/system/RecvPacketEventHadndlerData.hh"
#include "astra-sim/system/SendPacketEventHandlerData.hh"
#include "astra-sim/workload/Workload.hh"

namespace AstraSim {

InferenceP2PStream::InferenceP2PStream(Sys* sys, Workload* workload)
    : BaseStream(0, sys, std::list<CollectivePhase>()), workload_(workload) {}

void InferenceP2PStream::consume(RecvPacketEventHadndlerData* message) {
  if (workload_ != nullptr) {
    workload_->onP2PComplete(false, message->flowTag.tag_id);
  }
}

void InferenceP2PStream::sendcallback(SendPacketEventHandlerData* message) {
  if (workload_ != nullptr) {
    workload_->onP2PComplete(true, message->tag);
  }
}

void InferenceP2PStream::call(EventType type, CallData* data) {
  if (workload_ != nullptr) {
    workload_->call(type, data);
  }
}

}  // namespace AstraSim
