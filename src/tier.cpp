#include "kvflow/tier.h"

namespace kvflow {

const char* TierName(TierKind k) {
  switch (k) {
    case TierKind::Gpu:
      return "gpu";
    case TierKind::Host:
      return "host";
    case TierKind::Ssd:
      return "ssd";
    case TierKind::Remote:
      return "remote";
  }
  return "unknown";
}

}  // namespace kvflow
