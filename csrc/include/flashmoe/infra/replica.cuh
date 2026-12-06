#ifndef FLASHMOE_REPLICA_CUH
#define FLASHMOE_REPLICA_CUH
#include <cstdlib>
#include <stdexcept>

// BT-REPLICA: placement change. Every expert is hosted on every node, on the
// rank whose rank-in-node matches the canonical owner's rank-in-node.
// Gate scores and weight values are unchanged. Routing does not change.
//
// Canonical owner stays e / (E/world). A sender's destination is
//   myNode * nodeSize + (canonicalOwner % nodeSize).
// Same-node owners already satisfy that formula, so their dest is unchanged.
// The mode is a no-op on one node (including 1 GPU): nLx and dest stay canonical.
namespace flashmoe::replica {
  struct Plan {
    bool active = false;
    int nodeSize = 1;
    int nodes = 1;
    int myNode = 0;
    int rankInNode = 0;
    int world = 1;
    int E = 1;
    int nLx = 1;
    int canonicalNLx = 1;
    int dispPeers = 1; // first-stage flag peers: world, or nodeSize when active
    int dispBase = 0;  // first of those peers

    int canonicalOwner(int expert) const {
      return expert / canonicalNLx;
    }

    int dest(int expert) const {
      const int owner = canonicalOwner(expert);
      if (!active) {
        return owner;
      }
      return myNode * nodeSize + (owner % nodeSize);
    }
  };

  // Default off. Unset or 0 leaves the keep placement, including dedup.
  inline bool requested() {
    const char* env = std::getenv("BT_REPLICA");
    return env != nullptr && env[0] != '\0' && std::atoi(env) != 0;
  }

  inline Plan planFor(const int epRank, const int world, const int E, const int nodeSize, const bool want) {
    if (world <= 0 || E <= 0 || epRank < 0 || epRank >= world) {
      throw std::runtime_error("BT_REPLICA: invalid ep rank or world");
    }
    if (E % world != 0) {
      throw std::runtime_error("BT_REPLICA: E must be a multiple of world");
    }
    Plan p;
    p.world = world;
    p.E = E;
    p.canonicalNLx = E / world;
    p.nLx = p.canonicalNLx;
    p.dispPeers = world;
    p.dispBase = 0;
    p.active = false;
    // Keep path does not consult the shared team. A odd team size must not
    // change placement or refuse to launch when the flag is off.
    if (nodeSize > 0 && world % nodeSize == 0) {
      p.nodeSize = nodeSize;
      p.nodes = world / nodeSize;
      p.myNode = epRank / nodeSize;
      p.rankInNode = epRank % nodeSize;
    }
    if (!want) {
      return p;
    }
    if (nodeSize <= 0 || world % nodeSize != 0) {
      throw std::runtime_error("BT_REPLICA: world must be a multiple of the shared-team size");
    }
    // One node has no remote peer. Stay on the canonical map.
    if (p.nodes < 2) {
      return p;
    }
    if (E % nodeSize != 0) {
      throw std::runtime_error("BT_REPLICA: E must be a multiple of the shared-team size");
    }
    p.active = true;
    p.nLx = E / nodeSize;
    p.dispPeers = nodeSize;
    p.dispBase = p.myNode * nodeSize;
    int hosted = 0;
    for (int e = 0; e < E; ++e) {
      const int d = p.dest(e);
      if (d < p.dispBase || d >= p.dispBase + nodeSize) {
        throw std::runtime_error("BT_REPLICA: dest left the node");
      }
      if (p.canonicalOwner(e) / nodeSize == p.myNode && d != p.canonicalOwner(e)) {
        throw std::runtime_error("BT_REPLICA: same-node dest moved");
      }
      if (d == epRank) {
        ++hosted;
      }
    }
    if (hosted != p.nLx) {
      throw std::runtime_error("BT_REPLICA: local expert count is not E/nodeSize");
    }
    return p;
  }
}
#endif //FLASHMOE_REPLICA_CUH
