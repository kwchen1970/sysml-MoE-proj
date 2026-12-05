"""Integer tile-accounting rules, mirroring dispatch/subscriber task generation."""
def tile_metrics(raw, capacity, bm):
    if raw < 0 or capacity <= 0 or bm <= 0:
        raise ValueError("Counts must be nonnegative; capacity and tile height positive")
    accepted=min(raw,capacity)
    allocated_tiles=(capacity+bm-1)//bm
    active_tiles=(accepted+bm-1)//bm
    return dict(raw_assignments=raw,accepted_assignments=accepted,dropped_assignments=raw-accepted,
                capacity_rows=capacity,allocated_slots=allocated_tiles*bm,
                row_tiles=active_tiles,active_tile_slots=active_tiles*bm,
                full_tiles=accepted//bm,partial_tiles=int(accepted%bm!=0),
                unused_allocated_tiles=allocated_tiles-active_tiles)
