//! Focused shader fixtures bind small, independently readable arrays so each
//! field can be initialized and inspected without a full renderer allocation.
pub fn separate_buffers(source: &str) -> String {
    source
        .replace("world_cache.work_indices", "world_cache_a")
        .replace("world_cache.", "world_cache_")
}
