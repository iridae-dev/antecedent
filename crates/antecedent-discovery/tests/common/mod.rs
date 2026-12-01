mod tables;
#[allow(
    unused_imports,
    reason = "not every test binary that mounts this module reads the columns"
)]
pub use tables::continuous_storage;
