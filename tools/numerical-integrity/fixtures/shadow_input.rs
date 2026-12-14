#![crate_type = "lib"]
#[unsafe(no_mangle)]
pub extern "C" fn numerical_probe(x: f64, y: f64) -> f64 {
    (x + y) - x
}
