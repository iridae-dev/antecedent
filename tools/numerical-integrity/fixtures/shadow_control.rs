#![feature(f128, thread_local)]
#![allow(non_upper_case_globals, improper_ctypes_definitions)]

#[repr(align(16))]
pub struct Bytes<const N: usize>([u8; N]);
#[unsafe(no_mangle)]
#[thread_local]
pub static mut __nsan_shadow_ret_tag: u64 = 0;
#[unsafe(no_mangle)]
#[thread_local]
pub static mut __nsan_shadow_ret_ptr: Bytes<128> = Bytes([0; 128]);
#[unsafe(no_mangle)]
#[thread_local]
pub static mut __nsan_shadow_args_tag: u64 = 0;
#[unsafe(no_mangle)]
#[thread_local]
pub static mut __nsan_shadow_args_ptr: Bytes<16384> = Bytes([0; 16384]);

#[unsafe(no_mangle)]
pub extern "C" fn __nsan_init() {}
#[unsafe(no_mangle)]
pub extern "C" fn __nsan_internal_check_double_q(value: f64, shadow: f128, _: i32, _: u64) -> i32 {
    assert_eq!(value.to_bits(), 0);
    assert_eq!(shadow, 1.0_f128);
    println!("binary64 result 0, compiler-generated binary128 shadow 1");
    0
}

unsafe extern "C" {
    fn numerical_probe(x: f64, y: f64) -> f64;
}
fn main() {
    let output = unsafe { numerical_probe(9_007_199_254_740_992.0, 1.0) };
    assert_eq!(output.to_bits(), 0);
}
