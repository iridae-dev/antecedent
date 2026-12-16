// SPDX-License-Identifier: MIT OR Apache-2.0
#[derive(Debug)]
struct AttributionError;
impl AttributionError {
    fn invalid_input(_: &str) -> Self {
        Self
    }
}
include!("body.rs");
fn main() {
    let mut out = std::io::BufWriter::new(std::io::stdout());
    for (label, n) in [("continuous", 65536), ("odd", 65535), ("bulk", 65536), ("tiny", 17)] {
        let x: Vec<_> = (0..n)
            .map(|i| if label == "bulk" && i % 4 != 0 { 0. } else { (i as f64 * 1.71).sin() })
            .collect();
        let t = std::time::Instant::now();
        let mut r = None;
        for _ in 0..if n == 17 { 5000 } else { 4 } {
            r = Some(std::hint::black_box(OutlierTail::from_reference(std::hint::black_box(&x))));
        }
        eprintln!("reference-{label},{}", t.elapsed().as_micros());
        let tail = r.unwrap();
        println!("{} {}", tail.center.to_bits(), tail.scale.to_bits());
        for y in x {
            std::io::Write::write_all(&mut out, &tail.score(y).unwrap().to_bits().to_le_bytes())
                .unwrap();
        }
    }
    for x in [vec![], vec![f64::NAN], vec![-0., 0., -0., 0.], vec![1e300, 1e300, 1e300, 0., 1.]] {
        let t = OutlierTail::from_reference(&x);
        println!("{} {}", t.center.to_bits(), t.scale.to_bits());
    }
}
