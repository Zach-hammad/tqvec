//! Lloyd-Max codebook tables for multiple bit-widths.
//!
//! Provides precomputed optimal quantizer centroids for N(0, 1/d) distributions
//! at 2, 3, 4, and 8 bits per coordinate. Centroids are scaled by 1/sqrt(dim).

/// Standard N(0,1) Lloyd-Max centroids for 2-bit (4 levels).
const CENTROIDS_2BIT: &[f64] = &[-1.510, -0.4528, 0.4528, 1.510];

/// Standard N(0,1) Lloyd-Max centroids for 3-bit (8 levels).
const CENTROIDS_3BIT: &[f64] = &[
    -1.748, -1.050, -0.5006, -0.08942, 0.08942, 0.5006, 1.050, 1.748,
];

/// Standard N(0,1) Lloyd-Max centroids for 4-bit (16 levels).
const CENTROIDS_4BIT: &[f64] = &[
    -2.733, -2.069, -1.618, -1.256, -0.9424, -0.6568, -0.3882, -0.1284, 0.1284, 0.3882, 0.6568,
    0.9424, 1.256, 1.618, 2.069, 2.733,
];

/// Get Lloyd-Max codebook (centroids + decision boundaries) for the given dimension and bit-width.
///
/// Returns (centroids, boundaries) scaled by 1/sqrt(dim).
/// Supports bits = 2, 3, 4. For bits = 8, use `compute_codebook_iterative`.
pub fn lloyd_max_codebook(dim: usize, bits: usize) -> (Vec<f64>, Vec<f64>) {
    let std_centroids: &[f64] = match bits {
        2 => CENTROIDS_2BIT,
        3 => CENTROIDS_3BIT,
        4 => CENTROIDS_4BIT,
        8 => {
            // Compute iteratively for 256 levels
            return compute_codebook_iterative(dim, 8);
        }
        _ => panic!("Unsupported bit-width: {bits}. Supported: 2, 3, 4, 8"),
    };

    let scale = 1.0 / (dim as f64).sqrt();
    let centroids: Vec<f64> = std_centroids.iter().map(|&c| c * scale).collect();
    let boundaries: Vec<f64> = centroids.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
    (centroids, boundaries)
}

/// Iterative Lloyd-Max optimization for arbitrary bit-width on N(0, 1/d).
///
/// Runs ~300 iterations of the Lloyd-Max algorithm using numerical integration
/// (Simpson's rule) over the Gaussian PDF with sigma = 1/sqrt(dim).
fn compute_codebook_iterative(dim: usize, bits: usize) -> (Vec<f64>, Vec<f64>) {
    let num_levels = 1usize << bits;
    let sigma = 1.0 / (dim as f64).sqrt();

    // Initialize centroids uniformly over [-3*sigma, 3*sigma]
    let range = 3.0 * sigma;
    let step = 2.0 * range / num_levels as f64;
    let mut centroids: Vec<f64> = (0..num_levels)
        .map(|i| -range + step * (i as f64 + 0.5))
        .collect();

    // Gaussian PDF
    let pdf = |x: f64| -> f64 {
        (-x * x / (2.0 * sigma * sigma)).exp() / (sigma * (2.0 * std::f64::consts::PI).sqrt())
    };

    // Numerical integration via Simpson's rule
    let integrate = |a: f64, b: f64, f: &dyn Fn(f64) -> f64| -> f64 {
        let n = 100; // quadrature points
        let h = (b - a) / n as f64;
        let mut sum = f(a) + f(b);
        for i in 1..n {
            let x = a + i as f64 * h;
            sum += if i % 2 == 0 { 2.0 * f(x) } else { 4.0 * f(x) };
        }
        sum * h / 3.0
    };

    // Lloyd-Max iterations
    for _ in 0..300 {
        // Update boundaries (midpoints)
        let boundaries: Vec<f64> = centroids.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();

        // Update centroids (conditional expectations)
        let mut new_centroids = Vec::with_capacity(num_levels);
        for k in 0..num_levels {
            let lo = if k == 0 {
                -6.0 * sigma
            } else {
                boundaries[k - 1]
            };
            let hi = if k == num_levels - 1 {
                6.0 * sigma
            } else {
                boundaries[k]
            };

            let numerator = integrate(lo, hi, &|x| x * pdf(x));
            let denominator = integrate(lo, hi, &pdf);

            if denominator.abs() > 1e-15 {
                new_centroids.push(numerator / denominator);
            } else {
                new_centroids.push(centroids[k]); // keep old if region is empty
            }
        }
        centroids = new_centroids;
    }

    let boundaries: Vec<f64> = centroids.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
    (centroids, boundaries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_4bit_has_16_centroids() {
        let (c, b) = lloyd_max_codebook(128, 4);
        assert_eq!(c.len(), 16);
        assert_eq!(b.len(), 15);
    }

    #[test]
    fn test_2bit_has_4_centroids() {
        let (c, b) = lloyd_max_codebook(128, 2);
        assert_eq!(c.len(), 4);
        assert_eq!(b.len(), 3);
    }

    #[test]
    fn test_3bit_has_8_centroids() {
        let (c, b) = lloyd_max_codebook(128, 3);
        assert_eq!(c.len(), 8);
        assert_eq!(b.len(), 7);
    }

    #[test]
    fn test_centroids_symmetric() {
        for bits in [2, 3, 4] {
            let (c, _) = lloyd_max_codebook(128, bits);
            let n = c.len();
            for i in 0..n / 2 {
                assert!(
                    (c[i] + c[n - 1 - i]).abs() < 1e-6,
                    "bits={bits}: c[{i}]={} + c[{}]={} != 0",
                    c[i],
                    n - 1 - i,
                    c[n - 1 - i]
                );
            }
        }
    }

    #[test]
    fn test_centroids_sorted() {
        for bits in [2, 3, 4] {
            let (c, b) = lloyd_max_codebook(128, bits);
            for w in c.windows(2) {
                assert!(w[0] < w[1]);
            }
            for w in b.windows(2) {
                assert!(w[0] < w[1]);
            }
        }
    }

    #[test]
    fn test_8bit_iterative() {
        let (c, b) = lloyd_max_codebook(128, 8);
        assert_eq!(c.len(), 256);
        assert_eq!(b.len(), 255);
        // Should be sorted
        for w in c.windows(2) {
            assert!(w[0] < w[1]);
        }
        // Should be roughly symmetric
        let mid = c.len() / 2;
        assert!((c[mid - 1] + c[mid]).abs() < 0.01);
    }

    #[test]
    #[should_panic(expected = "Unsupported bit-width")]
    fn test_unsupported_bitwidth() {
        lloyd_max_codebook(128, 5);
    }
}
