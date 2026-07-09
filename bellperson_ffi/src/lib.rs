use bellperson::domain::EvaluationDomain;
use bellperson::gpu::{LockedFftKernel, LockedMultiexpKernel};
use blstrs::{Fp, G1Affine, G1Projective, Scalar};
use ec_gpu_gen::threadpool::Worker;
use ff::PrimeField;
use group::prime::PrimeCurveAffine;
use std::time::Instant;

/// `scalars` should be an array of `32 * n` bytes (little-endian).
/// `bases` should be an array of `96 * n` bytes: X_LE (48 bytes), Y_LE (48 bytes).
/// `result` will receive 96 bytes (X_LE, Y_LE).
#[no_mangle]
pub extern "C" fn bellperson_msm_bls12_381(
    bases: *const u8,
    scalars: *const u8,
    n: usize,
    result: *mut u8,
) -> f64 {
    let bases_slice = unsafe { std::slice::from_raw_parts(bases, n * 96) };
    let scalars_slice = unsafe { std::slice::from_raw_parts(scalars, n * 32) };

    let mut bases_vec = Vec::with_capacity(n);
    let mut scalars_vec = Vec::with_capacity(n);

    for i in 0..n {
        let mut sb = [0u8; 32];
        sb.copy_from_slice(&scalars_slice[i * 32..(i + 1) * 32]);
        scalars_vec.push(Scalar::from_bytes_le(&sb).unwrap());

        let mut xb = [0u8; 48];
        let mut yb = [0u8; 48];
        xb.copy_from_slice(&bases_slice[i * 96..i * 96 + 48]);
        yb.copy_from_slice(&bases_slice[i * 96 + 48..(i + 1) * 96]);
        // Parse X, Y from canonical little-endian bytes (same as arkworks)
        let x = Fp::from_bytes_le(&xb).unwrap();
        let y = Fp::from_bytes_le(&yb).unwrap();
        bases_vec.push(G1Affine::from_raw_unchecked(x, y, false));
    }

    let start = Instant::now();
    let proj_bases: Vec<G1Projective> = bases_vec.iter().map(|a| G1Projective::from(*a)).collect();
    let res = G1Projective::multi_exp(&proj_bases, &scalars_vec);
    let elapsed = start.elapsed();

    // Output: canonical LE bytes (same format as input file)
    let res_affine: G1Affine = res.into();
    let x_le = res_affine.x().to_bytes_le();
    let y_le = res_affine.y().to_bytes_le();
    let out = unsafe { std::slice::from_raw_parts_mut(result, 96) };
    out[0..48].copy_from_slice(&x_le[0..48]);
    out[48..96].copy_from_slice(&y_le[0..48]);

    elapsed.as_secs_f64() * 1000.0
}

#[no_mangle]
pub extern "C" fn bellperson_ntt_bls12_381(
    data: *mut u8,
    n: usize,
    inverse: bool,
) -> f64 {
    let data_slice = unsafe { std::slice::from_raw_parts_mut(data, n * 32) };

    let mut coeffs = Vec::with_capacity(n);
    for i in 0..n {
        let mut scalar_bytes = [0u8; 32];
        scalar_bytes.copy_from_slice(&data_slice[i * 32..(i + 1) * 32]);
        let scalar = Scalar::from_bytes_le(&scalar_bytes).unwrap();
        coeffs.push(scalar);
    }

    let worker = Worker::new();
    let mut dom = EvaluationDomain::from_coeffs(coeffs).unwrap();
    let mut fft_ker = Some(LockedFftKernel::<Scalar>::new(true));

    let start = Instant::now();
    if inverse {
        dom.ifft(&worker, &mut fft_ker).unwrap();
    } else {
        dom.fft(&worker, &mut fft_ker).unwrap();
    }
    let elapsed = start.elapsed();

    let out_coeffs = dom.as_ref();
    for i in 0..n {
        let sc_bytes = out_coeffs[i].to_bytes_le();
        data_slice[i * 32..(i + 1) * 32].copy_from_slice(&sc_bytes);
    }

    elapsed.as_secs_f64() * 1000.0
}

// ========== Arkworks CPU Baseline ==========
// NOTE: we use fully-qualified types to avoid conflicts with blstrs/bellperson names.

/// Arkworks CPU MSM benchmark.
/// Input format identical to bellperson_msm_bls12_381:
///   bases:  n * 96 bytes (x_le 48B + y_le 48B)
///   scalars: n * 32 bytes (4 × u64 LE)
///   result: 96 bytes output
/// Returns elapsed wall-clock time in milliseconds.
#[no_mangle]
pub extern "C" fn arkworks_msm_bls12_381(
    bases: *const u8,
    scalars: *const u8,
    n: usize,
    result: *mut u8,
) -> f64 {
    use ark_bls12_381::{Fr, Fq, G1Affine as ArkG1Affine, G1Projective as ArkG1Projective};
    use ark_ec::{CurveGroup, VariableBaseMSM};
    use ark_ff::PrimeField;

    let bases_slice = unsafe { std::slice::from_raw_parts(bases, n * 96) };
    let scalars_slice = unsafe { std::slice::from_raw_parts(scalars, n * 32) };

    let mut bases_vec: Vec<ArkG1Affine> = Vec::with_capacity(n);
    let mut scalars_vec: Vec<Fr> = Vec::with_capacity(n);

    for i in 0..n {
        let sb = &scalars_slice[i * 32..(i + 1) * 32];
        scalars_vec.push(Fr::from_bigint(ark_ff::BigInt([
            u64::from_le_bytes(sb[0..8].try_into().unwrap()),
            u64::from_le_bytes(sb[8..16].try_into().unwrap()),
            u64::from_le_bytes(sb[16..24].try_into().unwrap()),
            u64::from_le_bytes(sb[24..32].try_into().unwrap()),
        ])).unwrap());

        let xb = &bases_slice[i * 96..i * 96 + 48];
        let yb = &bases_slice[i * 96 + 48..(i + 1) * 96];
        let x = Fq::from_bigint(ark_ff::BigInt([
            u64::from_le_bytes(xb[0..8].try_into().unwrap()),
            u64::from_le_bytes(xb[8..16].try_into().unwrap()),
            u64::from_le_bytes(xb[16..24].try_into().unwrap()),
            u64::from_le_bytes(xb[24..32].try_into().unwrap()),
            u64::from_le_bytes(xb[32..40].try_into().unwrap()),
            u64::from_le_bytes(xb[40..48].try_into().unwrap()),
        ])).unwrap();
        let y = Fq::from_bigint(ark_ff::BigInt([
            u64::from_le_bytes(yb[0..8].try_into().unwrap()),
            u64::from_le_bytes(yb[8..16].try_into().unwrap()),
            u64::from_le_bytes(yb[16..24].try_into().unwrap()),
            u64::from_le_bytes(yb[24..32].try_into().unwrap()),
            u64::from_le_bytes(yb[32..40].try_into().unwrap()),
            u64::from_le_bytes(yb[40..48].try_into().unwrap()),
        ])).unwrap();
        bases_vec.push(ArkG1Affine::new(x, y));
    }

    let start = Instant::now();
    let res: ArkG1Projective = ArkG1Projective::msm(&bases_vec, &scalars_vec).unwrap();
    let elapsed = start.elapsed();

    let res_affine: ArkG1Affine = res.into_affine();
    let out = unsafe { std::slice::from_raw_parts_mut(result, 96) };
    let x_bytes: [u64; 6] = res_affine.x.into_bigint().0;
    let y_bytes: [u64; 6] = res_affine.y.into_bigint().0;
    for i in 0..6 {
        out[i * 8..(i + 1) * 8].copy_from_slice(&x_bytes[i].to_le_bytes());
        out[48 + i * 8..48 + (i + 1) * 8].copy_from_slice(&y_bytes[i].to_le_bytes());
    }

    elapsed.as_secs_f64() * 1000.0
}

/// Arkworks CPU NTT (forward FFT) benchmark.
/// Input:  data (n * 32 bytes, 4 × u64 LE per scalar)
/// Output: data mutated in-place to NTT result.
/// Returns elapsed wall-clock time in milliseconds.
#[no_mangle]
pub extern "C" fn arkworks_ntt_bls12_381(
    data: *mut u8,
    n: usize,
) -> f64 {
    use ark_bls12_381::Fr;
    use ark_ff::PrimeField;
    use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};

    let data_slice = unsafe { std::slice::from_raw_parts(data, n * 32) };

    let mut coeffs: Vec<Fr> = Vec::with_capacity(n);
    for i in 0..n {
        let bytes = &data_slice[i * 32..(i + 1) * 32];
        coeffs.push(Fr::from_bigint(ark_ff::BigInt([
            u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
            u64::from_le_bytes(bytes[8..16].try_into().unwrap()),
            u64::from_le_bytes(bytes[16..24].try_into().unwrap()),
            u64::from_le_bytes(bytes[24..32].try_into().unwrap()),
        ])).unwrap());
    }

    let domain: Radix2EvaluationDomain<Fr> =
        Radix2EvaluationDomain::new(n).expect("arkworks NTT domain");

    let start = Instant::now();
    let evals: Vec<Fr> = domain.fft(&coeffs);
    let elapsed = start.elapsed();

    let out_slice = unsafe { std::slice::from_raw_parts_mut(data, n * 32) };
    for (i, v) in evals.iter().enumerate() {
        let limbs: [u64; 4] = v.into_bigint().0;
        for j in 0..4 {
            out_slice[i * 32 + j * 8..i * 32 + (j + 1) * 8]
                .copy_from_slice(&limbs[j].to_le_bytes());
        }
    }

    elapsed.as_secs_f64() * 1000.0
}
