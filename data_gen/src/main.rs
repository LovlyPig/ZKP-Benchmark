use ark_bls12_381::{Fr, G1Affine, G1Projective};
use ark_ec::{CurveGroup, VariableBaseMSM};
use ark_ff::{PrimeField, Zero, One};
use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};
use ark_std::UniformRand;
use clap::Parser;
use indicatif::{ProgressBar, ProgressStyle};
use rand::Rng;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

/// CLI 参数定义
#[derive(Parser, Debug)]
#[command(author, version, about = "ZKP Benchmarking Data Generator")]
struct Args {
    /// 约束规模的对数 (例如输入 20 代表生成 2^20 个数据)
    #[arg(short, long)]
    scale: usize,

    /// 稀疏度百分比 (0 到 99)。例如 90 代表 90% 的标量将被置为 0 或 1
    #[arg(long, default_value_t = 0)]
    sparsity: u8,

    /// 输出文件目录
    #[arg(short, long, default_value = "data")]
    output_dir: String,

    /// 从已有二进制输入计算 arkworks MSM/NTT 参考结果
    #[arg(long)]
    write_ref: bool,
}

fn main() -> std::io::Result<()> {
    let args = Args::parse();
    assert!(args.sparsity < 100, "Sparsity must be between 0 and 99");

    let num_elements = 1 << args.scale;
    let dir = Path::new(&args.output_dir);
    std::fs::create_dir_all(dir)?;

    let is_sparse = args.sparsity > 0;
    let file_suffix = if is_sparse {
        format!("scale{}_sparse{}", args.scale, args.sparsity)
    } else {
        format!("scale{}_dense", args.scale)
    };

    let ntt_file_suffix = format!("scale{}", args.scale);

    if args.write_ref {
        write_arkworks_references(args.scale, num_elements, dir)?;
        println!("Arkworks reference outputs written.");
        return Ok(());
    }

    println!("Generating 2^{} elements with {}% sparsity...", args.scale, args.sparsity);

    generate_scalars(num_elements, args.sparsity, &dir.join(format!("scalars_{}.bin", file_suffix)))?;
    
    println!("Generating NTT specific scalars (dense)...");
    generate_scalars(num_elements, 0, &dir.join(format!("ntt_scalars_{}.bin", ntt_file_suffix)))?;
    
    // 基点(Bases)通常是 Proving Key 的一部分，始终是密集的随机点
    generate_bases(num_elements, &dir.join(format!("bases_scale{}.bin", args.scale)))?;

    println!("Data generation complete.");
    Ok(())
}

fn load_scalars_from_bin(path: &Path, n: usize) -> std::io::Result<Vec<Fr>> {
    let mut f = BufReader::new(File::open(path)?);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut limbs = [0u64; 4];
        for limb in limbs.iter_mut() {
            let mut buf = [0u8; 8];
            f.read_exact(&mut buf)?;
            *limb = u64::from_le_bytes(buf);
        }
        out.push(Fr::from_bigint(ark_ff::BigInt(limbs)).unwrap());
    }
    Ok(out)
}

fn load_bases_from_bin(path: &Path, n: usize) -> std::io::Result<Vec<G1Affine>> {
    let mut f = BufReader::new(File::open(path)?);
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let mut x_limbs = [0u64; 6];
        let mut y_limbs = [0u64; 6];
        for limb in x_limbs.iter_mut().chain(y_limbs.iter_mut()) {
            let mut buf = [0u8; 8];
            f.read_exact(&mut buf)?;
            *limb = u64::from_le_bytes(buf);
        }
        use ark_bls12_381::Fq;
        let x = Fq::from_bigint(ark_ff::BigInt(x_limbs)).unwrap();
        let y = Fq::from_bigint(ark_ff::BigInt(y_limbs)).unwrap();
        out.push(G1Affine::new(x, y));
    }
    Ok(out)
}

fn write_scalar_vec(path: &Path, values: &[Fr]) -> std::io::Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    for v in values {
        let bigint = v.into_bigint();
        for limb in bigint.0.iter() {
            file.write_all(&limb.to_le_bytes())?;
        }
    }
    Ok(())
}

fn write_affine_point(path: &Path, p: &G1Affine) -> std::io::Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    let x_limbs: [u64; 6] = p.x.into_bigint().0;
    let y_limbs: [u64; 6] = p.y.into_bigint().0;
    for limb in x_limbs.iter().chain(y_limbs.iter()) {
        file.write_all(&limb.to_le_bytes())?;
    }
    Ok(())
}

fn write_arkworks_references(scale: usize, n: usize, dir: &Path) -> std::io::Result<()> {
    let ntt_in = dir.join(format!("ntt_scalars_scale{}.bin", scale));
    let scalars_in = dir.join(format!("scalars_scale{}_dense.bin", scale));
    let bases_in = dir.join(format!("bases_scale{}.bin", scale));

    println!("Computing arkworks NTT reference from {:?}...", ntt_in);
    let coeffs = load_scalars_from_bin(&ntt_in, n)?;
    let domain: Radix2EvaluationDomain<Fr> = Radix2EvaluationDomain::new(n).expect("domain");
    let evals = domain.fft(&coeffs);
    write_scalar_vec(&dir.join(format!("ntt_ref_scale{}.bin", scale)), &evals)?;

    println!("Computing arkworks MSM reference...");
    let bases = load_bases_from_bin(&bases_in, n)?;
    let scalars = load_scalars_from_bin(&scalars_in, n)?;
    let msm = G1Projective::msm(&bases, &scalars).unwrap();
    write_affine_point(&dir.join(format!("msm_ref_scale{}.bin", scale)), &msm.into_affine())?;
    Ok(())
}

/// 生成标量并直接提取底层 u64 Limbs 写入文件
fn generate_scalars(num_elements: usize, sparsity: u8, path: &Path) -> std::io::Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    let mut rng = rand::thread_rng();

    let pb = ProgressBar::new(num_elements as u64);
    pb.set_style(ProgressStyle::default_bar()
        .template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} Scalars ({eta})")
        .unwrap());

    for _ in 0..num_elements {
        let scalar = if sparsity > 0 && rng.gen_range(0..100) < sparsity {
            // 模拟真实的 R1CS 稀疏矩阵特征：大量的 0 和少量的 1
            if rng.gen_bool(0.8) {
                Fr::zero()
            } else {
                Fr::one()
            }
        } else {
            Fr::rand(&mut rng)
        };

        // Fr 是 256-bit 整数，分解为 4 个 64-bit 的 Limbs (小端序)
        let bigint = scalar.into_bigint();
        let limbs: [u64; 4] = bigint.0; // ark_ff 内部的 Tuple 访问
        
        // 转换为字节数组并写入 (32 bytes per scalar)
        for limb in limbs.iter() {
            file.write_all(&limb.to_le_bytes())?;
        }
        pb.inc(1);
    }
    
    pb.finish_with_message("Scalars written successfully.");
    Ok(())
}

/// 生成 BLS12-381 G1 基点并提取底层坐标写入文件
fn generate_bases(num_elements: usize, path: &Path) -> std::io::Result<()> {
    // 如果已经存在同规模的 Bases 文件，则跳过生成以节省时间 (Bases 生成极慢)
    if path.exists() {
        println!("Bases file already exists at {:?}. Skipping generation.", path);
        return Ok(());
    }

    let mut file = BufWriter::new(File::create(path)?);
    let mut rng = rand::thread_rng();

    let pb = ProgressBar::new(num_elements as u64);
    pb.set_style(ProgressStyle::default_bar()
        .template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} Bases ({eta})")
        .unwrap());

    for _ in 0..num_elements {
        // 生成随机的 G1 Affine 点
        let point = G1Affine::rand(&mut rng);

        // Fq 是 381-bit 整数，arkworks 将其存储为 6 个 64-bit Limbs (384-bit)
        // 获取 X 坐标
        let x_bigint = point.x.into_bigint();
        let x_limbs: [u64; 6] = x_bigint.0;
        for limb in x_limbs.iter() {
            file.write_all(&limb.to_le_bytes())?;
        }

        // 获取 Y 坐标
        let y_bigint = point.y.into_bigint();
        let y_limbs: [u64; 6] = y_bigint.0;
        for limb in y_limbs.iter() {
            file.write_all(&limb.to_le_bytes())?;
        }
        
        pb.inc(1);
    }

    pb.finish_with_message("Bases written successfully.");
    Ok(())
}