use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let nvcc = env::var("NVCC").unwrap_or_else(|_| "/usr/local/cuda/bin/nvcc".to_string());

    let cu_files = [
        "cuda/probe.cu",
        "cuda/gemv.cu",
        "cuda/qwen4_ops.cu",
        "cuda/dflash_ops.cu",
    ];

    println!("cargo:rerun-if-changed=cuda/ferrence_cuda.h");
    println!("cargo:rerun-if-changed=cuda/quant_common.cuh");
    let mut objs = Vec::new();
    for cu in &cu_files {
        println!("cargo:rerun-if-changed={cu}");
        let stem = PathBuf::from(cu).file_stem().unwrap().to_str().unwrap().to_string();
        let obj = out_dir.join(format!("{stem}.o"));
        let status = Command::new(&nvcc)
            .args([
                "-O3",
                "-std=c++17",
                "--use_fast_math",
                "-Xcompiler", "-fPIC",
                "-Icuda",
                "-gencode", "arch=compute_89,code=sm_89",
                "-gencode", "arch=compute_120,code=sm_120",
                "-c", cu,
                "-o", obj.to_str().unwrap(),
            ])
            .status()
            .expect("failed to invoke nvcc");
        assert!(status.success(), "nvcc failed compiling {cu}");
        objs.push(obj);
    }

    let lib = out_dir.join("libferrence_cuda.a");
    let mut ar = Command::new("ar");
    ar.arg("rcs").arg(&lib);
    for o in &objs {
        ar.arg(o);
    }
    let status = ar.status().expect("failed to invoke ar");
    assert!(status.success(), "ar failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    println!("cargo:rustc-link-lib=static=ferrence_cuda");
    println!("cargo:rustc-link-lib=dylib=cudart");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
