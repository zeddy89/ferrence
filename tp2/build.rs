use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let use_hip = env::var("CARGO_FEATURE_HIP").is_ok();

    // Describe what this build actually compiles. A HIP selection takes
    // precedence over Cargo's default CUDA feature, as in the root crate.
    // Keep the linear collective transport, tree verifier and batched
    // recovery independent. A backend can implement them incrementally.
    for cfg in ["ferrence_cuda", "ferrence_tp", "ferrence_tp_tree", "ferrence_tp_replay"] {
        println!("cargo:rustc-check-cfg=cfg({cfg})");
    }
    for var in ["HIP_ARCH", "HIPCC", "NVCC"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    println!("cargo:rerun-if-changed=common/dflash_sampling.cuh");
    println!("cargo:rerun-if-changed=common/dflash_selector.cuh");
    println!("cargo:rerun-if-changed=cuda/ferrence_cuda.h");
    println!("cargo:rerun-if-changed=cuda/prefill_blas_impl.cuh");
    println!("cargo:rerun-if-changed=cuda/attn_flash.cuh");
    println!("cargo:rerun-if-changed=cuda/dflash_attn_flash.cuh");
    println!("cargo:rerun-if-changed=cuda/topk_sample.cuh");
    if use_hip {
        let hipcc = env::var("HIPCC").unwrap_or_else(|_| {
            let absolute = "/opt/rocm/bin/hipcc";
            if PathBuf::from(absolute).exists() { absolute.into() } else { "hipcc".into() }
        });
        let hip_arch = env::var("HIP_ARCH").unwrap_or_else(|_| "gfx1151".to_string());
        let hip_files = [
            "hip/probe.hip",
            "hip/gemv.hip",
            "hip/qwen4_ops.hip",
            "hip/dflash_ops.hip",
            "hip/prefill_blas.hip",
        ];
        println!("cargo:rerun-if-changed=hip/hip_compat.h");
        println!("cargo:rerun-if-changed=hip/quant_common.cuh");
        println!("cargo:rerun-if-changed=hip/attn_wmma.cuh");
        println!("cargo:rerun-if-changed=hip/prefill_wmma.cuh");
        let mut objs = Vec::new();
        for f in &hip_files {
            println!("cargo:rerun-if-changed={f}");
            let stem = PathBuf::from(f).file_stem().unwrap().to_str().unwrap().to_string();
            let obj = out_dir.join(format!("{stem}.o"));
            let status = Command::new(&hipcc)
                .args([
                    "-O3",
                    "-std=c++17",
                    "-ffast-math",
                    "-fPIC",
                    "-Wno-unused-value",
                    "-Icuda",
                    "-Ihip",
                    &format!("--offload-arch={hip_arch}"),
                    "-c", f,
                    "-o", obj.to_str().unwrap(),
                ])
                .status()
                .expect("failed to invoke hipcc");
            assert!(status.success(), "hipcc failed compiling {f}");
            objs.push(obj);
        }

        let lib = out_dir.join("libferrence_hip.a");
        let mut ar = Command::new("ar");
        ar.arg("rcs").arg(&lib);
        for o in &objs {
            ar.arg(o);
        }
        let status = ar.status().expect("failed to invoke ar");
        assert!(status.success(), "ar failed");

        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-search=native=/usr/lib64");
        println!("cargo:rustc-link-search=native=/opt/rocm/lib");
        println!("cargo:rustc-link-arg=-Wl,-rpath,/opt/rocm/lib");
        println!("cargo:rustc-link-lib=static=ferrence_hip");
        println!("cargo:rustc-link-lib=dylib=amdhip64");
        println!("cargo:rustc-link-lib=dylib=hipblas");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    } else {
        println!("cargo:rustc-cfg=ferrence_tp");
        println!("cargo:rustc-cfg=ferrence_cuda");
        println!("cargo:rustc-cfg=ferrence_tp_tree");
        println!("cargo:rustc-cfg=ferrence_tp_replay");
        println!("cargo:rerun-if-changed=cuda/prefill_dense_tc.cuh");
        println!("cargo:rerun-if-changed=cuda/gdn_chunk_wy.cuh");
        println!("cargo:rerun-if-changed=cuda/multi_slot.cuh");
        println!("cargo:rerun-if-changed=cuda/attn_wmma.cuh");
        println!("cargo:rerun-if-changed=cuda/dflash_tree.cuh");
        println!("cargo:rerun-if-changed=cuda/tree_verify.cuh");
        let nvcc = env::var("NVCC").unwrap_or_else(|_| "/usr/local/cuda/bin/nvcc".to_string());
        let cu_files = [
            "cuda/probe.cu",
            "cuda/gemv.cu",
            "cuda/qwen4_ops.cu",
            "cuda/dflash_ops.cu",
            "cuda/prefill_blas.cu",
            "cuda/tp_p2p.cu",
        ];
        println!("cargo:rerun-if-changed=cuda/quant_common.cuh");
        println!("cargo:rerun-if-changed=cuda/basalt_kernels.cuh");
        println!("cargo:rerun-if-changed=cuda/nvfp4_prefill_tc.cuh");
        for cu in &cu_files {
            println!("cargo:rerun-if-changed={cu}");
        }
        let objs: Vec<PathBuf> = std::thread::scope(|sc| {
            let handles: Vec<_> = cu_files.iter().map(|&cu| {
                let nvcc = nvcc.clone();
                let out_dir = out_dir.clone();
                sc.spawn(move || {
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
                            "-gencode", "arch=compute_120a,code=sm_120a",
                            "-c", cu,
                            "-o", obj.to_str().unwrap(),
                        ])
                        .status()
                        .expect("failed to invoke nvcc");
                    assert!(status.success(), "nvcc failed compiling {cu}");
                    obj
                })
            }).collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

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
        println!("cargo:rustc-link-lib=dylib=cublas");
        println!("cargo:rustc-link-lib=dylib=cublasLt");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}
