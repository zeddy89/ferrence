use std::env;
use std::path::PathBuf;
use std::process::Command;

fn push_hip_arch_args(args: &mut Vec<String>, arch_csv: &str) {
    for raw in arch_csv.split(',') {
        let a = raw.trim();
        if !a.is_empty() {
            args.push(format!("--offload-arch={a}"));
        }
    }
}

fn main() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let use_hip = env::var("CARGO_FEATURE_HIP").is_ok();
    let use_hybrid = env::var("CARGO_FEATURE_HYBRID_RUNTIME").is_ok();

    println!("cargo:rustc-check-cfg=cfg(strix_halo)");
    println!("cargo:rerun-if-env-changed=HIP_ARCH");
    println!("cargo:rerun-if-env-changed=HIP_HOT_ARCH");
    println!("cargo:rerun-if-env-changed=HIP_COLD_ARCH");
    println!("cargo:rerun-if-env-changed=HIPCC");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-changed=cuda/ferrence_cuda.h");
    println!("cargo:rerun-if-changed=cuda/prefill_blas_impl.cuh");
    println!("cargo:rerun-if-changed=cuda/attn_flash.cuh");
    println!("cargo:rerun-if-changed=cuda/qsa_ops.cuh");
    println!("cargo:rerun-if-changed=cuda/dflash_attn_flash.cuh");
    println!("cargo:rerun-if-changed=cuda/topk_sample.cuh");

    let default_rocm_lib = PathBuf::from("/opt/rocm/lib");
    let default_hipcc = if PathBuf::from("/opt/rocm/bin/hipcc").exists() {
        "/opt/rocm/bin/hipcc"
    } else {
        "hipcc"
    };

    if use_hip {
        let hipcc = env::var("HIPCC").unwrap_or_else(|_| default_hipcc.to_string());
        let hip_arch = if use_hybrid {
            env::var("HIP_HOT_ARCH")
                .or_else(|_| env::var("HIP_ARCH"))
                .unwrap_or_else(|_| "gfx1100,gfx1201,gfx1151".to_string())
        } else {
            env::var("HIP_ARCH").unwrap_or_else(|_| "gfx1151".to_string())
        };
        // Keep the gfx1151 Wave32 specializations out of hybrid and fat binaries.
        let strix_halo = !use_hybrid && hip_arch.trim() == "gfx1151";
        if strix_halo {
            println!("cargo:rustc-cfg=strix_halo");
        }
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
        println!("cargo:rerun-if-changed=hip/qsa_select.cuh");
        println!("cargo:rerun-if-changed=hip/qsa_tiles.cuh");
        println!("cargo:rerun-if-changed=hip/prefill_wmma.cuh");
        println!("cargo:rerun-if-changed=hip/prefill_strix.cuh");
        println!("cargo:rerun-if-changed=hip/strix_top16.cuh");
        let mut objs = Vec::new();
        for f in &hip_files {
            println!("cargo:rerun-if-changed={f}");
            let stem = PathBuf::from(f).file_stem().unwrap().to_str().unwrap().to_string();
            let obj = out_dir.join(format!("{stem}.o"));
            let mut args: Vec<String> = vec![
                "-O3".into(),
                "-std=c++17".into(),
                "-ffast-math".into(),
                "-fPIC".into(),
                "-Wno-unused-value".into(),
                "-Icuda".into(),
                "-Ihip".into(),
            ];
            if strix_halo {
                args.push("-DFC_STRIX_HALO=1".into());
            }
            push_hip_arch_args(&mut args, &hip_arch);
            args.extend(["-c".into(), (*f).into(), "-o".into(), obj.to_str().unwrap().into()]);
            let status = Command::new(&hipcc)
                .args(&args)
                .status()
                .expect("failed to invoke hipcc");
            assert!(status.success(), "hipcc failed compiling {f}");
            objs.push(obj);
        }

        if use_hybrid {
            let cold_arch = env::var("HIP_COLD_ARCH").unwrap_or_else(|_| "gfx1151".to_string());
            println!("cargo:rerun-if-changed=hip/cold_moe.hip");
            let cold_obj = out_dir.join("cold_moe.o");
            let is_debug = env::var("PROFILE").as_deref() == Ok("debug");
            let dbg_flag = if is_debug {
                "-DFERRENCE_HIP_DEBUG_SYNC_DEFAULT=1"
            } else {
                "-DFERRENCE_HIP_DEBUG_SYNC_DEFAULT=0"
            };
            let mut args: Vec<String> = vec![
                "-O3".into(),
                "-std=c++17".into(),
                "-ffast-math".into(),
                "-fPIC".into(),
                "-Wno-unused-value".into(),
                dbg_flag.into(),
                "-Icuda".into(),
                "-Ihip".into(),
            ];
            push_hip_arch_args(&mut args, &cold_arch);
            args.extend(["-c".into(), "hip/cold_moe.hip".into(), "-o".into(), cold_obj.to_str().unwrap().into()]);
            let status = Command::new(&hipcc)
                .args(&args)
                .status()
                .expect("failed to invoke hipcc for hip/cold_moe.hip");
            assert!(status.success(), "hipcc failed compiling hip/cold_moe.hip");
            objs.push(cold_obj);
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
        if default_rocm_lib.exists() {
            println!("cargo:rustc-link-search=native=/opt/rocm/lib");
            println!("cargo:rustc-link-arg=-Wl,-rpath,/opt/rocm/lib");
        }
        println!("cargo:rustc-link-search=native=/usr/lib64");
        println!("cargo:rustc-link-lib=static=ferrence_hip");
        println!("cargo:rustc-link-lib=dylib=amdhip64");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    } else {
        let nvcc = env::var("NVCC").unwrap_or_else(|_| "/usr/local/cuda/bin/nvcc".to_string());
        let cu_files = [
            "cuda/probe.cu",
            "cuda/gemv.cu",
            "cuda/qwen4_ops.cu",
            "cuda/dflash_ops.cu",
            "cuda/prefill_blas.cu",
        ];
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
                    "-gencode", "arch=compute_80,code=sm_80",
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
        println!("cargo:rustc-link-lib=dylib=cublas");
        println!("cargo:rustc-link-lib=dylib=stdc++");

        if use_hybrid {
            let hipcc = env::var("HIPCC").unwrap_or_else(|_| default_hipcc.to_string());
            let hip_arch = env::var("HIP_COLD_ARCH")
                .or_else(|_| env::var("HIP_ARCH"))
                .unwrap_or_else(|_| "gfx1151".to_string());
            println!("cargo:rerun-if-changed=hip/cold_moe.hip");
            println!("cargo:rerun-if-changed=hip/prefill_wmma.cuh");
            println!("cargo:rerun-if-changed=hip/quant_common.cuh");
            println!("cargo:rerun-if-changed=hip/hip_compat.h");
            let cold_obj = out_dir.join("cold_moe.o");
            let is_debug = env::var("PROFILE").as_deref() == Ok("debug");
            let dbg_flag = if is_debug {
                "-DFERRENCE_HIP_DEBUG_SYNC_DEFAULT=1"
            } else {
                "-DFERRENCE_HIP_DEBUG_SYNC_DEFAULT=0"
            };
            let mut args: Vec<String> = vec![
                "-O3".into(),
                "-std=c++17".into(),
                "-ffast-math".into(),
                "-fPIC".into(),
                "-Wno-unused-value".into(),
                dbg_flag.into(),
                "-Icuda".into(),
                "-Ihip".into(),
            ];
            push_hip_arch_args(&mut args, &hip_arch);
            args.extend(["-c".into(), "hip/cold_moe.hip".into(), "-o".into(), cold_obj.to_str().unwrap().into()]);
            let status = Command::new(&hipcc)
                .args(&args)
                .status()
                .expect("failed to invoke hipcc for hip/cold_moe.hip");
            assert!(status.success(), "hipcc failed compiling hip/cold_moe.hip");

            let cold_lib = out_dir.join("libferrence_hip_cold.a");
            let status = Command::new("ar")
                .arg("rcs")
                .arg(&cold_lib)
                .arg(&cold_obj)
                .status()
                .expect("failed to archive libferrence_hip_cold.a");
            assert!(status.success(), "ar failed for libferrence_hip_cold.a");

            if default_rocm_lib.exists() {
                println!("cargo:rustc-link-search=native=/opt/rocm/lib");
                println!("cargo:rustc-link-arg=-Wl,-rpath,/opt/rocm/lib");
            }
            println!("cargo:rustc-link-search=native=/usr/lib64");
            println!("cargo:rustc-link-lib=static=ferrence_hip_cold");
            println!("cargo:rustc-link-lib=dylib=amdhip64");
            println!("cargo:rustc-link-lib=dylib=stdc++");
        }
    }
}
