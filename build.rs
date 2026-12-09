use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/gpu/metal.m");
    println!("cargo:rerun-if-changed=src/gpu/ntt.metal");
    println!("cargo:rerun-if-changed=src/cpu_merge.c");
    println!("cargo::rustc-check-cfg=cfg(has_metallib)");
    // FLINT's headers, including its small-prime FFT internals, and the GMP
    // headers they include.
    let includes = ["DEP_FLINT_INCLUDE_DIR", "DEP_GMP_INCLUDE_DIR"]
        .map(|key| env::var(key).unwrap_or_else(|_| panic!("{key} is not set by the -sys crate")));
    cc::Build::new()
        .file("src/cpu_merge.c")
        .includes(&includes)
        .flag("-O3")
        .compile("pimerge");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
        let air = out_dir.join("ntt.air");
        let metallib = out_dir.join("ntt.metallib");
        let air_ok = Command::new("xcrun")
            .args([
                "-sdk",
                "macosx",
                "metal",
                "-O2",
                "-c",
                "src/gpu/ntt.metal",
                "-o",
            ])
            .arg(&air)
            .status()
            .is_ok_and(|s| s.success());
        let lib_ok = air_ok
            && Command::new("xcrun")
                .args(["-sdk", "macosx", "metallib"])
                .arg(&air)
                .arg("-o")
                .arg(&metallib)
                .status()
                .is_ok_and(|s| s.success());
        if lib_ok {
            println!("cargo:rustc-cfg=has_metallib");
        }
        cc::Build::new()
            .file("src/gpu/metal.m")
            .flag("-fobjc-arc")
            .flag("-O2")
            .compile("pigpu");
        // Metal and Foundation load at runtime; see metal.m.
        println!("cargo:rustc-link-lib=objc");
    }
}
