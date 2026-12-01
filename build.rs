fn main() {
    println!("cargo:rerun-if-changed=src/gpu/metal.m");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        cc::Build::new()
            .file("src/gpu/metal.m")
            .flag("-fobjc-arc")
            .flag("-O2")
            .compile("pigpu");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
}
