// crates/paneldml-stata/build.rs
fn main() {
    println!("cargo:rerun-if-changed=vendor/spi/spi_shim.c");
    println!("cargo:rerun-if-changed=vendor/spi/spi_mock.c");
    println!("cargo:rerun-if-changed=vendor/spi/stplugin.c");
    println!("cargo:rerun-if-changed=vendor/spi/stplugin.h");

    let use_mock = std::env::var_os("CARGO_FEATURE_MOCK_SPI").is_some();

    let mut build = cc::Build::new();
    if use_mock {
        build.file("vendor/spi/spi_mock.c");
    } else {
        assert!(
            std::path::Path::new("vendor/spi/stplugin.h").exists()
                && std::path::Path::new("vendor/spi/stplugin.c").exists(),
            "Missing vendor/spi/stplugin.h or stplugin.c for non-mock Stata SPI build"
        );
        build
            .file("vendor/spi/stplugin.c")
            .file("vendor/spi/spi_shim.c")
            .include("vendor/spi");
        match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
            Ok("windows") => {
                build.define("SYSTEM", "STWIN32");
                if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
                    println!("cargo:rustc-cdylib-link-arg=/EXPORT:pginit");
                }
            }
            Ok("macos") => {
                build.define("SYSTEM", "APPLEMAC");
                println!("cargo:rustc-cdylib-link-arg=-Wl,-u,_pginit");
            }
            _ => {
                build.define("SYSTEM", "OPUNIX");
                println!("cargo:rustc-cdylib-link-arg=-Wl,-u,pginit");
            }
        }
    }
    build.compile("stplugin_spi");
}
