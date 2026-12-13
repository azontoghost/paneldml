// crates/paneldml-stata/build.rs
fn main() {
    println!("cargo:rerun-if-changed=vendor/spi/spi_shim.c");
    println!("cargo:rerun-if-changed=vendor/spi/spi_mock.c");
    println!("cargo:rerun-if-changed=vendor/spi/stplugin.c");
    println!("cargo:rerun-if-changed=vendor/spi/stplugin.h");

    let use_mock = std::env::var_os("CARGO_FEATURE_MOCK_SPI").is_some()
        || !std::path::Path::new("vendor/spi/stplugin.h").exists();

    let mut build = cc::Build::new();
    if use_mock {
        build.file("vendor/spi/spi_mock.c");
    } else {
        build
            .file("vendor/spi/stplugin.c")
            .file("vendor/spi/spi_shim.c")
            .include("vendor/spi");
        match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
            Ok("windows") => {
                build.define("SYSTEM", "STWIN32");
            }
            Ok("macos") => {
                build.define("SYSTEM", "APPLEMAC");
            }
            _ => {
                build.define("SYSTEM", "OPUNIX");
            }
        }
    }
    build.compile("stplugin_spi");
}
