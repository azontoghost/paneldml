// crates/paneldml-stata/vendor/spi/spi_shim.c
#include "stplugin.h"

ST_plugin *_stata_ = 0;

ST_retcode spi_pginit(void *p) {
    _stata_ = (ST_plugin *)p;
    return SD_PLUGINVER;
}

ST_int     spi_in1(void)                                          { return SF_in1(); }
ST_int     spi_in2(void)                                          { return SF_in2(); }
ST_boolean spi_ifobs(ST_int obs)                                  { return SF_ifobs(obs); }
ST_retcode spi_vdata(ST_int var, ST_int obs, ST_double *z)        { return SF_vdata(var, obs, z); }
ST_retcode spi_vstore(ST_int var, ST_int obs, ST_double v)        { return SF_vstore(var, obs, v); }
ST_boolean spi_is_missing(ST_double z)                            { return SF_is_missing(z); }
ST_retcode spi_mat_store(char *mat, ST_int row, ST_int col, ST_double v) {
    return SF_mat_store(mat, row, col, v);
}
ST_retcode spi_scal_save(char *scal, ST_double v)                 { return SF_scal_save(scal, v); }
ST_retcode spi_macro_save(char *mac, char *val)                   { return SF_macro_save(mac, val); }
ST_retcode spi_display(char *s)                                   { return SF_display(s); }
ST_retcode spi_error(char *s)                                     { return SF_error(s); }

// ---------------------------------------------------------------------------
// crates/paneldml-stata/build.rs
// ---------------------------------------------------------------------------
// fn main() {
//     println!("cargo:rerun-if-changed=vendor/spi/stplugin.c");
//     println!("cargo:rerun-if-changed=vendor/spi/stplugin.h");
//     println!("cargo:rerun-if-changed=vendor/spi/spi_shim.c");
//     let mut build = cc::Build::new();
//     build.file("vendor/spi/stplugin.c").file("vendor/spi/spi_shim.c").include("vendor/spi");
//     match std::env::var("CARGO_CFG_TARGET_OS").as_deref() {
//         Ok("windows") => { build.define("SYSTEM", "STWIN32"); }
//         Ok("macos")   => { build.define("SYSTEM", "APPLEMAC"); }
//         _             => { build.define("SYSTEM", "OPUNIX"); }
//     }
//     build.compile("stplugin_spi");
// }
