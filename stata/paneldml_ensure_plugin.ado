*! version 0.1.0  20dec2026  Platform-aware Stata SPI plugin loader
program define paneldml_ensure_plugin
    version 17.0
    * Detect if plugin is already loaded without dropping/reloading it (which would clear LAST_FIT)
    capture plugin call paneldml_plugin, "__ping__"
    if _rc != 199 exit

    local os = lower("`c(os)'")
    local mach = lower("`c(machine_type)'")
    local arch "linux64"
    if "`os'" == "windows" local arch "win64"
    else if "`os'" == "macosx" local arch = cond(strpos("`mach'", "arm") > 0 | strpos("`mach'", "apple") > 0, "mac_arm64", "mac_x86_64")
    local pname "paneldml_`arch'.plugin"

    * Try loading from adopath first via top-level runner (Stata forbids nested program define)
    capture _paneldml_load_plugin "`pname'"
    if _rc == 0 exit

    local pdir = subinstr("`c(sysdir_plus)'p", "\", "/", .)
    capture mkdir "`pdir'"
    local dest "`pdir'/`pname'"
    local url "https://github.com/azontoghost/paneldml/releases/latest/download/`pname'"

    capture confirm file "`dest'"
    if _rc != 0 {
        di as text "Downloading prebuilt Rust plugin `pname' from GitHub Releases..."
        capture copy "`url'" "`dest'", replace
        if _rc != 0 {
            di as error "Failed to download `pname'. Download `paneldml_stata_bundle.zip` manually from:"
            di as error "  https://github.com/azontoghost/paneldml/releases/latest"
            di as error "and place `pname' in `pdir' or your current ado directory."
            exit _rc
        }
    }

    capture _paneldml_load_plugin "`dest'"
    if _rc != 0 {
        di as text "Refreshing cached plugin `pname' from GitHub Releases..."
        capture copy "`url'" "`dest'", replace
        if _rc != 0 {
            di as error "Failed to refresh `pname' from `url'."
            exit _rc
        }
        capture _paneldml_load_plugin "`dest'"
        if _rc != 0 {
            local rc = _rc
            di as error "Failed to load Stata plugin `dest' (rc=`rc')."
            exit `rc'
        }
    }
end

program define _paneldml_load_plugin
    version 17.0
    args plugin_path
    tempfile loader
    tempname fh
    quietly file open `fh' using "`loader'", write text
    file write `fh' "capture program drop paneldml_plugin" _n
    file write `fh' `"program paneldml_plugin, plugin using("`plugin_path'")"' _n
    file close `fh'
    capture quietly run "`loader'"
    exit _rc
end
