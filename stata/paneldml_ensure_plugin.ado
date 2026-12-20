*! version 0.1.0  20dec2026  Platform-aware Stata SPI plugin loader
program define paneldml_ensure_plugin
    version 17.0
    capture program list paneldml_plugin
    if _rc == 0 exit
    local os = lower("`c(os)'")
    local mach = lower("`c(machine_type)'")
    local arch "linux64"
    if "`os'" == "windows" local arch "win64"
    else if "`os'" == "macosx" local arch = cond(strpos("`mach'", "arm") > 0 | strpos("`mach'", "apple") > 0, "mac_arm64", "mac_x86_64")
    local pname "paneldml_`arch'.plugin"
    capture program define paneldml_plugin, plugin using("`pname'")
    if _rc == 0 exit
    local pdir "`c(sysdir_plus)'p"
    capture mkdir "`pdir'"
    local dest "`pdir'/`pname'"
    local url "https://github.com/azontoghost/paneldml/releases/latest/download/`pname'"
    capture confirm file "`dest'"
    if _rc != 0 {
        di as text "Downloading prebuilt Rust plugin `pname' from GitHub Releases..."
        capture noisily copy "`url'" "`dest'", replace
        if _rc != 0 {
            di as error "Failed to download `pname'. Download `paneldml_stata_bundle.zip` manually from:"
            di as error "  https://github.com/azontoghost/paneldml/releases/latest"
            di as error "and place `pname' in `pdir' or your current ado directory."
            exit _rc
        }
    }
    capture program define paneldml_plugin, plugin using("`dest'")
    if _rc != 0 {
        di as text "Cached plugin `pname' failed to load (rc=" _rc "); refreshing from GitHub Releases..."
        capture noisily copy "`url'" "`dest'", replace
        if _rc != 0 {
            di as error "Failed to refresh `pname' from `url'."
            exit _rc
        }
        program define paneldml_plugin, plugin using("`dest'")
    }
end
