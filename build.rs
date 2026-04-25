fn main() {
    #[cfg(target_os = "macos")]
    {
        println!("cargo:rerun-if-changed=platform/accessibility_darwin.m");
        println!("cargo:rerun-if-changed=platform/screen_capture_darwin.m");
        cc::Build::new()
            .file("platform/accessibility_darwin.m")
            .file("platform/screen_capture_darwin.m")
            .flag("-fobjc-arc")
            .compile("work_darwin");
        println!("cargo:rustc-link-lib=framework=ApplicationServices");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=AppKit");
        println!("cargo:rustc-link-lib=framework=ScreenCaptureKit");
    }
}
