//! Sandboxed pure-Rust Win64 OS HLE extensions (`advapi32`, `bcrypt`, `ole32`/`combase`,
//! `shell32`/`shlwapi`, and `mfplat`), built from public Windows SDK and FIPS 180-4 specs
//! with zero external crates and zero host registry/filesystem escapes.

macro_rules! win64_abi_fn {
    ($(#[$meta:meta])* $name:ident($($arg:ident : $ty:ty),* $(,)?) -> $ret:ty $body:block) => {
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        $(#[$meta])*
        #[cfg(target_arch = "x86_64")]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "win64" fn $name($($arg: $ty),*) -> $ret $body
        /// Win64 ABI HLE export entrypoint.
        ///
        /// # Safety
        /// Caller must pass valid Win64 ABI guest pointers conforming to Windows SDK contracts.
        $(#[$meta])*
        #[cfg(not(target_arch = "x86_64"))]
        #[allow(clippy::too_many_arguments)]
        pub unsafe extern "system" fn $name($($arg: $ty),*) -> $ret $body
    };
}

pub mod advapi32;
pub mod alacritty_ext;
pub mod api_set_ext;
pub mod bcrypt;
pub mod bgfx_wgpu_100;
pub mod cli_batch10_ext;
pub mod cli_batch11_ext;
pub mod cli_batch12_ext;
pub mod cli_batch13_ext;
pub mod cli_batch14_ext;
pub mod cli_batch15_ext;
pub mod cli_batch16_ext;
pub mod cli_batch17_ext;
pub mod cli_batch18_ext;
pub mod cli_batch19_ext;
pub mod cli_batch20_ext;
pub mod cli_batch21_ext;
pub mod cli_batch22_ext;
pub mod cli_batch23_ext;
pub mod cli_batch24_ext;
pub mod cli_batch25_ext;
pub mod cli_batch2_ext;
pub mod cli_batch3_ext;
pub mod cli_batch4_ext;
pub mod cli_batch5_ext;
pub mod cli_batch6_ext;
pub mod cli_batch7_ext;
pub mod cli_batch8_ext;
pub mod cli_batch9_ext;
pub mod cli_batch_ext;
pub mod comctl_comdlg_imm_ext;
pub mod conpty_linux;
pub mod crt_gdi_ext;
pub mod crypt32_ext;
pub mod d3dcompiler_ext;
pub mod dmanip_com;
pub mod dwm_uxtheme_ext;
pub mod engine_ui_sys;
pub mod gdi_framebuffer;
pub mod gdi_raster;
pub mod gdiplus_vec;
pub mod godot_batch2;
pub mod godot_batch3;
pub mod godot_batch4;
pub mod godot_batch5;
pub mod godot_kernel32_batch6;
pub mod godot_kernel32_final;
pub mod godot_msvcrt_gdi_final;
pub mod godot_user32_batch6;
pub mod godot_user32_final_a_m;
pub mod godot_user32_final_n_z;
pub mod gui_apps_batch10;
pub mod gui_apps_batch11;
pub mod gui_apps_batch12;
pub mod gui_apps_batch13;
pub mod gui_apps_batch14;
pub mod gui_apps_batch15;
pub mod gui_apps_batch2;
pub mod gui_apps_batch3;
pub mod gui_apps_batch4;
pub mod gui_apps_batch5;
pub mod gui_apps_batch6;
pub mod gui_apps_batch7;
pub mod gui_apps_batch8;
pub mod gui_apps_batch9;
pub mod gui_apps_ext;
pub mod human_cpp_batch1;
pub mod human_cpp_batch10;
pub mod human_cpp_batch11;
pub mod human_cpp_batch12;
pub mod human_cpp_batch13;
pub mod human_cpp_batch14;
pub mod human_cpp_batch15;
pub mod human_cpp_batch16;
pub mod human_cpp_batch17;
pub mod human_cpp_batch18;
pub mod human_cpp_batch19;
pub mod human_cpp_batch2;
pub mod human_cpp_batch20;
pub mod human_cpp_batch21;
pub mod human_cpp_batch22;
pub mod human_cpp_batch23;
pub mod human_cpp_batch24;
pub mod human_cpp_batch25;
pub mod human_cpp_batch26;
pub mod human_cpp_batch27;
pub mod human_cpp_batch28;
pub mod human_cpp_batch29;
pub mod human_cpp_batch3;
pub mod human_cpp_batch30;
pub mod human_cpp_batch31;
pub mod human_cpp_batch32;
pub mod human_cpp_batch33;
pub mod human_cpp_batch34;
pub mod human_cpp_batch35;
pub mod human_cpp_batch36;
pub mod human_cpp_batch37;
pub mod human_cpp_batch38;
pub mod human_cpp_batch39;
pub mod human_cpp_batch4;
pub mod human_cpp_batch40;
pub mod human_cpp_batch41;
pub mod human_cpp_batch42;
pub mod human_cpp_batch43;
pub mod human_cpp_batch44;
pub mod human_cpp_batch45;
pub mod human_cpp_batch46;
pub mod human_cpp_batch47;
pub mod human_cpp_batch48;
pub mod human_cpp_batch49;
pub mod human_cpp_batch5;
pub mod human_cpp_batch50;
pub mod human_cpp_batch51;
pub mod human_cpp_batch52;
pub mod human_cpp_batch53;
pub mod human_cpp_batch54;
pub mod human_cpp_batch55;
pub mod human_cpp_batch56;
pub mod human_cpp_batch57;
pub mod human_cpp_batch58;
pub mod human_cpp_batch59;
pub mod human_cpp_batch6;
pub mod human_cpp_batch60;
pub mod human_cpp_batch61;
pub mod human_cpp_batch62;
pub mod human_cpp_batch7;
pub mod human_cpp_batch8;
pub mod human_cpp_batch9;
pub mod kernel32_rsrc;
pub(crate) mod keyboard;
pub mod mfplat;
pub mod msvcp140_ext;
pub mod ole32;
pub mod sdl3_raylib_wgpu;
pub mod secur32_ext;
pub mod shell32;
pub mod shlwapi_ext;
pub mod ucrt_cli_ext;
pub mod userenv_net_ext;
pub mod uv_ext;
pub mod version_rsrc;
pub mod wezterm_ext;
pub mod wgl_linux_bridge;
pub mod wgl_wsi_linux;
pub mod winhttp_ext;
pub mod wininet_ext;
pub mod wintrust_ext;
pub mod xinput_ext;

use crate::d3d12_com::Guid;
use crate::resolver::ImportResolution;
use crate::vfs::VfsRouter;
use al_core::FlightRecorder;
use al_loader::canonical_module_name;
use std::sync::{Arc, OnceLock, RwLock};

// ---- Win32 / NTSTATUS / HRESULT Constants ----

pub const ERROR_SUCCESS: u32 = 0;
pub const ERROR_FILE_NOT_FOUND: u32 = 2;
pub const ERROR_ACCESS_DENIED: u32 = 5;
pub const ERROR_INVALID_HANDLE: u32 = 6;
pub const ERROR_INVALID_PARAMETER: u32 = 87;
pub const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
pub const ERROR_MORE_DATA: u32 = 234;
pub const ERROR_NO_MORE_ITEMS: u32 = 259;
pub const ERROR_UNSUPPORTED_TYPE: u32 = 1630;

pub const S_OK: i32 = 0;
pub const S_FALSE: i32 = 1;
pub const E_NOTIMPL: i32 = 0x8000_4001u32 as i32;
pub const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
pub const E_POINTER: i32 = 0x8000_4003u32 as i32;
pub const E_FAIL: i32 = 0x8000_4005u32 as i32;
pub const E_OUTOFMEMORY: i32 = 0x8007_000Eu32 as i32;
pub const E_INVALIDARG: i32 = 0x8007_0057u32 as i32;
pub const HRESULT_FILE_NOT_FOUND: i32 = 0x8007_0002u32 as i32;
pub const RPC_E_CHANGED_MODE: i32 = 0x8001_0106u32 as i32;
pub const CLASS_E_NOAGGREGATION: i32 = 0x8004_0110u32 as i32;
pub const REGDB_E_CLASSNOTREG: i32 = 0x8004_0154u32 as i32;

pub const NTSTATUS_SUCCESS: i32 = 0;
pub const NTSTATUS_UNSUCCESSFUL: i32 = 0xC000_0001u32 as i32;
pub const NTSTATUS_NOT_IMPLEMENTED: i32 = 0xC000_0002u32 as i32;
pub const NTSTATUS_INVALID_HANDLE: i32 = 0xC000_0008u32 as i32;
pub const NTSTATUS_INVALID_PARAMETER: i32 = 0xC000_000Du32 as i32;
pub const NTSTATUS_BUFFER_TOO_SMALL: i32 = 0xC000_0023u32 as i32;
pub const NTSTATUS_NOT_SUPPORTED: i32 = 0xC000_00BBu32 as i32;
pub const NTSTATUS_NOT_FOUND: i32 = 0xC000_0225u32 as i32;

/// Combined per-instance Win64 OS HLE context covering `advapi32`, `bcrypt`, `ole32`/`combase`,
/// `shell32`/`shlwapi`, `mfplat`, Win64 engine UI/system extensions, standalone `msvcrt`/`gdi32`/`shell32` extensions,
/// Godot batch-2 OS extensions (`winmm`, `dbghelp`, `imm32`, `crypt32`, `hid`, `avrt`, `iphlpapi`, `uxtheme`),
/// Godot batch-3 `kernel32`/`user32` extensions, Godot batch-4 `msvcrt`/`gdi32`/`ws2_32`/`ole32`/`ntdll` extensions,
/// `bgfx`/`wgpu-native` non-WGL standalone HLE extensions,
/// Godot batch-5 `dwmapi`/`shell32`/`shlwapi`/`oleaut32` extensions,
/// Godot `kernel32`/`user32` batch-6 extensions,
/// Godot final `kernel32`/`kernelbase` extensions,
/// final Godot `msvcrt`/`gdi32`/`ws2_32` extensions,
/// and Godot final `user32` (`A`-`M` and `N`-`Z`) extensions.
#[derive(Debug)]
pub struct Win64OsExtContext {
    pub advapi32: advapi32::Advapi32State,
    pub bcrypt: bcrypt::BcryptStore,
    pub com: ole32::ComRuntimeState,
    pub shell: shell32::ShellSandboxState,
    pub dwm_uxtheme: dwm_uxtheme_ext::DwmUxThemeState,
    pub comctl_comdlg_imm: comctl_comdlg_imm_ext::ComctlComdlgImmState,
    pub mfplat: mfplat::MfPlatState,
    pub wic: crate::wic_com::WicState,
    pub engine_ui: engine_ui_sys::EngineUiSysState,
    pub crt_gdi: crt_gdi_ext::CrtGdiSandboxState,
    pub godot_batch2: godot_batch2::GodotBatch2State,
    pub godot_batch3: godot_batch3::GodotBatch3State,
    pub godot_batch4: godot_batch4::GodotBatch4State,
    pub godot_kernel32_batch6: godot_kernel32_batch6::GodotKernel32Batch6State,
    pub godot_user32_batch6: godot_user32_batch6::GodotUser32Batch6State,
    pub godot_user32_final_a_m: Arc<godot_user32_final_a_m::GodotUser32FinalAMState>,
    pub godot_user32_final_n_z: godot_user32_final_n_z::GodotUser32FinalNZState,
    pub api_set_ext: api_set_ext::ApiSetExtState,
    pub bgfx_wgpu: bgfx_wgpu_100::BgfxWgpu100State,
    pub godot_batch5: godot_batch5::GodotBatch5State,
    pub godot_kernel32_final: godot_kernel32_final::GodotKernel32FinalState,
    pub godot_msvcrt_gdi_final: godot_msvcrt_gdi_final::GodotMsvcrtGdiFinalState,
    pub d3dcompiler_ext: d3dcompiler_ext::D3dCompilerExtState,
    pub kernel32_rsrc: kernel32_rsrc::Kernel32RsrcState,
    pub version_rsrc: version_rsrc::VersionRsrcState,
    pub winhttp_ext: winhttp_ext::WinHttpState,
    pub wininet_ext: wininet_ext::WinInetState,
    pub secur32_ext: secur32_ext::Secur32State,
    pub userenv_net_ext: userenv_net_ext::UserEnvNetState,
    pub crypt32_ext: crypt32_ext::Crypt32ExtState,
    pub wintrust_ext: wintrust_ext::WinTrustState,
    pub xinput_ext: xinput_ext::XInputExtState,
    pub sdl3_raylib_wgpu: sdl3_raylib_wgpu::Sdl3RaylibWgpuState,
    pub alacritty_ext: alacritty_ext::AlacrittyExtState,
    pub ucrt_cli_ext: ucrt_cli_ext::UcrtCliState,
    pub cli_batch_ext: cli_batch_ext::CliBatchState,
    pub cli_batch2_ext: cli_batch2_ext::CliBatch2State,
    pub cli_batch3_ext: cli_batch3_ext::CliBatch3State,
    pub cli_batch4_ext: cli_batch4_ext::CliBatch4State,
    pub cli_batch5_ext: cli_batch5_ext::CliBatch5State,
    pub cli_batch6_ext: cli_batch6_ext::CliBatch6State,
    pub cli_batch7_ext: cli_batch7_ext::CliBatch7State,
    pub cli_batch8_ext: cli_batch8_ext::CliBatch8State,
    pub cli_batch9_ext: cli_batch9_ext::CliBatch9State,
    pub cli_batch10_ext: cli_batch10_ext::CliBatch10State,
    pub cli_batch11_ext: cli_batch11_ext::CliBatch11State,
    pub cli_batch12_ext: cli_batch12_ext::CliBatch12State,
    pub cli_batch13_ext: cli_batch13_ext::CliBatch13State,
    pub cli_batch14_ext: cli_batch14_ext::CliBatch14State,
    pub cli_batch15_ext: cli_batch15_ext::CliBatch15State,
    pub cli_batch16_ext: cli_batch16_ext::CliBatch16State,
    pub cli_batch17_ext: cli_batch17_ext::CliBatch17State,
    pub cli_batch18_ext: cli_batch18_ext::CliBatch18State,
    pub cli_batch19_ext: cli_batch19_ext::CliBatch19State,
    pub cli_batch20_ext: cli_batch20_ext::CliBatch20State,
    pub cli_batch21_ext: cli_batch21_ext::CliBatch21State,
    pub cli_batch22_ext: cli_batch22_ext::CliBatch22State,
    pub cli_batch23_ext: cli_batch23_ext::CliBatch23State,
    pub cli_batch24_ext: cli_batch24_ext::CliBatch24State,
    pub msvcp140_ext: msvcp140_ext::Msvcp140State,
    pub gui_apps_ext: gui_apps_ext::GuiAppsExtState,
    pub uv_ext: uv_ext::UvExtState,
    pub wgl_linux_bridge: wgl_linux_bridge::WglBridgeState,
    recorder: RwLock<Option<Arc<FlightRecorder>>>,
    threading: RwLock<Option<Arc<crate::threading::ThreadingRuntime>>>,
}

impl Default for Win64OsExtContext {
    fn default() -> Self {
        Self::new()
    }
}

impl Win64OsExtContext {
    /// Creates an isolated, sandboxed Win64 OS HLE state context.
    #[must_use]
    pub fn new() -> Self {
        let keyboard = Arc::new(godot_user32_final_a_m::GodotUser32FinalAMState::new());
        Self {
            advapi32: advapi32::Advapi32State::new(),
            bcrypt: bcrypt::BcryptStore::new(),
            com: ole32::ComRuntimeState::new(),
            shell: shell32::ShellSandboxState::new(),
            dwm_uxtheme: dwm_uxtheme_ext::DwmUxThemeState::new(),
            comctl_comdlg_imm: comctl_comdlg_imm_ext::ComctlComdlgImmState::new(),
            mfplat: mfplat::MfPlatState::new(),
            wic: crate::wic_com::WicState::new(),
            engine_ui: engine_ui_sys::EngineUiSysState::new(),
            crt_gdi: crt_gdi_ext::CrtGdiSandboxState::new(),
            godot_batch2: godot_batch2::GodotBatch2State::new(),
            godot_batch3: godot_batch3::GodotBatch3State::with_keyboard(Arc::clone(&keyboard)),
            godot_batch4: godot_batch4::GodotBatch4State::new(),
            godot_kernel32_batch6: godot_kernel32_batch6::GodotKernel32Batch6State::new(),
            godot_user32_batch6: godot_user32_batch6::GodotUser32Batch6State::new(),
            godot_user32_final_a_m: Arc::clone(&keyboard),
            godot_user32_final_n_z: godot_user32_final_n_z::GodotUser32FinalNZState::with_keyboard(
                Arc::clone(&keyboard),
            ),
            api_set_ext: api_set_ext::ApiSetExtState::new(),
            bgfx_wgpu: bgfx_wgpu_100::BgfxWgpu100State::new(),
            godot_batch5: godot_batch5::GodotBatch5State::new(),
            godot_kernel32_final: godot_kernel32_final::GodotKernel32FinalState::new(),
            godot_msvcrt_gdi_final: godot_msvcrt_gdi_final::GodotMsvcrtGdiFinalState::new(),
            d3dcompiler_ext: d3dcompiler_ext::D3dCompilerExtState::new(),
            kernel32_rsrc: kernel32_rsrc::Kernel32RsrcState::new(),
            version_rsrc: version_rsrc::VersionRsrcState::new(),
            winhttp_ext: winhttp_ext::WinHttpState::new(),
            wininet_ext: wininet_ext::WinInetState::new(),
            secur32_ext: secur32_ext::Secur32State::new(),
            userenv_net_ext: userenv_net_ext::UserEnvNetState::new(),
            crypt32_ext: crypt32_ext::Crypt32ExtState::new(),
            wintrust_ext: wintrust_ext::WinTrustState::new(),
            xinput_ext: xinput_ext::XInputExtState::new(),
            sdl3_raylib_wgpu: sdl3_raylib_wgpu::Sdl3RaylibWgpuState::new(),
            alacritty_ext: alacritty_ext::AlacrittyExtState::new(),
            ucrt_cli_ext: ucrt_cli_ext::UcrtCliState::new(),
            cli_batch_ext: cli_batch_ext::CliBatchState::new(),
            cli_batch2_ext: cli_batch2_ext::CliBatch2State::new(),
            cli_batch3_ext: cli_batch3_ext::CliBatch3State::new(),
            cli_batch4_ext: cli_batch4_ext::CliBatch4State::new(),
            cli_batch5_ext: cli_batch5_ext::CliBatch5State::new(),
            cli_batch6_ext: cli_batch6_ext::CliBatch6State::new(),
            cli_batch7_ext: cli_batch7_ext::CliBatch7State::new(),
            cli_batch8_ext: cli_batch8_ext::CliBatch8State::new(),
            cli_batch9_ext: cli_batch9_ext::CliBatch9State::new(),
            cli_batch10_ext: cli_batch10_ext::CliBatch10State::new(),
            cli_batch11_ext: cli_batch11_ext::CliBatch11State::new(),
            cli_batch12_ext: cli_batch12_ext::CliBatch12State::new(),
            cli_batch13_ext: cli_batch13_ext::CliBatch13State::new(),
            cli_batch14_ext: cli_batch14_ext::CliBatch14State::new(),
            cli_batch15_ext: cli_batch15_ext::CliBatch15State::new(),
            cli_batch16_ext: cli_batch16_ext::CliBatch16State::new(),
            cli_batch17_ext: cli_batch17_ext::CliBatch17State::new(),
            cli_batch18_ext: cli_batch18_ext::CliBatch18State::new(),
            cli_batch19_ext: cli_batch19_ext::CliBatch19State::new(),
            cli_batch20_ext: cli_batch20_ext::CliBatch20State::new(),
            cli_batch21_ext: cli_batch21_ext::CliBatch21State::new(),
            cli_batch22_ext: cli_batch22_ext::CliBatch22State::new(),
            cli_batch23_ext: cli_batch23_ext::CliBatch23State::new(),
            cli_batch24_ext: cli_batch24_ext::CliBatch24State::new(),
            msvcp140_ext: msvcp140_ext::Msvcp140State::new(),
            gui_apps_ext: gui_apps_ext::GuiAppsExtState::new(),
            uv_ext: uv_ext::UvExtState::new(),
            wgl_linux_bridge: wgl_linux_bridge::WglBridgeState::new(),
            recorder: RwLock::new(None),
            threading: RwLock::new(None),
        }
    }

    /// Attaches an optional [`FlightRecorder`] for HLE call telemetry.
    pub fn attach_recorder(&self, recorder: Arc<FlightRecorder>) {
        self.mfplat.attach_recorder(Arc::clone(&recorder));
        self.wic.attach_recorder(Arc::clone(&recorder));
        self.d3dcompiler_ext.attach_recorder(Arc::clone(&recorder));
        self.kernel32_rsrc.attach_recorder(Arc::clone(&recorder));
        self.version_rsrc.attach_recorder(Arc::clone(&recorder));
        self.winhttp_ext.attach_recorder(Arc::clone(&recorder));
        self.wininet_ext.attach_recorder(Arc::clone(&recorder));
        self.secur32_ext.attach_recorder(Arc::clone(&recorder));
        self.userenv_net_ext.attach_recorder(Arc::clone(&recorder));
        self.crypt32_ext.attach_recorder(Arc::clone(&recorder));
        self.wintrust_ext.attach_recorder(Arc::clone(&recorder));
        self.xinput_ext.attach_recorder(Arc::clone(&recorder));
        self.engine_ui.attach_recorder(Arc::clone(&recorder));
        self.godot_batch2.attach_recorder(Arc::clone(&recorder));
        self.godot_batch3.attach_recorder(Arc::clone(&recorder));
        self.godot_batch4.attach_recorder(Arc::clone(&recorder));
        self.godot_kernel32_batch6
            .attach_recorder(Arc::clone(&recorder));
        self.godot_user32_batch6
            .attach_recorder(Arc::clone(&recorder));
        self.godot_user32_final_a_m
            .attach_recorder(Arc::clone(&recorder));
        self.godot_user32_final_n_z
            .attach_recorder(Arc::clone(&recorder));
        self.api_set_ext.attach_recorder(Arc::clone(&recorder));
        self.bgfx_wgpu.attach_recorder(Arc::clone(&recorder));
        self.godot_batch5.attach_recorder(Arc::clone(&recorder));
        self.godot_kernel32_final
            .attach_recorder(Arc::clone(&recorder));
        self.godot_msvcrt_gdi_final
            .attach_recorder(Arc::clone(&recorder));
        self.sdl3_raylib_wgpu.attach_recorder(Arc::clone(&recorder));
        self.alacritty_ext.attach_recorder(Arc::clone(&recorder));
        self.ucrt_cli_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch2_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch3_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch4_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch5_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch6_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch7_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch8_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch9_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch10_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch11_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch12_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch13_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch14_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch15_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch16_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch17_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch18_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch19_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch20_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch21_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch22_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch23_ext.attach_recorder(Arc::clone(&recorder));
        self.cli_batch24_ext.attach_recorder(Arc::clone(&recorder));
        self.msvcp140_ext.attach_recorder(Arc::clone(&recorder));
        self.gui_apps_ext.attach_recorder(Arc::clone(&recorder));
        self.uv_ext.attach_recorder(Arc::clone(&recorder));
        self.wgl_linux_bridge.attach_recorder(Arc::clone(&recorder));
        *self
            .recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(recorder);
    }

    /// Attaches a sandboxed [`VfsRouter`] for `PathFileExistsW`, `MoveFileExW`, and standalone CRT stdio.
    pub fn attach_vfs(&self, vfs: Arc<VfsRouter>) {
        self.shell.attach_vfs(Arc::clone(&vfs));
        self.mfplat.attach_vfs(Arc::clone(&vfs));
        self.wic.attach_vfs(Arc::clone(&vfs));
        self.crt_gdi.attach_vfs(Arc::clone(&vfs));
        self.godot_batch3.attach_vfs(Arc::clone(&vfs));
        self.godot_batch5.attach_vfs(Arc::clone(&vfs));
        self.bgfx_wgpu.attach_vfs(Arc::clone(&vfs));
        self.godot_kernel32_batch6.attach_vfs(Arc::clone(&vfs));
        self.godot_kernel32_final.attach_vfs(Arc::clone(&vfs));
        self.godot_msvcrt_gdi_final.attach_vfs(Arc::clone(&vfs));
        self.sdl3_raylib_wgpu.attach_vfs(Arc::clone(&vfs));
        self.alacritty_ext.attach_vfs(Arc::clone(&vfs));
        self.ucrt_cli_ext.attach_vfs(Arc::clone(&vfs));
        self.cli_batch_ext.attach_vfs(Arc::clone(&vfs));
        self.cli_batch2_ext.attach_vfs(Arc::clone(&vfs));
        self.cli_batch3_ext.attach_vfs(Arc::clone(&vfs));
        self.cli_batch4_ext.attach_vfs(Arc::clone(&vfs));
        self.cli_batch5_ext.attach_vfs(Arc::clone(&vfs));
        self.cli_batch7_ext.attach_vfs(Arc::clone(&vfs));
        self.cli_batch8_ext.attach_vfs(Arc::clone(&vfs));
        self.cli_batch9_ext.attach_vfs(Arc::clone(&vfs));
        self.cli_batch10_ext.attach_vfs(Arc::clone(&vfs));
        self.cli_batch14_ext.attach_vfs(Arc::clone(&vfs));
        self.cli_batch21_ext.attach_vfs(Arc::clone(&vfs));
        self.gui_apps_ext.attach_vfs(Arc::clone(&vfs));
        self.uv_ext.attach_vfs(Arc::clone(&vfs));
        self.version_rsrc.attach_vfs(vfs);
    }

    /// Attaches a [`crate::winsock_sandbox::WinsockSandbox`] for `WSASocketW` / `WSAPoll` / `WSAIoctl` / `WSASend`.
    pub fn attach_winsock(&self, winsock: Arc<crate::winsock_sandbox::WinsockSandbox>) {
        self.cli_batch_ext.attach_winsock(Arc::clone(&winsock));
        self.cli_batch5_ext.attach_winsock(Arc::clone(&winsock));
        self.cli_batch6_ext.attach_winsock(Arc::clone(&winsock));
        self.cli_batch7_ext.attach_winsock(Arc::clone(&winsock));
        self.uv_ext.attach_winsock(winsock);
    }

    /// Attaches a [`crate::threading::ThreadingRuntime`] for `CreateEventExA` / `MsgWaitForMultipleObjects`.
    pub fn attach_threading(&self, threading: Arc<crate::threading::ThreadingRuntime>) {
        *self
            .threading
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(Arc::clone(&threading));
        self.engine_ui.attach_threading(Arc::clone(&threading));
        self.cli_batch5_ext.attach_threading(Arc::clone(&threading));
        self.cli_batch6_ext.attach_threading(Arc::clone(&threading));
        self.cli_batch7_ext.attach_threading(Arc::clone(&threading));
        self.cli_batch8_ext.attach_threading(Arc::clone(&threading));
        self.godot_kernel32_final.attach_threading(threading);
    }

    /// Signals a guest Win32 event handle through the attached [`crate::threading::ThreadingRuntime`].
    pub fn signal_guest_event(&self, handle: u64) -> bool {
        if handle == 0 {
            return false;
        }
        let thr = self
            .threading
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        let Some(thr) = thr else {
            return false;
        };
        let rec = self
            .recorder
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone();
        if let Some(rec) = rec {
            thr.set_event(handle, &rec)
        } else {
            let dummy = FlightRecorder::new(al_core::ProvenanceMetadata::new(
                "os-ext-event-signal",
                "AnotherLayer",
                "dev",
                al_core::HostCpuFeatures::default(),
                false,
                al_core::RunKind::SyntheticUnitHarness,
            ));
            thr.set_event(handle, &dummy)
        }
    }

    /// Attaches a [`crate::window::WindowRuntime`] for monitor/focus/DWM/timer integration.
    pub fn attach_windows(&self, windows: Arc<crate::window::WindowRuntime>) {
        self.engine_ui.attach_windows(Arc::clone(&windows));
        self.godot_batch3.attach_windows(Arc::clone(&windows));
        self.godot_batch5.attach_windows(Arc::clone(&windows));
        self.bgfx_wgpu.attach_windows(Arc::clone(&windows));
        self.godot_user32_batch6
            .attach_windows(Arc::clone(&windows));
        self.godot_user32_final_a_m
            .attach_windows(Arc::clone(&windows));
        self.sdl3_raylib_wgpu.attach_windows(Arc::clone(&windows));
        self.alacritty_ext.attach_windows(Arc::clone(&windows));
        self.godot_user32_final_n_z.attach_windows(windows);
    }

    /// Attaches an optional [`crate::input::InputRuntime`] for XInput controller delegation.
    pub fn attach_input(&self, input: Arc<crate::input::InputRuntime>) {
        self.xinput_ext.attach_input(input);
    }

    /// Attaches an optional guest `SetLastError` callback.
    pub fn attach_last_error_setter(&self, setter: Option<fn(u32)>) {
        self.engine_ui.attach_last_error_setter(setter);
        self.godot_batch2.attach_last_error_setter(setter);
        self.godot_batch3.attach_last_error_setter(setter);
        self.godot_batch4.attach_last_error_setter(setter);
        self.godot_kernel32_batch6.attach_last_error_setter(setter);
        self.godot_user32_batch6.attach_last_error_setter(setter);
        self.godot_user32_final_a_m.attach_last_error_setter(setter);
        self.godot_user32_final_n_z.attach_last_error_setter(setter);
        self.api_set_ext.attach_last_error_setter(setter);
        self.bgfx_wgpu.attach_last_error_setter(setter);
        self.godot_batch5.attach_last_error_setter(setter);
        self.godot_kernel32_final.attach_last_error_setter(setter);
        self.godot_msvcrt_gdi_final.attach_last_error_setter(setter);
        self.kernel32_rsrc.attach_last_error_setter(setter);
        self.version_rsrc.attach_last_error_setter(setter);
        self.winhttp_ext.attach_last_error_setter(setter);
        self.wininet_ext.attach_last_error_setter(setter);
        self.secur32_ext.attach_last_error_setter(setter);
        self.userenv_net_ext.attach_last_error_setter(setter);
        self.crypt32_ext.attach_last_error_setter(setter);
        self.wintrust_ext.attach_last_error_setter(setter);
        self.sdl3_raylib_wgpu.attach_last_error_setter(setter);
        self.alacritty_ext.attach_last_error_setter(setter);
        self.ucrt_cli_ext.attach_last_error_setter(setter);
        self.cli_batch_ext.attach_last_error_setter(setter);
        self.cli_batch2_ext.attach_last_error_setter(setter);
        self.cli_batch3_ext.attach_last_error_setter(setter);
        self.cli_batch4_ext.attach_last_error_setter(setter);
        self.cli_batch5_ext.attach_last_error_setter(setter);
        self.cli_batch6_ext.attach_last_error_setter(setter);
        self.cli_batch7_ext.attach_last_error_setter(setter);
        self.cli_batch8_ext.attach_last_error_setter(setter);
        self.cli_batch9_ext.attach_last_error_setter(setter);
        self.cli_batch10_ext.attach_last_error_setter(setter);
        self.cli_batch11_ext.attach_last_error_setter(setter);
        self.cli_batch12_ext.attach_last_error_setter(setter);
        self.cli_batch14_ext.attach_last_error_setter(setter);
        self.cli_batch15_ext.attach_last_error_setter(setter);
        self.cli_batch16_ext.attach_last_error_setter(setter);
        self.cli_batch17_ext.attach_last_error_setter(setter);
        self.cli_batch18_ext.attach_last_error_setter(setter);
        self.cli_batch19_ext.attach_last_error_setter(setter);
        self.cli_batch20_ext.attach_last_error_setter(setter);
        self.cli_batch21_ext.attach_last_error_setter(setter);
        self.cli_batch22_ext.attach_last_error_setter(setter);
        self.cli_batch23_ext.attach_last_error_setter(setter);
        self.cli_batch24_ext.attach_last_error_setter(setter);
        self.msvcp140_ext.attach_last_error_setter(setter);
        self.uv_ext.attach_last_error_setter(setter);
    }

    /// Detaches runtime-scoped hooks when guest execution exits.
    pub fn detach_runtime_hooks(&self) {
        self.mfplat.detach_runtime_hooks();
        self.wic.detach_runtime_hooks();
        self.d3dcompiler_ext.detach_runtime_hooks();
        self.kernel32_rsrc.detach_runtime_hooks();
        self.version_rsrc.detach_runtime_hooks();
        self.winhttp_ext.detach_runtime_hooks();
        self.wininet_ext.detach_runtime_hooks();
        self.secur32_ext.detach_runtime_hooks();
        self.userenv_net_ext.detach_runtime_hooks();
        self.crypt32_ext.detach_runtime_hooks();
        self.wintrust_ext.detach_runtime_hooks();
        self.xinput_ext.detach_runtime_hooks();
        self.engine_ui.detach_runtime_hooks();
        self.godot_batch2.detach_runtime_hooks();
        self.godot_batch3.detach_runtime_hooks();
        self.godot_batch4.detach_runtime_hooks();
        self.godot_kernel32_batch6.detach_runtime_hooks();
        self.godot_user32_batch6.detach_runtime_hooks();
        self.godot_user32_final_a_m.detach_runtime_hooks();
        self.godot_user32_final_n_z.detach_runtime_hooks();
        self.api_set_ext.detach_runtime_hooks();
        self.bgfx_wgpu.detach_runtime_hooks();
        self.godot_batch5.detach_runtime_hooks();
        self.godot_kernel32_final.detach_runtime_hooks();
        self.godot_msvcrt_gdi_final.detach_runtime_hooks();
        self.sdl3_raylib_wgpu.detach_runtime_hooks();
        self.alacritty_ext.detach_runtime_hooks();
        self.ucrt_cli_ext.detach_runtime_hooks();
        self.cli_batch_ext.detach_runtime_hooks();
        self.cli_batch2_ext.detach_runtime_hooks();
        self.cli_batch3_ext.detach_runtime_hooks();
        self.cli_batch4_ext.detach_runtime_hooks();
        self.cli_batch5_ext.detach_runtime_hooks();
        self.cli_batch6_ext.detach_runtime_hooks();
        self.cli_batch7_ext.detach_runtime_hooks();
        self.cli_batch8_ext.detach_runtime_hooks();
        self.cli_batch9_ext.detach_runtime_hooks();
        self.cli_batch10_ext.detach_runtime_hooks();
        self.cli_batch11_ext.detach_runtime_hooks();
        self.cli_batch12_ext.detach_runtime_hooks();
        self.cli_batch13_ext.detach_runtime_hooks();
        self.cli_batch14_ext.detach_runtime_hooks();
        self.cli_batch15_ext.detach_runtime_hooks();
        self.cli_batch16_ext.detach_runtime_hooks();
        self.cli_batch17_ext.detach_runtime_hooks();
        self.cli_batch18_ext.detach_runtime_hooks();
        self.cli_batch19_ext.detach_runtime_hooks();
        self.cli_batch20_ext.detach_runtime_hooks();
        self.cli_batch21_ext.detach_runtime_hooks();
        self.cli_batch22_ext.detach_runtime_hooks();
        self.cli_batch23_ext.detach_runtime_hooks();
        self.cli_batch24_ext.detach_runtime_hooks();
        self.msvcp140_ext.detach_runtime_hooks();
        self.gui_apps_ext.detach_runtime_hooks();
        self.uv_ext.detach_runtime_hooks();
        if std::ptr::eq(self, default_os_ext()) {
            human_cpp_batch1::set_accelerator_hooks(None);
        }
        *self
            .recorder
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// Applies manifest-declared DPI awareness from `al_loader::extract_decoded_manifest_in_pe`.
    pub fn apply_manifest_dpi_awareness(&self, awareness: al_loader::resources::DpiAwareness) {
        use al_loader::resources::DpiAwareness;
        match awareness {
            DpiAwareness::Unaware => {
                self.godot_user32_batch6.set_process_dpi_aware(false);
                self.engine_ui.set_dpi_awareness(0);
                let _ = self.engine_ui.set_dpi_awareness_context(-1);
            }
            DpiAwareness::System => {
                self.godot_user32_batch6.set_process_dpi_aware(true);
                self.engine_ui.set_dpi_awareness(1);
                let _ = self.engine_ui.set_dpi_awareness_context(-2);
            }
            DpiAwareness::PerMonitor => {
                self.godot_user32_batch6.set_process_dpi_aware(true);
                self.engine_ui.set_dpi_awareness(2);
                let _ = self.engine_ui.set_dpi_awareness_context(-3);
            }
            DpiAwareness::PerMonitorV2 => {
                self.godot_user32_batch6.set_process_dpi_aware(true);
                self.engine_ui.set_dpi_awareness(2);
                let _ = self.engine_ui.set_dpi_awareness_context(-4);
            }
            DpiAwareness::Unknown => {}
        }
    }

    /// Resets manifest/process DPI awareness state back to defaults.
    pub fn reset_manifest_dpi_awareness(&self) {
        self.godot_user32_batch6.set_process_dpi_aware(false);
        self.engine_ui.reset_dpi_awareness();
    }

    pub(crate) fn recorder(&self) -> Option<&FlightRecorder> {
        // Return None when accessed without explicit lifetime-scoped clone; callers needing
        // telemetry pass `&FlightRecorder` to the direct Rust methods, while Win64 ABI exports
        // stay lock-free on the recorder handle when unattached.
        let _ = &self.recorder;
        None
    }
}

static DEFAULT_OS_EXT: OnceLock<Win64OsExtContext> = OnceLock::new();

/// Returns the process-wide default [`Win64OsExtContext`] backing Win64 ABI exports.
#[must_use]
pub fn default_os_ext() -> &'static Win64OsExtContext {
    DEFAULT_OS_EXT.get_or_init(Win64OsExtContext::new)
}

/// Classifies Win64 OS extension symbols for `al-hle::resolver::classify_import`.
#[must_use]
pub fn classify_win64_os_symbol(module_stem: &str, name: &str) -> Option<ImportResolution> {
    let canonical = canonical_module_name(module_stem);
    match (canonical.as_str(), name) {
        (
            "advapi32.dll",
            "RegOpenKeyExW"
            | "RegOpenKeyExA"
            | "RegCreateKeyExW"
            | "RegCreateKeyExA"
            | "RegQueryValueExW"
            | "RegQueryValueExA"
            | "RegSetValueExW"
            | "RegSetValueExA"
            | "RegCloseKey"
            | "RegEnumKeyExW"
            | "RegEnumValueW"
            | "RegDeleteValueW"
            | "RegDeleteTreeW"
            | "RegGetValueW"
            | "RegGetValueA"
            | "RegCreateKeyTransactedW"
            | "RegOpenKeyTransactedW"
            | "CryptAcquireContextW"
            | "CryptAcquireContextA"
            | "CryptGenRandom"
            | "CryptReleaseContext"
            | "SystemFunction036",
        ) => Some(ImportResolution::HleImplemented),
        ("advapi32.dll", "EventRegister" | "EventUnregister" | "EventWrite") => {
            Some(ImportResolution::HleStubbed)
        }
        (
            "bcrypt.dll",
            "BCryptGenRandom"
            | "BCryptOpenAlgorithmProvider"
            | "BCryptCloseAlgorithmProvider"
            | "BCryptGetProperty"
            | "BCryptSetProperty"
            | "BCryptCreateHash"
            | "BCryptHashData"
            | "BCryptFinishHash"
            | "BCryptDestroyHash"
            | "BCryptDuplicateHash"
            | "BCryptHash"
            | "BCryptGenerateSymmetricKey"
            | "BCryptDestroyKey"
            | "BCryptExportKey"
            | "BCryptImportKey"
            | "BCryptEncrypt"
            | "BCryptDecrypt"
            | "BCryptDeriveKeyPBKDF2"
            | "BCryptGenerateKeyPair"
            | "BCryptFinalizeKeyPair"
            | "BCryptImportKeyPair"
            | "BCryptSignHash"
            | "BCryptVerifySignature"
            | "BCryptSecretAgreement"
            | "BCryptDeriveKey"
            | "BCryptDestroySecret"
            | "BCryptKeyDerivation"
            | "BCryptDeriveKeyCapi",
        ) => Some(ImportResolution::HleImplemented),
        ("bcryptprimitives.dll", "ProcessPrng") => Some(ImportResolution::HleImplemented),
        (
            "ole32.dll" | "combase.dll",
            "CoInitialize"
            | "CoInitializeEx"
            | "CoUninitialize"
            | "RoInitialize"
            | "RoUninitialize"
            | "RoGetActivationFactory"
            | "CoIncrementMTAUsage"
            | "CoDecrementMTAUsage"
            | "CoTaskMemAlloc"
            | "CoTaskMemRealloc"
            | "CoTaskMemFree"
            | "CoCreateGuid"
            | "StringFromGUID2"
            | "PropVariantClear"
            | "CoCreateInstance",
        ) => Some(ImportResolution::HleImplemented),
        (
            "shell32.dll",
            "SHGetKnownFolderPath"
            | "SHGetFolderPathA"
            | "SHGetFolderPathW"
            | "SHGetSpecialFolderPathA"
            | "SHGetSpecialFolderPathW"
            | "CommandLineToArgvW"
            | "DragQueryFileA"
            | "ExtractIconExW"
            | "SHGetFileInfoW"
            | "ShellExecuteExW",
        ) => Some(ImportResolution::HleImplemented),
        ("shell32.dll", "DragQueryFileW" | "ShellExecuteA" | "ShellExecuteW") => {
            Some(ImportResolution::HleStubbed)
        }
        (
            "msvcrt.dll" | "ucrtbase.dll",
            "fseek" | "_fseeki64" | "ftell" | "_ftelli64" | "feof" | "ferror" | "fgets" | "fopen_s"
            | "_wfopen_s" | "_wstat64" | "_wchdir" | "_wgetcwd" | "strcpy" | "strncpy" | "strcpy_s"
            | "strcat_s" | "strtol" | "tolower" | "qsort" | "bsearch" | "acos" | "acosf" | "asin"
            | "asinf" | "atan" | "atanf",
        ) => Some(ImportResolution::HleImplemented),
        (
            "gdi32.dll",
            "CreateCompatibleDC"
            | "DeleteDC"
            | "CreateCompatibleBitmap"
            | "CreateDIBSection"
            | "DeleteObject"
            | "SelectObject"
            | "BitBlt"
            | "GetTextExtentPoint32W",
        ) => Some(ImportResolution::HleImplemented),
        (
            "shlwapi.dll",
            "PathFileExistsA"
            | "PathFileExistsW"
            | "PathRemoveFileSpecA"
            | "PathRemoveFileSpecW"
            | "PathFindExtensionA"
            | "PathFindExtensionW"
            | "PathCanonicalizeA"
            | "PathCanonicalizeW"
            | "PathCombineA"
            | "PathCombineW"
            | "PathFindFileNameA"
            | "PathFindFileNameW"
            | "PathStripPathA"
            | "PathStripPathW"
            | "PathRenameExtensionA"
            | "PathRenameExtensionW"
            | "PathAddBackslashA"
            | "PathAddBackslashW"
            | "PathRemoveBackslashA"
            | "PathRemoveBackslashW"
            | "PathIsRelativeW"
            | "PathIsDirectoryA"
            | "PathIsDirectoryW"
            | "PathMatchSpecA"
            | "PathMatchSpecW"
            | "StrStrA"
            | "StrStrW"
            | "StrStrIA"
            | "StrStrIW"
            | "StrChrA"
            | "StrChrW"
            | "StrChrIA"
            | "StrChrIW"
            | "StrRChrA"
            | "StrRChrW"
            | "StrCmpNIA"
            | "StrCmpNIW"
            | "StrCmpLogicalW"
            | "UrlCanonicalizeA"
            | "UrlCanonicalizeW"
            | "UrlCombineA"
            | "UrlCombineW"
            | "UrlEscapeA"
            | "UrlEscapeW"
            | "UrlUnescapeA"
            | "UrlUnescapeW"
            | "UrlIsA"
            | "UrlIsW"
            | "SHCreateMemStream",
        ) => Some(ImportResolution::HleImplemented),
        (
            "mfplat.dll",
            "MFStartup"
            | "MFShutdown"
            | "MFLockPlatform"
            | "MFUnlockPlatform"
            | "MFCreateAttributes"
            | "MFCreateMediaType"
            | "MFCreateMemoryBuffer"
            | "MFCreateAlignedMemoryBuffer"
            | "MFCreateSample"
            | "MFTEnumEx"
            | "MFTEnum"
            | "MFCreateFile",
        ) => Some(ImportResolution::HleImplemented),
        ("mfplat.dll", "MFCreateAsyncResult") => Some(ImportResolution::HleStubbed),
        (
            "mfreadwrite.dll",
            "MFCreateSourceReaderFromURL"
            | "MFCreateSourceReaderFromByteStream"
            | "MFCreateSinkWriterFromURL"
            | "MFCreateSinkWriterFromMediaSink",
        ) => Some(ImportResolution::HleImplemented),
        ("windowscodecs.dll", "WICCreateImagingFactory_Proxy" | "WICConvertBitmapSource") => {
            Some(ImportResolution::HleImplemented)
        }
        ("dwrite.dll", "DWriteCreateFactory") => Some(ImportResolution::HleImplemented),
        (
            "d2d1.dll",
            "D2D1CreateFactory"
            | "D2D1MakeRotateMatrix"
            | "D2D1MakeSkewMatrix"
            | "D2D1IsMatrixInvertible"
            | "D2D1InvertMatrix",
        ) => Some(ImportResolution::HleImplemented),
        (
            "xaudio2_9.dll" | "xaudio2_8.dll" | "xaudio2_9redist.dll",
            "XAudio2Create"
            | "XAudio2CreateWithVersionInfo"
            | "X3DAudioInitialize"
            | "X3DAudioCalculate",
        ) => Some(ImportResolution::HleImplemented),
        (
            "xaudio2_9.dll" | "xaudio2_8.dll" | "xaudio2_9redist.dll",
            "CreateAudioReverb" | "CreateAudioVolumeMeter",
        ) => Some(ImportResolution::HleStubbed),
        ("x3daudio1_7.dll", "X3DAudioInitialize" | "X3DAudioCalculate") => {
            Some(ImportResolution::HleImplemented)
        }
        (
            "comctl32.dll",
            "InitCommonControls"
            | "InitCommonControlsEx"
            | "SetWindowSubclass"
            | "GetWindowSubclass"
            | "RemoveWindowSubclass"
            | "DefSubclassProc"
            | "ImageList_Create"
            | "ImageList_Destroy"
            | "ImageList_GetImageCount"
            | "ImageList_SetImageCount"
            | "ImageList_GetIconSize"
            | "ImageList_SetIconSize"
            | "ImageList_Add"
            | "ImageList_AddMasked"
            | "ImageList_ReplaceIcon"
            | "ImageList_Remove"
            | "ImageList_SetBkColor"
            | "ImageList_GetBkColor"
            | "TaskDialog"
            | "TaskDialogIndirect"
            | "LoadIconMetric"
            | "LoadIconWithScaleDown"
            | "DrawShadowText"
            | "DllGetVersion"
            | "_TrackMouseEvent",
        ) => Some(ImportResolution::HleImplemented),
        (
            "comdlg32.dll",
            "GetOpenFileNameA"
            | "GetOpenFileNameW"
            | "GetSaveFileNameA"
            | "GetSaveFileNameW"
            | "ChooseColorA"
            | "ChooseColorW"
            | "ChooseFontA"
            | "ChooseFontW"
            | "FindTextA"
            | "FindTextW"
            | "ReplaceTextA"
            | "ReplaceTextW"
            | "PrintDlgA"
            | "PrintDlgW"
            | "PrintDlgExW"
            | "PageSetupDlgW"
            | "CommDlgExtendedError",
        ) => Some(ImportResolution::HleImplemented),
        (
            "uiautomationcore.dll",
            "UiaHostProviderFromHwnd"
            | "UiaLookupId"
            | "UiaRaiseAutomationEvent"
            | "UiaRaiseAutomationPropertyChangedEvent"
            | "UiaReturnRawElementProvider"
            | "UiaGetReservedMixedAttributeValue"
            | "UiaGetReservedNotSupportedValue",
        ) => Some(ImportResolution::HleStubbed),
        (
            "user32.dll",
            "MonitorFromWindow"
            | "GetMonitorInfoW"
            | "GetMonitorInfoA"
            | "EnumDisplayMonitors"
            | "GetForegroundWindow"
            | "MsgWaitForMultipleObjects"
            | "SetTimer"
            | "KillTimer"
            | "RegisterRawInputDevices"
            | "GetRawInputData"
            | "ClientToScreen"
            | "GetWindow"
            | "SetCapture"
            | "ReleaseCapture"
            | "SetCursorPos"
            | "FillRect",
        ) => Some(ImportResolution::HleImplemented),
        ("user32.dll", "WaitForInputIdle") => Some(ImportResolution::HleStubbed),
        (
            "shcore.dll",
            "GetDpiForMonitor" | "GetProcessDpiAwareness" | "SetProcessDpiAwareness",
        ) => Some(ImportResolution::HleImplemented),
        (
            "dwmapi.dll",
            "DwmGetWindowAttribute"
            | "DwmSetWindowAttribute"
            | "DwmIsCompositionEnabled"
            | "DwmExtendFrameIntoClientArea"
            | "DwmFlush"
            | "DwmGetColorizationColor",
        ) => Some(ImportResolution::HleImplemented),
        (
            "kernel32.dll" | "kernelbase.dll",
            "GetModuleHandleExW"
            | "GetModuleHandleExA"
            | "CreateEventExA"
            | "VerifyVersionInfoW"
            | "VerifyVersionInfoA"
            | "VerSetConditionMask"
            | "GetEnvironmentStringsW"
            | "FreeEnvironmentStringsW"
            | "GetTimeZoneInformation"
            | "GetDynamicTimeZoneInformation"
            | "GetTimeZoneInformationForYear"
            | "GlobalMemoryStatusEx"
            | "GetSystemDirectoryA"
            | "GetSystemDirectoryW"
            | "GetThreadGroupAffinity"
            | "VirtualUnlock",
        ) => Some(ImportResolution::HleImplemented),
        (
            "oleaut32.dll",
            "SysAllocString" | "SysFreeString" | "SysStringLen" | "VariantInit" | "VariantClear",
        ) => Some(ImportResolution::HleImplemented),
        (
            "winmm.dll",
            "timeGetTime"
            | "timeBeginPeriod"
            | "timeEndPeriod"
            | "timeGetDevCaps"
            | "midiInGetErrorTextA",
        ) => Some(ImportResolution::HleImplemented),
        (
            "winmm.dll",
            "midiInGetNumDevs" | "midiInGetDevCapsA" | "midiInOpen" | "midiInClose" | "midiInStart"
            | "midiInStop" | "joyGetNumDevs" | "joyGetPos" | "joyGetPosEx" | "joyGetDevCapsA",
        ) => Some(ImportResolution::HleStubbed),
        (
            "dbghelp.dll",
            "ImageDirectoryEntryToData"
            | "ImageDirectoryEntryToDataEx"
            | "ImageRvaToVa"
            | "SymInitialize"
            | "SymCleanup"
            | "SymGetOptions"
            | "SymSetOptions"
            | "SymLoadModule64"
            | "SymLoadModuleEx"
            | "SymUnloadModule64"
            | "SymGetModuleInfo64",
        ) => Some(ImportResolution::HleImplemented),
        (
            "dbghelp.dll",
            "SymFromAddr" | "SymGetLineFromAddr64" | "StackWalk64" | "MiniDumpWriteDump",
        ) => Some(ImportResolution::HleStubbed),
        (
            "imm32.dll",
            "ImmCreateContext"
            | "ImmDestroyContext"
            | "ImmGetContext"
            | "ImmReleaseContext"
            | "ImmAssociateContext"
            | "ImmAssociateContextEx"
            | "ImmGetOpenStatus"
            | "ImmSetOpenStatus"
            | "ImmGetConversionStatus"
            | "ImmSetConversionStatus"
            | "ImmGetCompositionWindow"
            | "ImmSetCompositionWindow"
            | "ImmGetCandidateWindow"
            | "ImmSetCandidateWindow"
            | "ImmGetCompositionFontW"
            | "ImmSetCompositionFontA"
            | "ImmSetCompositionFontW"
            | "ImmGetCompositionStringA"
            | "ImmGetCompositionStringW"
            | "ImmSetCompositionStringW"
            | "ImmNotifyIME"
            | "ImmGetDefaultIMEWnd"
            | "ImmIsIME",
        ) => Some(ImportResolution::HleImplemented),
        (
            "crypt32.dll",
            "CryptBinaryToStringA"
            | "CryptStringToBinaryA"
            | "CryptStringToBinaryW"
            | "CryptBinaryToStringW"
            | "CryptProtectData"
            | "CryptUnprotectData"
            | "CryptHashPublicKeyInfo"
            | "CertGetCertificateChain"
            | "CertFreeCertificateChain"
            | "CertVerifyCertificateChainPolicy"
            | "CertGetNameStringA"
            | "CertGetNameStringW"
            | "CertFindCertificateInStore"
            | "CertDuplicateCertificateContext"
            | "CertCreateCertificateContext"
            | "CertOpenStore"
            | "CertOpenSystemStoreA"
            | "CertOpenSystemStoreW"
            | "CertEnumCertificatesInStore"
            | "CertCloseStore"
            | "CertFreeCertificateContext"
            | "CertCreateCertificateChainEngine"
            | "CertFreeCertificateChainEngine"
            | "CertSetCertificateContextProperty"
            | "CertAddEncodedCertificateToStore"
            | "CertAddCertificateContextToStore"
            | "CertDuplicateStore"
            | "CertDuplicateCertificateChain",
        ) => Some(ImportResolution::HleImplemented),
        ("crypt32.dll", "CertGetCertificateContextProperty") => Some(ImportResolution::HleStubbed),
        ("hid.dll", "HidD_GetHidGuid") => Some(ImportResolution::HleImplemented),
        (
            "hid.dll",
            "HidD_GetAttributes"
            | "HidD_GetPreparsedData"
            | "HidD_FreePreparsedData"
            | "HidD_GetProductString"
            | "HidD_GetManufacturerString"
            | "HidD_GetSerialNumberString"
            | "HidD_GetIndexedString"
            | "HidD_GetFeature"
            | "HidD_SetFeature"
            | "HidD_GetInputReport"
            | "HidD_SetOutputReport"
            | "HidD_SetNumInputBuffers"
            | "HidP_GetCaps"
            | "HidP_GetButtonCaps"
            | "HidP_GetValueCaps"
            | "HidP_MaxDataListLength"
            | "HidP_GetData",
        ) => Some(ImportResolution::HleStubbed),
        (
            "avrt.dll",
            "AvSetMmThreadCharacteristicsW"
            | "AvSetMmThreadCharacteristicsA"
            | "AvSetMmThreadPriority"
            | "AvRevertMmThreadCharacteristics",
        ) => Some(ImportResolution::HleImplemented),
        ("iphlpapi.dll", "GetAdaptersAddresses" | "GetBestInterfaceEx" | "GetBestInterface") => {
            Some(ImportResolution::HleImplemented)
        }
        ("iphlpapi.dll", "GetAdaptersInfo") => Some(ImportResolution::HleStubbed),
        (
            "uxtheme.dll",
            "SetWindowTheme"
            | "EnableThemeDialogTexture"
            | "ShouldAppsUseDarkMode"
            | "AllowDarkModeForWindow"
            | "OpenThemeData"
            | "OpenThemeDataForDpi"
            | "CloseThemeData"
            | "SetPreferredAppMode"
            | "RefreshImmersiveColorPolicyState"
            | "FlushMenuThemes"
            | "IsThemeActive"
            | "IsAppThemed"
            | "GetThemePartSize"
            | "GetThemeColor"
            | "GetThemeSysColor"
            | "GetThemeInt"
            | "GetThemeMargins",
        ) => Some(ImportResolution::HleImplemented),
        (
            "kernel32.dll" | "kernelbase.dll",
            "GetFinalPathNameByHandleW"
            | "GetDiskFreeSpaceExW"
            | "K32GetProcessMemoryInfo"
            | "AddDllDirectory"
            | "RemoveDllDirectory"
            | "CreatePipe"
            | "GetLocaleInfoEx"
            | "GetUserDefaultLocaleName"
            | "MoveFileExW"
            | "PowerCreateRequest"
            | "PowerSetRequest"
            | "PowerClearRequest",
        ) => Some(ImportResolution::HleImplemented),
        (
            "user32.dll",
            "OpenClipboard"
            | "CloseClipboard"
            | "EmptyClipboard"
            | "GetClipboardData"
            | "SetClipboardData"
            | "LoadCursorW"
            | "SetCursor"
            | "GetCursor"
            | "ShowCursor"
            | "ClipCursor"
            | "GetKeyNameTextW"
            | "MapVirtualKeyW"
            | "VkKeyScanW"
            | "ToUnicode"
            | "GetKeyboardState"
            | "GetWindowLongPtrW"
            | "SetWindowLongPtrW"
            | "SetWindowPos"
            | "GetClientRect"
            | "GetWindowRect"
            | "ScreenToClient"
            | "FlashWindowEx"
            | "GetSystemMetrics"
            | "GetSystemMetricsForDpi",
        ) => Some(ImportResolution::HleImplemented),
        (
            "user32.dll",
            "CallWindowProcW"
            | "GetPropW"
            | "SetPropW"
            | "RemovePropW"
            | "GetMessageTime"
            | "GetMessageExtraInfo"
            | "GetDoubleClickTime"
            | "TrackMouseEvent"
            | "GetDisplayConfigBufferSizes"
            | "QueryDisplayConfig"
            | "DisplayConfigGetDeviceInfo"
            | "GetRawInputDeviceList"
            | "GetRawInputDeviceInfoA"
            | "GetRawInputDeviceInfoW"
            | "GetRawInputBuffer"
            | "DisableProcessWindowsGhosting"
            | "IsProcessDPIAware"
            | "GetWindowThreadProcessId"
            | "GetWindowTextLengthW"
            | "GetWindowTextW"
            | "IsWindowVisible"
            | "IsZoomed"
            | "SetFocus"
            | "SetForegroundWindow"
            | "GetParent"
            | "CreateCaret"
            | "SetCaretPos"
            | "DestroyCaret"
            | "CreateIconIndirect"
            | "DestroyIcon",
        ) => Some(ImportResolution::HleImplemented),
        (
            "user32.dll",
            "ActivateKeyboardLayout"
            | "AllowSetForegroundWindow"
            | "AttachThreadInput"
            | "CallNextHookEx"
            | "CloseTouchInputHandle"
            | "CreateIconFromResourceEx"
            | "CreatePopupMenu"
            | "DestroyMenu"
            | "DialogBoxIndirectParamW"
            | "DrawTextW"
            | "EndDialog"
            | "EnumChildWindows"
            | "EnumWindows"
            | "GetDCEx"
            | "GetDlgItem"
            | "GetKeyboardLayout"
            | "GetKeyboardLayoutList"
            | "GetMenuItemCount"
            | "GetMenuItemInfoW"
            | "GetMenuItemRect"
            | "GetPointerPenInfo"
            | "GetPointerType"
            | "GetTouchInputInfo"
            | "GetUpdateRect"
            | "InsertMenuItemW"
            | "IsClipboardFormatAvailable"
            | "LogicalToPhysicalPointForPerMonitorDPI"
            | "MapVirtualKeyA"
            | "MapVirtualKeyExA"
            | "MessageBeep"
            | "PhysicalToLogicalPointForPerMonitorDPI"
            | "PostThreadMessageW"
            | "RegisterClipboardFormatA"
            | "GetClipboardOwner"
            | "GetOpenClipboardWindow"
            | "GetClipboardFormatNameW"
            | "CountClipboardFormats"
            | "GetPriorityClipboardFormat"
            | "AddClipboardFormatListener"
            | "RemoveClipboardFormatListener"
            | "RegisterDeviceNotificationW"
            | "RegisterTouchWindow"
            | "RemoveMenu"
            | "SendInput"
            | "SetMenuInfo"
            | "SetMenuItemInfoW"
            | "SetWindowDisplayAffinity"
            | "SetWindowRgn"
            | "SetWindowsHookExA"
            | "SystemParametersInfoA"
            | "ToUnicodeEx"
            | "TrackPopupMenuEx"
            | "UnhookWindowsHookEx"
            | "UnregisterDeviceNotification"
            | "WindowFromDC"
            | "WindowFromPoint",
        ) => Some(ImportResolution::HleImplemented),
        (
            "msvcrt.dll" | "ucrtbase.dll",
            "strtod" | "strtoull" | "strtoll" | "atoi" | "atol" | "atof" | "sscanf" | "toupper"
            | "isspace" | "isdigit" | "isalpha" | "isalnum" | "strrchr" | "strstr" | "_strnicmp"
            | "strnicmp",
        ) => Some(ImportResolution::HleImplemented),
        (
            "gdi32.dll",
            "GetDeviceCaps"
            | "GetObjectW"
            | "CreateFontIndirectW"
            | "CreateSolidBrush"
            | "GetStockObject"
            | "SetBkMode"
            | "SetTextColor",
        ) => Some(ImportResolution::HleImplemented),
        (
            "ws2_32.dll" | "wsock32.dll",
            "WSAConnect" | "getnameinfo" | "inet_pton" | "inet_ntop",
        ) => Some(ImportResolution::HleImplemented),
        (
            "ole32.dll",
            "OleInitialize" | "OleUninitialize" | "RegisterDragDrop" | "RevokeDragDrop"
            | "ReleaseStgMedium",
        ) => Some(ImportResolution::HleImplemented),
        ("ntdll.dll", "NtQueryInformationFile") => Some(ImportResolution::HleImplemented),
        (
            "combase.dll",
            "WindowsCreateString"
            | "WindowsCreateStringReference"
            | "WindowsDeleteString"
            | "WindowsDuplicateString"
            | "WindowsGetStringRawBuffer"
            | "WindowsGetStringLen",
        ) => Some(ImportResolution::HleImplemented),
        ("combase.dll" | "ole32.dll", "CoCreateFreeThreadedMarshaler") => {
            Some(ImportResolution::HleStubbed)
        }
        (
            "advapi32.dll",
            "RegQueryInfoKeyW"
            | "RegOpenKeyW"
            | "OpenProcessToken"
            | "GetTokenInformation"
            | "GetSidSubAuthority"
            | "GetSidSubAuthorityCount"
            | "AllocateAndInitializeSid"
            | "CheckTokenMembership"
            | "FreeSid"
            | "LookupPrivilegeValueW"
            | "LookupPrivilegeValueA",
        ) => Some(ImportResolution::HleImplemented),
        ("advapi32.dll", "AdjustTokenPrivileges" | "GetCurrentHwProfileA") => {
            Some(ImportResolution::HleStubbed)
        }
        ("kernel32.dll" | "kernelbase.dll", "OpenProcessToken") => {
            Some(ImportResolution::HleImplemented)
        }
        (
            "kernel32.dll" | "kernelbase.dll",
            "SetErrorMode"
            | "CompareStringOrdinal"
            | "GetFileTime"
            | "SystemTimeToFileTime"
            | "FileTimeToSystemTime"
            | "FileTimeToLocalFileTime"
            | "CompareFileTime"
            | "GetSystemTime"
            | "GetLocalTime"
            | "GetLongPathNameW"
            | "GetShortPathNameW"
            | "GetDriveTypeW"
            | "GetLogicalDrives"
            | "GetVolumeInformationW"
            | "SetStdHandle"
            | "AttachConsole"
            | "GetConsoleScreenBufferInfo"
            | "SetConsoleTextAttribute"
            | "SetConsoleCP"
            | "SetConsoleOutputCP"
            | "SetConsoleCtrlHandler"
            | "GetConsoleProcessList"
            | "GetCurrentProcessorNumber"
            | "SetThreadAffinityMask"
            | "SetThreadIdealProcessor"
            | "AreFileApisANSI"
            | "GlobalSize"
            | "SetFileAttributesW"
            | "GetUserDefaultUILanguage",
        ) => Some(ImportResolution::HleImplemented),
        (
            "opengl32.dll",
            "wglCreateContext"
            | "wglDeleteContext"
            | "wglGetCurrentContext"
            | "wglGetProcAddress"
            | "wglMakeCurrent",
        ) => Some(ImportResolution::HleStubbed),
        ("opengl32.dll", sym)
            if !matches!(sym, "wglShareLists" | "wglGetCurrentDC")
                && wgl_linux_bridge::is_known_gl_or_wgl_export(sym) =>
        {
            Some(ImportResolution::HleImplemented)
        }
        (
            "msvcrt.dll" | "ucrtbase.dll",
            "_close" | "_localtime64" | "_lock" | "_open_osfhandle" | "_pipe" | "_strtoi64"
            | "_strtoui64" | "_time64" | "_unlock" | "_rmdir" | "_wmkdir" | "_wremove" | "_wrmdir"
            | "isprint" | "isxdigit" | "mbstowcs" | "wcstombs" | "_hypot" | "cosh" | "coshf"
            | "fma" | "fmaf" | "log1p" | "log1pf" | "sinh" | "sinhf",
        ) => Some(ImportResolution::HleImplemented),
        ("msvcrt.dll" | "ucrtbase.dll", "_seh_filter_dll") => Some(ImportResolution::HleStubbed),
        ("kernel32.dll" | "kernelbase.dll", "CreateProcessA" | "CreateProcessW") => {
            Some(ImportResolution::HleStubbed)
        }
        (
            "kernel32.dll" | "kernelbase.dll",
            "DeleteProcThreadAttributeList"
            | "GetConsoleWindow"
            | "GetExitCodeProcess"
            | "GetLargePageMinimum"
            | "InitializeProcThreadAttributeList"
            | "K32EnumProcessModules"
            | "K32GetMappedFileNameW"
            | "K32GetModuleBaseNameA"
            | "QueryDosDeviceW"
            | "SetDllDirectoryA"
            | "SetHandleInformation"
            | "UpdateProcThreadAttribute"
            | "DisableThreadLibraryCalls"
            | "SetThreadErrorMode",
        ) => Some(ImportResolution::HleImplemented),
        (
            "setupapi.dll",
            "SetupDiDestroyDeviceInfoList"
            | "SetupDiEnumDeviceInfo"
            | "SetupDiGetClassDevsW"
            | "SetupDiGetDeviceRegistryPropertyW",
        ) => Some(ImportResolution::HleStubbed),
        ("oleaut32.dll", "GetErrorInfo" | "SetErrorInfo") => Some(ImportResolution::HleImplemented),
        ("user32.dll", "GetClassInfoExA") => Some(ImportResolution::HleImplemented),
        ("vcruntime140.dll" | "vcruntime140_1.dll", "__std_type_info_destroy_list") => {
            Some(ImportResolution::HleImplemented)
        }
        ("dwmapi.dll", "DwmEnableBlurBehindWindow") => Some(ImportResolution::HleImplemented),
        (
            "shell32.dll",
            "DragAcceptFiles"
            | "SHChangeNotify"
            | "SHCreateItemFromParsingName"
            | "SHFileOperationW"
            | "SHGetPropertyStoreForWindow"
            | "SetCurrentProcessExplicitAppUserModelID"
            | "Shell_NotifyIconGetRect"
            | "Shell_NotifyIconW",
        ) => Some(ImportResolution::HleImplemented),
        (
            "shlwapi.dll",
            "AssocQueryStringA" | "QISearch" | "SHLoadIndirectString" | "SHStrDupW",
        ) => Some(ImportResolution::HleImplemented),
        (
            "oleaut32.dll",
            "SafeArrayCreateVector"
            | "SafeArrayPutElement"
            | "SysAllocStringLen"
            | "VarBstrCat"
            | "#313"
            | "VarBstrCmp"
            | "#314",
        ) => Some(ImportResolution::HleImplemented),
        ("oleaut32.dll", sym) if crate::oleaut32_com::has_export(sym) => {
            Some(ImportResolution::HleImplemented)
        }
        (
            "kernel32.dll" | "kernelbase.dll",
            "ConnectNamedPipe"
            | "PeekNamedPipe"
            | "SetNamedPipeHandleState"
            | "DeviceIoControl"
            | "CopyFileExW"
            | "MoveFileW"
            | "MoveFileExA"
            | "ReplaceFileW"
            | "CreateSymbolicLinkW"
            | "GetTempFileNameA"
            | "SearchPathW"
            | "GetLocaleInfoW"
            | "LCIDToLocaleName"
            | "LocaleNameToLCID"
            | "GetUserGeoID"
            | "GetGeoInfoW"
            | "K32GetModuleFileNameExA"
            | "K32GetModuleFileNameExW"
            | "K32GetModuleInformation"
            | "K32GetPerformanceInfo"
            | "QueryFullProcessImageNameW"
            | "GetProcessTimes"
            | "GetThreadTimes"
            | "SetPriorityClass"
            | "TerminateThread",
        ) => Some(ImportResolution::HleImplemented),
        (
            "msvcrt.dll" | "ucrtbase.dll",
            "_assert" | "_chsize" | "_fstat" | "_getmaxstdio" | "_getpid" | "_gmtime64" | "_itoa_s"
            | "_memicmp" | "_nextafter" | "_open" | "_set_error_mode" | "_setmaxstdio" | "_tzset"
            | "_vsnprintf_s" | "_wfsopen" | "clock" | "fwprintf" | "perror" | "remove" | "rewind"
            | "setbuf" | "strcat" | "strcspn" | "strncat" | "strpbrk" | "wcscpy" | "wcscpy_s"
            | "wcstol",
        ) => Some(ImportResolution::HleImplemented),
        (
            "gdi32.dll",
            "CombineRgn" | "CreateBitmap" | "CreatePolygonRgn" | "CreateRectRgn" | "GetDIBits"
            | "GetPixel" | "SetBitmapBits" | "SetDIBitsToDevice" | "StretchDIBits",
        ) => Some(ImportResolution::HleImplemented),
        ("gdi32.dll", "ChoosePixelFormat" | "SetPixelFormat" | "SwapBuffers") => {
            Some(ImportResolution::HleStubbed)
        }
        ("ws2_32.dll" | "wsock32.dll", "getaddrinfo" | "freeaddrinfo") => {
            Some(ImportResolution::HleImplemented)
        }
        (
            "d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll" | "d3dcompiler.dll",
            "D3DCreateBlob"
            | "D3DGetBlobPart"
            | "D3DGetInputSignatureBlob"
            | "D3DGetOutputSignatureBlob"
            | "D3DGetInputAndOutputSignatureBlob"
            | "D3DStripShader"
            | "D3DReflect",
        ) => Some(ImportResolution::HleImplemented),
        (
            "version.dll",
            "GetFileVersionInfoSizeW"
            | "GetFileVersionInfoW"
            | "GetFileVersionInfoSizeExW"
            | "GetFileVersionInfoExW"
            | "VerQueryValueW",
        ) => Some(ImportResolution::HleImplemented),
        (
            "kernel32.dll" | "kernelbase.dll",
            "FindResourceA" | "FindResourceW" | "FindResourceExA" | "FindResourceExW"
            | "LoadResource" | "SizeofResource" | "LockResource" | "FreeResource"
            | "EnumResourceNamesW",
        ) => Some(ImportResolution::HleImplemented),
        (
            "xinput1_4.dll" | "xinput1_3.dll" | "xinput9_1_0.dll",
            "XInputGetState"
            | "XInputSetState"
            | "XInputGetCapabilities"
            | "XInputEnable"
            | "XInputGetBatteryInformation"
            | "XInputGetKeystroke"
            | "XInputGetAudioDeviceIds"
            | "#2"
            | "#3"
            | "#4"
            | "#5"
            | "#7"
            | "#8"
            | "#10",
        ) => Some(ImportResolution::HleImplemented),
        (
            "winhttp.dll",
            "WinHttpCheckPlatform"
            | "WinHttpOpen"
            | "WinHttpConnect"
            | "WinHttpOpenRequest"
            | "WinHttpCloseHandle"
            | "WinHttpSetTimeouts"
            | "WinHttpSetOption"
            | "WinHttpQueryOption"
            | "WinHttpAddRequestHeaders"
            | "WinHttpSendRequest"
            | "WinHttpWriteData"
            | "WinHttpReceiveResponse"
            | "WinHttpQueryHeaders"
            | "WinHttpQueryDataAvailable"
            | "WinHttpReadData"
            | "WinHttpCrackUrl"
            | "WinHttpCreateUrl"
            | "WinHttpGetIEProxyConfigForCurrentUser"
            | "WinHttpGetDefaultProxyConfiguration"
            | "WinHttpWebSocketCompleteUpgrade"
            | "WinHttpWebSocketSend"
            | "WinHttpWebSocketReceive"
            | "WinHttpWebSocketShutdown"
            | "WinHttpWebSocketClose"
            | "WinHttpWebSocketQueryCloseStatus",
        ) => Some(ImportResolution::HleImplemented),
        (
            "wininet.dll",
            "InternetGetConnectedState"
            | "InternetCheckConnectionA"
            | "InternetCheckConnectionW"
            | "InternetOpenA"
            | "InternetOpenW"
            | "InternetConnectA"
            | "InternetConnectW"
            | "HttpOpenRequestA"
            | "HttpOpenRequestW"
            | "InternetOpenUrlA"
            | "InternetOpenUrlW"
            | "HttpAddRequestHeadersA"
            | "HttpAddRequestHeadersW"
            | "HttpSendRequestA"
            | "HttpSendRequestW"
            | "HttpQueryInfoA"
            | "HttpQueryInfoW"
            | "InternetQueryDataAvailable"
            | "InternetReadFile"
            | "InternetSetOptionA"
            | "InternetSetOptionW"
            | "InternetQueryOptionA"
            | "InternetQueryOptionW"
            | "InternetCloseHandle"
            | "InternetCrackUrlA"
            | "InternetCrackUrlW",
        ) => Some(ImportResolution::HleImplemented),
        (
            "secur32.dll" | "sspicli.dll",
            "GetUserNameExA"
            | "GetUserNameExW"
            | "GetComputerObjectNameA"
            | "GetComputerObjectNameW"
            | "AcquireCredentialsHandleA"
            | "AcquireCredentialsHandleW"
            | "FreeCredentialsHandle"
            | "InitializeSecurityContextA"
            | "InitializeSecurityContextW"
            | "DeleteSecurityContext"
            | "QueryContextAttributesA"
            | "QueryContextAttributesW"
            | "EnumerateSecurityPackagesA"
            | "EnumerateSecurityPackagesW"
            | "QuerySecurityPackageInfoA"
            | "QuerySecurityPackageInfoW"
            | "FreeContextBuffer"
            | "AcceptSecurityContext"
            | "EncryptMessage"
            | "DecryptMessage"
            | "CompleteAuthToken"
            | "LsaEnumerateLogonSessions"
            | "LsaGetLogonSessionData"
            | "LsaFreeReturnBuffer",
        ) => Some(ImportResolution::HleImplemented),
        (
            "userenv.dll",
            "GetUserProfileDirectoryA"
            | "GetUserProfileDirectoryW"
            | "GetDefaultUserProfileDirectoryA"
            | "GetDefaultUserProfileDirectoryW"
            | "GetProfilesDirectoryA"
            | "GetProfilesDirectoryW"
            | "GetAllUsersProfileDirectoryA"
            | "GetAllUsersProfileDirectoryW"
            | "CreateEnvironmentBlock"
            | "DestroyEnvironmentBlock",
        ) => Some(ImportResolution::HleImplemented),
        (
            "netapi32.dll",
            "NetApiBufferAllocate"
            | "NetApiBufferFree"
            | "NetGetJoinInformation"
            | "NetWkstaGetInfo"
            | "NetUserGetInfo"
            | "NetUserEnum"
            | "NetUserGetLocalGroups",
        ) => Some(ImportResolution::HleImplemented),
        (
            "dnsapi.dll",
            "DnsQuery_A"
            | "DnsQuery_W"
            | "DnsQuery_UTF8"
            | "DnsRecordListFree"
            | "DnsFree"
            | "DnsFlushResolverCache",
        ) => Some(ImportResolution::HleImplemented),
        (
            "wintrust.dll",
            "WinVerifyTrust"
            | "WinVerifyTrustEx"
            | "WTHelperProvDataFromStateData"
            | "WTHelperGetProvSignerFromChain"
            | "WTHelperGetProvCertFromChain"
            | "CryptCATAdminAcquireContext"
            | "CryptCATAdminAcquireContext2"
            | "CryptCATAdminReleaseContext"
            | "CryptCATAdminEnumCatalogFromHash"
            | "CryptCATAdminReleaseCatalogContext"
            | "CryptCATCatalogInfoFromContext",
        ) => Some(ImportResolution::HleImplemented),
        (
            "imagehlp.dll",
            "CheckSumMappedFile"
            | "ImageNtHeader"
            | "MakeSureDirectoryPathExists"
            | "StackWalk64"
            | "SymCleanup"
            | "SymFromAddr"
            | "SymFunctionTableAccess64"
            | "SymGetModuleBase64"
            | "SymInitialize"
            | "SymSetOptions",
        ) => Some(ImportResolution::HleImplemented),
        _ => sdl3_raylib_wgpu::classify_export(&canonical, name)
            .or_else(|| alacritty_ext::classify_export(&canonical, name))
            .or_else(|| ucrt_cli_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch2_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch3_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch4_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch5_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch6_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch7_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch8_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch9_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch10_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch11_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch12_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch13_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch14_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch15_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch16_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch17_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch18_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch19_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch20_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch21_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch22_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch23_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch24_ext::classify_export(&canonical, name))
            .or_else(|| cli_batch25_ext::classify_export(&canonical, name))
            .or_else(|| msvcp140_ext::classify_export(&canonical, name))
            .or_else(|| gui_apps_ext::classify_export(&canonical, name))
            .or_else(|| gui_apps_batch2::classify_export(&canonical, name))
            .or_else(|| gui_apps_batch3::classify_export(&canonical, name))
            .or_else(|| gui_apps_batch4::classify_export(&canonical, name))
            .or_else(|| gui_apps_batch5::classify_export(&canonical, name))
            .or_else(|| gui_apps_batch6::classify_export(&canonical, name))
            .or_else(|| gui_apps_batch7::classify_export(&canonical, name))
            .or_else(|| gui_apps_batch8::classify_export(&canonical, name))
            .or_else(|| gui_apps_batch9::classify_export(&canonical, name))
            .or_else(|| gui_apps_batch10::classify_export(&canonical, name))
            .or_else(|| gui_apps_batch11::classify_export(&canonical, name))
            .or_else(|| gui_apps_batch12::classify_export(&canonical, name))
            .or_else(|| gui_apps_batch13::classify_export(&canonical, name))
            .or_else(|| gui_apps_batch14::classify_export(&canonical, name))
            .or_else(|| gui_apps_batch15::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch1::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch2::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch3::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch4::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch5::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch6::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch7::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch8::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch9::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch10::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch11::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch12::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch13::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch14::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch15::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch16::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch17::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch18::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch19::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch20::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch21::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch22::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch23::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch24::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch25::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch26::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch27::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch28::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch29::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch30::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch31::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch32::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch33::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch34::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch35::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch36::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch37::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch38::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch39::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch40::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch41::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch42::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch43::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch44::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch45::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch46::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch47::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch48::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch49::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch50::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch51::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch52::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch53::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch54::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch55::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch56::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch57::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch58::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch59::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch60::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch61::classify_export(&canonical, name))
            .or_else(|| human_cpp_batch62::classify_export(&canonical, name))
            .or_else(|| gdiplus_vec::classify_export(&canonical, name))
            .or_else(|| wezterm_ext::classify_export(&canonical, name))
            .or_else(|| uv_ext::classify_export(&canonical, name)),
    }
}

/// Resolves an `extern "win64"` export pointer (`u64`) for `(canonical_dll, sym_name)`.
#[must_use]
pub fn lookup_win64_os_export(canonical_dll: &str, sym_name: &str) -> Option<u64> {
    let canonical = canonical_module_name(canonical_dll);
    match canonical.as_str() {
        "advapi32.dll" => advapi32::lookup_export(sym_name)
            .or_else(|| api_set_ext::lookup_export(&canonical, sym_name))
            .or_else(|| alacritty_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch3_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch4_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch5_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch6_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch7_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch8_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch9_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch10_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch14_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch16_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch15_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch17_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch19_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch20_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch22_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch23_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch24_ext::lookup_export(&canonical, sym_name))
            .or_else(|| uv_ext::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch9::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch11::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch12::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch13::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch14::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch15::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch1::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch4::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch5::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch6::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch7::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch8::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch9::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch28::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch32::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch34::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch40::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch44::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch45::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch46::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch47::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch48::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch49::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch57::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch59::lookup_export(&canonical, sym_name))
            .or_else(|| wezterm_ext::lookup_export(&canonical, sym_name)),
        "bcrypt.dll" => bcrypt::lookup_export(sym_name)
            .or_else(|| human_cpp_batch33::lookup_export(&canonical, sym_name)),
        "bcryptprimitives.dll" => bcrypt::lookup_bcryptprimitives_export(sym_name),
        "ole32.dll" | "combase.dll" => ole32::lookup_export(&canonical, sym_name)
            .or_else(|| godot_batch4::lookup_export(&canonical, sym_name))
            .or_else(|| api_set_ext::lookup_export(&canonical, sym_name))
            .or_else(|| sdl3_raylib_wgpu::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch3_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch5_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch8_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch22_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch24_ext::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_ext::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch5::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch6::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch7::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch8::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch15::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch8::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch9::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch12::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch26::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch33::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch43::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch47::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch59::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch60::lookup_export(&canonical, sym_name))
            .or_else(|| wezterm_ext::lookup_export(&canonical, sym_name)),
        "shell32.dll" | "shlwapi.dll" => shell32::lookup_export(&canonical, sym_name)
            .or_else(|| shlwapi_ext::lookup_export(&canonical, sym_name))
            .or_else(|| crt_gdi_ext::lookup_export(&canonical, sym_name))
            .or_else(|| godot_batch5::lookup_export(&canonical, sym_name))
            .or_else(|| sdl3_raylib_wgpu::lookup_export(&canonical, sym_name))
            .or_else(|| ucrt_cli_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch3_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch11_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch12_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch14_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch15_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch23_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch24_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch25_ext::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_ext::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch5::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch6::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch7::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch8::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch10::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch11::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch14::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch15::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch1::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch2::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch4::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch5::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch6::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch7::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch8::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch12::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch31::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch33::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch35::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch40::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch43::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch45::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch46::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch59::lookup_export(&canonical, sym_name))
            .or_else(|| wezterm_ext::lookup_export(&canonical, sym_name)),
        "msvcrt.dll" | "ucrtbase.dll" | "gdi32.dll" => {
            wgl_linux_bridge::lookup_export(&canonical, sym_name)
                .or_else(|| crt_gdi_ext::lookup_export(&canonical, sym_name))
                .or_else(|| godot_batch4::lookup_export(&canonical, sym_name))
                .or_else(|| bgfx_wgpu_100::lookup_export(&canonical, sym_name))
                .or_else(|| godot_msvcrt_gdi_final::lookup_export(&canonical, sym_name))
                .or_else(|| sdl3_raylib_wgpu::lookup_export(&canonical, sym_name))
                .or_else(|| alacritty_ext::lookup_export(&canonical, sym_name))
                .or_else(|| ucrt_cli_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch2_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch3_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch7_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch8_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch9_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch11_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch14_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch15_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch17_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch18_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch21_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch22_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch23_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch24_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch25_ext::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_ext::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch3::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch4::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch5::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch6::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch7::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch8::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch9::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch10::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch11::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch12::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch13::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch14::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch15::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch1::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch2::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch3::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch4::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch5::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch6::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch7::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch8::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch10::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch11::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch12::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch13::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch14::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch15::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch16::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch17::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch18::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch19::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch20::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch21::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch22::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch23::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch25::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch27::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch32::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch33::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch34::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch35::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch36::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch37::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch38::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch39::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch40::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch41::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch43::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch44::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch45::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch47::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch51::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch54::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch55::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch57::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch58::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch59::lookup_export(&canonical, sym_name))
                .or_else(|| wezterm_ext::lookup_export(&canonical, sym_name))
        }
        "ws2_32.dll" | "wsock32.dll" => godot_batch4::lookup_export(&canonical, sym_name)
            .or_else(|| godot_msvcrt_gdi_final::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch2_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch5_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch6_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch7_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch11_ext::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch12::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch3::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch10::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch12::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch33::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch37::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch47::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch49::lookup_export(&canonical, sym_name))
            .or_else(|| uv_ext::lookup_export(&canonical, sym_name)),
        "ntdll.dll" => godot_batch4::lookup_export(&canonical, sym_name)
            .or_else(|| alacritty_ext::lookup_export(&canonical, sym_name))
            .or_else(|| ucrt_cli_ext::lookup_export(&canonical, sym_name))
            .or_else(|| sdl3_raylib_wgpu::lookup_export(&canonical, sym_name))
            .or_else(|| uv_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch2_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch3_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch4_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch5_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch7_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch8_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch10_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch11_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch13_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch20_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch21_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch22_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch24_ext::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_ext::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch4::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch22::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch33::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch38::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch44::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch50::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch53::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch59::lookup_export(&canonical, sym_name)),
        "mfplat.dll" => mfplat::lookup_export(sym_name)
            .or_else(|| gui_apps_batch9::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch12::lookup_export(&canonical, sym_name)),
        "mfreadwrite.dll" => mfplat::lookup_mfreadwrite_export(sym_name)
            .or_else(|| gui_apps_batch5::lookup_export(&canonical, sym_name)),
        "mf.dll" => gui_apps_batch5::lookup_export(&canonical, sym_name),
        "dsound.dll" => gui_apps_batch5::lookup_export(&canonical, sym_name),
        "windowscodecs.dll" => crate::wic_com::lookup_export(sym_name),
        "dwrite.dll" => crate::dwrite_com::lookup_export(sym_name),
        "d2d1.dll" => crate::d2d1_com::lookup_export(sym_name)
            .or_else(|| gui_apps_batch12::lookup_export(&canonical, sym_name)),
        "xaudio2_9.dll" | "xaudio2_8.dll" | "xaudio2_9redist.dll" => {
            crate::xaudio2_com::lookup_export(sym_name).map(|addr| addr as u64)
        }
        "x3daudio1_7.dll" => {
            crate::xaudio2_com::lookup_x3daudio_export(sym_name).map(|addr| addr as u64)
        }
        "comctl32.dll" => comctl_comdlg_imm_ext::lookup_export(&canonical, sym_name)
            .or_else(|| gui_apps_batch12::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch13::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch4::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch5::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch6::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch43::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch44::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch45::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch46::lookup_export(&canonical, sym_name)),
        "comdlg32.dll" => comctl_comdlg_imm_ext::lookup_export(&canonical, sym_name)
            .or_else(|| engine_ui_sys::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch44::lookup_export(&canonical, sym_name)),
        "uiautomationcore.dll" | "shcore.dll" => engine_ui_sys::lookup_export(&canonical, sym_name)
            .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch15::lookup_export(&canonical, sym_name))
            .or_else(|| wezterm_ext::lookup_export(&canonical, sym_name)),
        "dwmapi.dll" => engine_ui_sys::lookup_export(&canonical, sym_name)
            .or_else(|| dwm_uxtheme_ext::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_ext::lookup_export(&canonical, sym_name))
            .or_else(|| godot_batch5::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch8::lookup_export(&canonical, sym_name)),
        "dcomp.dll" => gui_apps_ext::lookup_export(&canonical, sym_name)
            .or_else(|| gui_apps_batch7::lookup_export(&canonical, sym_name)),
        "oleaut32.dll" => engine_ui_sys::lookup_export(&canonical, sym_name)
            .or_else(|| bgfx_wgpu_100::lookup_export(&canonical, sym_name))
            .or_else(|| godot_batch5::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch5_ext::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name))
            .or_else(|| crate::oleaut32_com::lookup_export(sym_name))
            .or_else(|| human_cpp_batch8::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch12::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch43::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch44::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch59::lookup_export(&canonical, sym_name))
            .or_else(|| wezterm_ext::lookup_export(&canonical, sym_name)),
        "user32.dll" | "kernel32.dll" | "kernelbase.dll" => {
            engine_ui_sys::lookup_export(&canonical, sym_name)
                .or_else(|| comctl_comdlg_imm_ext::lookup_export(&canonical, sym_name))
                .or_else(|| godot_batch3::lookup_export(&canonical, sym_name))
                .or_else(|| godot_user32_batch6::lookup_export(&canonical, sym_name))
                .or_else(|| godot_user32_final_a_m::lookup_export(&canonical, sym_name))
                .or_else(|| godot_user32_final_n_z::lookup_export(&canonical, sym_name))
                .or_else(|| api_set_ext::lookup_export(&canonical, sym_name))
                .or_else(|| bgfx_wgpu_100::lookup_export(&canonical, sym_name))
                .or_else(|| godot_kernel32_batch6::lookup_export(&canonical, sym_name))
                .or_else(|| godot_kernel32_final::lookup_export(&canonical, sym_name))
                .or_else(|| kernel32_rsrc::lookup_export(&canonical, sym_name))
                .or_else(|| sdl3_raylib_wgpu::lookup_export(&canonical, sym_name))
                .or_else(|| alacritty_ext::lookup_export(&canonical, sym_name))
                .or_else(|| ucrt_cli_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch2_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch3_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch4_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch5_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch6_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch7_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch8_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch9_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch10_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch11_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch12_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch14_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch15_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch17_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch18_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch20_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch21_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch22_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch23_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch24_ext::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_ext::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch3::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch4::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch5::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch6::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch7::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch8::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch9::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch10::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch11::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch12::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch13::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch14::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch15::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch1::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch2::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch3::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch4::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch5::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch6::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch7::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch8::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch9::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch10::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch12::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch13::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch22::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch27::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch28::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch32::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch34::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch35::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch37::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch38::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch39::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch40::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch41::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch42::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch43::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch44::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch45::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch46::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch47::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch48::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch49::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch53::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch57::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch58::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch59::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch61::lookup_export(&canonical, sym_name))
                .or_else(|| wezterm_ext::lookup_export(&canonical, sym_name))
                .or_else(|| uv_ext::lookup_export(&canonical, sym_name))
        }
        "setupapi.dll" | "vcruntime140.dll" | "vcruntime140_1.dll" => {
            bgfx_wgpu_100::lookup_export(&canonical, sym_name)
                .or_else(|| sdl3_raylib_wgpu::lookup_export(&canonical, sym_name))
                .or_else(|| godot_batch4::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch3_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch7_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch8_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch15_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch17_ext::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_ext::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch3::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch7::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch15::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch3::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch9::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch10::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch23::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch32::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch33::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch34::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch39::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch59::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch60::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch61::lookup_export(&canonical, sym_name))
        }
        "rstrtmgr.dll" => cli_batch_ext::lookup_export(&canonical, sym_name)
            .or_else(|| human_cpp_batch50::lookup_export(&canonical, sym_name)),
        "cfgmgr32.dll" => sdl3_raylib_wgpu::lookup_export(&canonical, sym_name)
            .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch4::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch6::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch7::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch8::lookup_export(&canonical, sym_name)),
        "winmm.dll" | "dbghelp.dll" | "imm32.dll" | "hid.dll" | "avrt.dll" | "iphlpapi.dll"
        | "uxtheme.dll" => dwm_uxtheme_ext::lookup_export(&canonical, sym_name)
            .or_else(|| comctl_comdlg_imm_ext::lookup_export(&canonical, sym_name))
            .or_else(|| godot_batch2::lookup_export(&canonical, sym_name))
            .or_else(|| sdl3_raylib_wgpu::lookup_export(&canonical, sym_name))
            .or_else(|| alacritty_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch3_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch4_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch5_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch6_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch7_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch8_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch9_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch12_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch20_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch22_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch24_ext::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_ext::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch7::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch8::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch12::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch14::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch15::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch1::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch4::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch12::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch25::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch28::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch32::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch33::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch34::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch37::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch40::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch41::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch53::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch58::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch60::lookup_export(&canonical, sym_name)),
        "crypt32.dll" => crypt32_ext::lookup_export(sym_name)
            .or_else(|| godot_batch2::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch5_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch6_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch7_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch9_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch14_ext::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch4::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch9::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch13::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch8::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch34::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch37::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch42::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch44::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch46::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch58::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch59::lookup_export(&canonical, sym_name)),
        "opengl32.dll" => wgl_linux_bridge::lookup_export(&canonical, sym_name)
            .or_else(|| api_set_ext::lookup_export(&canonical, sym_name))
            .or_else(|| alacritty_ext::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch13::lookup_export(&canonical, sym_name)),
        "glu32.dll" => human_cpp_batch30::lookup_export(&canonical, sym_name)
            .or_else(|| human_cpp_batch61::lookup_export(&canonical, sym_name)),
        "d3dcompiler_47.dll" | "d3dcompiler_46.dll" | "d3dcompiler_43.dll" | "d3dcompiler.dll" => {
            d3dcompiler_ext::lookup_export(sym_name)
                .or_else(|| human_cpp_batch28::lookup_export(&canonical, sym_name))
        }
        "version.dll" => version_rsrc::lookup_export(sym_name)
            .or_else(|| sdl3_raylib_wgpu::lookup_export(&canonical, sym_name)),
        "xinput1_4.dll" | "xinput1_3.dll" | "xinput9_1_0.dll" => {
            xinput_ext::lookup_export(&canonical, sym_name)
        }
        "winhttp.dll" => winhttp_ext::lookup_export(sym_name)
            .or_else(|| gui_apps_ext::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name)),
        "rpcrt4.dll" => gui_apps_ext::lookup_export(&canonical, sym_name)
            .or_else(|| human_cpp_batch7::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch9::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch38::lookup_export(&canonical, sym_name)),
        "wininet.dll" => wininet_ext::lookup_export(sym_name)
            .or_else(|| human_cpp_batch59::lookup_export(&canonical, sym_name)),
        "secur32.dll" | "sspicli.dll" => secur32_ext::lookup_export(sym_name)
            .or_else(|| cli_batch5_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch9_ext::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch8::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch48::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch59::lookup_export(&canonical, sym_name)),
        "normaliz.dll" | "wldap32.dll" => cli_batch9_ext::lookup_export(&canonical, sym_name)
            .or_else(|| human_cpp_batch2::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch35::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch37::lookup_export(&canonical, sym_name)),
        "propsys.dll" => cli_batch10_ext::lookup_export(&canonical, sym_name)
            .or_else(|| cli_batch14_ext::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch15::lookup_export(&canonical, sym_name)),
        "userenv.dll" | "netapi32.dll" | "dnsapi.dll" => {
            userenv_net_ext::lookup_export(&canonical, sym_name)
                .or_else(|| cli_batch20_ext::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch9::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch12::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch9::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch12::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch48::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch61::lookup_export(&canonical, sym_name))
        }
        "wintrust.dll" | "imagehlp.dll" => wintrust_ext::lookup_export(&canonical, sym_name)
            .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch12::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch59::lookup_export(&canonical, sym_name))
            .or_else(|| {
                if canonical == "imagehlp.dll" {
                    lookup_win64_os_export("dbghelp.dll", sym_name)
                } else {
                    None
                }
            }),
        "pdh.dll" | "powrprof.dll" | "psapi.dll" | "ncrypt.dll" => {
            cli_batch3_ext::lookup_export(&canonical, sym_name)
                .or_else(|| cli_batch6_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch7_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch11_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch16_ext::lookup_export(&canonical, sym_name))
                .or_else(|| cli_batch18_ext::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch3::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch8::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch11::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch13::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch14::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch8::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch34::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch52::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch55::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch56::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch57::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch59::lookup_export(&canonical, sym_name))
        }
        "msvcp140.dll" => cli_batch7_ext::lookup_export(&canonical, sym_name)
            .or_else(|| cli_batch24_ext::lookup_export(&canonical, sym_name))
            .or_else(|| cli_batch25_ext::lookup_export(&canonical, sym_name))
            .or_else(|| msvcp140_ext::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch3::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch9::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch10::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch2::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch3::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch10::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch11::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch12::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch14::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch23::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch24::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch27::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch28::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch29::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch31::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch32::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch33::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch34::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch35::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch36::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch37::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch38::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch39::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch40::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch41::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch51::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch55::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch58::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch59::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch61::lookup_export(&canonical, sym_name)),
        "msvcp140_1.dll" => human_cpp_batch32::lookup_export(&canonical, sym_name),
        "wtsapi32.dll" => cli_batch17_ext::lookup_export(&canonical, sym_name)
            .or_else(|| gui_apps_batch2::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch59::lookup_export(&canonical, sym_name)),
        "msimg32.dll"
        | "mmdevapi.dll"
        | "d3d11.dll"
        | "gdiplus.dll"
        | "mpr.dll"
        | "winspool.drv.dll"
        | "prntvpt.dll"
        | "windows.data.pdf.dll" => gui_apps_batch2::lookup_export(&canonical, sym_name)
            .or_else(|| gui_apps_batch6::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch8::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch10::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch12::lookup_export(&canonical, sym_name))
            .or_else(|| gui_apps_batch15::lookup_export(&canonical, sym_name))
            .or_else(|| gdiplus_vec::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch6::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch9::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch44::lookup_export(&canonical, sym_name)),
        "mswsock.dll" | "wlanapi.dll" | "httpapi.dll" | "coremessaging.dll" | "tdh.dll" => {
            gui_apps_batch12::lookup_export(&canonical, sym_name)
                .or_else(|| gui_apps_batch14::lookup_export(&canonical, sym_name))
                .or_else(|| gui_apps_batch15::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch34::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch49::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch61::lookup_export(&canonical, sym_name))
        }
        "avicap32.dll" => human_cpp_batch8::lookup_export(&canonical, sym_name),
        "d3d9.dll" => wezterm_ext::lookup_export(&canonical, sym_name),
        "usp10.dll" | "api-ms-win-shcore-stream-winrt-l1-1-0.dll" => {
            gui_apps_batch15::lookup_export(&canonical, sym_name)
                .or_else(|| human_cpp_batch8::lookup_export(&canonical, sym_name))
                .or_else(|| wezterm_ext::lookup_export(&canonical, sym_name))
        }
        "cabinet.dll" | "cldapi.dll" | "sfc.dll" | "wofutil.dll" => {
            gui_apps_batch13::lookup_export(&canonical, sym_name)
        }
        "ktmw32.dll" | "msi.dll" | "wevtapi.dll" => {
            gui_apps_batch14::lookup_export(&canonical, sym_name)
                .or_else(|| human_cpp_batch45::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch59::lookup_export(&canonical, sym_name))
        }
        "api-ms-win-core-path-l1-1-0.dll" | "icuuc.dll" | "winusb.dll" => {
            gui_apps_batch6::lookup_export(&canonical, sym_name)
                .or_else(|| human_cpp_batch4::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch5::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch6::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch37::lookup_export(&canonical, sym_name))
                .or_else(|| human_cpp_batch59::lookup_export(&canonical, sym_name))
        }
        "dbgeng.dll" => human_cpp_batch59::lookup_export(&canonical, sym_name),
        "mscms.dll" => gui_apps_batch7::lookup_export(&canonical, sym_name),
        "dinput8.dll" => gui_apps_batch8::lookup_export(&canonical, sym_name),
        "msvcp140_atomic_wait.dll" => human_cpp_batch1::lookup_export(&canonical, sym_name)
            .or_else(|| human_cpp_batch35::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch56::lookup_export(&canonical, sym_name)),
        "xmllite.dll" => human_cpp_batch35::lookup_export(&canonical, sym_name),
        "vcomp140.dll" | "urlmon.dll" => human_cpp_batch6::lookup_export(&canonical, sym_name)
            .or_else(|| human_cpp_batch10::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch24::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch34::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch52::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch56::lookup_export(&canonical, sym_name))
            .or_else(|| human_cpp_batch62::lookup_export(&canonical, sym_name)),
        "directml.dll" => human_cpp_batch34::lookup_export(&canonical, sym_name),
        "concrt140.dll" | "d3d12.dll" => human_cpp_batch12::lookup_export(&canonical, sym_name),
        "aclui.dll" => human_cpp_batch46::lookup_export(&canonical, sym_name),
        _ => None,
    }
}

#[inline]
pub(crate) fn is_canonical_user_ptr(addr: usize) -> bool {
    #[cfg(target_pointer_width = "64")]
    const MAX_USER_PTR: usize = 0x0000_8000_0000_0000;
    #[cfg(not(target_pointer_width = "64"))]
    const MAX_USER_PTR: usize = usize::MAX;
    (0x10000..MAX_USER_PTR).contains(&addr)
}

pub(crate) unsafe fn read_cstr_bounded(ptr: *const u8, max_bytes: usize) -> Option<String> {
    if ptr.is_null() || !is_canonical_user_ptr(ptr as usize) {
        return None;
    }
    let mut bytes = Vec::new();
    for i in 0..max_bytes {
        // SAFETY: Caller provides a guest NUL-terminated ANSI/UTF-8 pointer.
        let b = unsafe { std::ptr::read_unaligned(ptr.add(i)) };
        if b == 0 {
            break;
        }
        bytes.push(b);
    }
    Some(String::from_utf8_lossy(&bytes).into_owned())
}

pub(crate) unsafe fn read_wstr_bounded(ptr: *const u16, max_units: usize) -> Option<String> {
    if ptr.is_null() || !is_canonical_user_ptr(ptr as usize) {
        return None;
    }
    let mut units = Vec::new();
    for i in 0..max_units {
        // SAFETY: Caller provides a guest NUL-terminated UTF-16LE pointer.
        let u = unsafe { std::ptr::read_unaligned(ptr.add(i)) };
        if u == 0 {
            break;
        }
        units.push(u);
    }
    Some(String::from_utf16_lossy(&units))
}

pub(crate) unsafe fn read_guid_unaligned(ptr: *const Guid) -> Option<Guid> {
    let addr = ptr as usize;
    #[cfg(target_pointer_width = "64")]
    const MAX_USER_ADDR: usize = 0x0000_8000_0000_0000;
    #[cfg(not(target_pointer_width = "64"))]
    const MAX_USER_ADDR: usize = usize::MAX;
    if !(0x10000..MAX_USER_ADDR).contains(&addr) {
        return None;
    }
    if !addr
        .checked_add(std::mem::size_of::<Guid>())
        .is_some_and(|end| end <= MAX_USER_ADDR)
    {
        return None;
    }
    // SAFETY: Caller provides a readable 16-byte `Guid` in user-space range.
    Some(unsafe { std::ptr::read_unaligned(ptr) })
}

pub(crate) unsafe fn write_guid_unaligned(ptr: *mut Guid, guid: Guid) {
    // SAFETY: Caller ensures `ptr` points to 16 writable bytes.
    unsafe {
        std::ptr::write_unaligned(ptr, guid);
    }
}

/// Process-wide mutex serializing unit tests that mutate [`default_os_ext`] hooks,
/// VFS/recorder/winsock attachments, or shared global OS extension state.
#[cfg(test)]
pub(crate) static GLOBAL_OS_EXT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
pub(crate) fn lock_global_os_ext_for_test() -> std::sync::MutexGuard<'static, ()> {
    GLOBAL_OS_EXT_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::classify_import;
    use al_core::{HostCpuFeatures, ProvenanceMetadata, RunKind};
    use al_loader::ImportSymbol;
    use std::ffi::c_void;

    #[cfg(target_arch = "x86_64")]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "win64" fn($($t),*) -> $r };
        (fn($($t:ty),* $(,)?)) => { unsafe extern "win64" fn($($t),*) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    macro_rules! abi_fn {
        (fn($($t:ty),* $(,)?) -> $r:ty) => { unsafe extern "system" fn($($t),*) -> $r };
        (fn($($t:ty),* $(,)?)) => { unsafe extern "system" fn($($t),*) };
    }

    fn test_recorder() -> FlightRecorder {
        FlightRecorder::new(ProvenanceMetadata::new(
            "win64-os-ext-unit",
            "AnotherLayer",
            "dev",
            HostCpuFeatures::default(),
            false,
            RunKind::SyntheticUnitHarness,
        ))
    }

    fn to_hex(bytes: &[u8]) -> String {
        use std::fmt::Write;
        let mut s = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            let _ = write!(s, "{b:02x}");
        }
        s
    }

    fn wide_z(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    #[test]
    fn registry_crud_enumeration_readonly_and_per_instance_isolation() {
        let rec = test_recorder();
        let ctx_a = Win64OsExtContext::new();
        let ctx_b = Win64OsExtContext::new();

        // Pre-seeded OS/hardware read-only key works and blocks mutation.
        let h_nt = ctx_a
            .advapi32
            .reg_open_key(
                advapi32::HKEY_LOCAL_MACHINE,
                Some("SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion"),
                true,
                Some(&rec),
            )
            .expect("pre-seeded CurrentVersion opens");
        let (ty, val) = ctx_a
            .advapi32
            .reg_query_value(h_nt, Some("ProductName"), false, Some(&rec))
            .expect("ProductName queries");
        assert_eq!(ty, advapi32::REG_SZ);
        assert_eq!(
            String::from_utf8_lossy(&val).trim_end_matches('\0'),
            "Windows 10 Pro"
        );
        assert_eq!(
            ctx_a.advapi32.reg_set_value(
                h_nt,
                Some("ProductName"),
                advapi32::REG_SZ,
                b"Mutated\0",
                false,
                Some(&rec),
            ),
            ERROR_ACCESS_DENIED
        );
        assert_eq!(
            ctx_a
                .advapi32
                .reg_delete_value(h_nt, Some("ProductName"), Some(&rec)),
            ERROR_ACCESS_DENIED
        );
        assert_eq!(
            ctx_a.advapi32.reg_close_key(h_nt, Some(&rec)),
            ERROR_SUCCESS
        );

        // Create / write / query / enumerate / delete in writable HKCU branch.
        let (h_app, disp1) = ctx_a
            .advapi32
            .reg_create_key(
                advapi32::HKEY_CURRENT_USER,
                "Software\\AnotherLayer\\Config",
                true,
                Some(&rec),
            )
            .expect("create key");
        assert_eq!(disp1, advapi32::REG_CREATED_NEW_KEY);
        let (h_app_dup, disp2) = ctx_a
            .advapi32
            .reg_create_key(
                advapi32::HKEY_CURRENT_USER,
                "software\\anotherlayer\\config",
                true,
                Some(&rec),
            )
            .expect("reopen case-insensitively");
        assert_eq!(disp2, advapi32::REG_OPENED_EXISTING_KEY);
        assert_eq!(
            ctx_a.advapi32.reg_close_key(h_app_dup, Some(&rec)),
            ERROR_SUCCESS
        );

        assert_eq!(
            ctx_a.advapi32.reg_set_value(
                h_app,
                Some("Renderer"),
                advapi32::REG_SZ,
                b"Vulkan14\0",
                false,
                Some(&rec),
            ),
            ERROR_SUCCESS
        );
        assert_eq!(
            ctx_a.advapi32.reg_set_value(
                h_app,
                Some("Width"),
                advapi32::REG_DWORD,
                &1920u32.to_le_bytes(),
                true,
                Some(&rec),
            ),
            ERROR_SUCCESS
        );

        // Cross-width query (set ANSI, query wide) and RegGetValueW type check.
        let (rty, rbytes) = ctx_a
            .advapi32
            .reg_get_value(
                advapi32::HKEY_CURRENT_USER,
                Some("Software\\AnotherLayer\\Config"),
                Some("Renderer"),
                advapi32::RRF_RT_REG_SZ,
                Some(&rec),
            )
            .expect("RegGetValueW string");
        assert_eq!(rty, advapi32::REG_SZ);
        let units: Vec<u16> = rbytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(
            String::from_utf16_lossy(&units).trim_end_matches('\0'),
            "Vulkan14"
        );
        assert_eq!(
            ctx_a.advapi32.reg_get_value(
                advapi32::HKEY_CURRENT_USER,
                Some("Software\\AnotherLayer\\Config"),
                Some("Width"),
                advapi32::RRF_RT_REG_SZ,
                Some(&rec),
            ),
            Err(ERROR_UNSUPPORTED_TYPE)
        );

        // Enumeration and deletion
        let v0 = ctx_a.advapi32.reg_enum_value(h_app, 0, Some(&rec)).unwrap();
        let v1 = ctx_a.advapi32.reg_enum_value(h_app, 1, Some(&rec)).unwrap();
        assert_eq!(vec![v0.name, v1.name], vec!["Renderer", "Width"]);
        assert_eq!(
            ctx_a.advapi32.reg_enum_value(h_app, 2, Some(&rec)),
            Err(ERROR_NO_MORE_ITEMS)
        );

        assert_eq!(
            ctx_a
                .advapi32
                .reg_delete_value(h_app, Some("Renderer"), Some(&rec)),
            ERROR_SUCCESS
        );
        assert_eq!(
            ctx_a
                .advapi32
                .reg_query_value(h_app, Some("Renderer"), true, Some(&rec)),
            Err(ERROR_FILE_NOT_FOUND)
        );
        assert_eq!(
            ctx_a.advapi32.reg_close_key(h_app, Some(&rec)),
            ERROR_SUCCESS
        );
        assert_eq!(ctx_a.advapi32.open_registry_handle_count(), 0);

        // Isolation check: ctx_b must NOT see ctx_a's created key.
        assert_eq!(
            ctx_b.advapi32.reg_open_key(
                advapi32::HKEY_CURRENT_USER,
                Some("Software\\AnotherLayer\\Config"),
                true,
                Some(&rec),
            ),
            Err(ERROR_FILE_NOT_FOUND)
        );
        assert_eq!(rec.snapshot(32).rows_lost, 0);
    }

    #[test]
    fn advapi32_abi_registry_etw_and_cryptoapi_roundtrip() {
        let _os_ext_guard = lock_global_os_ext_for_test();
        let reg_create: abi_fn!(
            fn(
                usize,
                *const u16,
                u32,
                *mut u16,
                u32,
                u32,
                *const c_void,
                *mut usize,
                *mut u32,
            ) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegCreateKeyExW").unwrap() as usize,
            )
        };
        let reg_set: abi_fn!(fn(usize, *const u16, u32, u32, *const u8, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegSetValueExW").unwrap() as usize,
            )
        };
        let reg_query: abi_fn!(
            fn(usize, *const u16, *mut u32, *mut u32, *mut u8, *mut u32) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegQueryValueExW").unwrap() as usize,
            )
        };
        let reg_enum_key: abi_fn!(
            fn(usize, u32, *mut u16, *mut u32, *mut u32, *mut u16, *mut u32, *mut u64) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegEnumKeyExW").unwrap() as usize,
            )
        };
        let reg_close: abi_fn!(fn(usize) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegCloseKey").unwrap() as usize,
            )
        };

        let sub = wide_z("Software\\AbiTest\\Child");
        let parent_sub = wide_z("Software\\AbiTest");
        let val_name = wide_z("Count");
        let mut hk_child: usize = 0;
        let mut disp: u32 = 0;
        unsafe {
            assert_eq!(
                reg_create(
                    advapi32::HKEY_CURRENT_USER,
                    sub.as_ptr(),
                    0,
                    std::ptr::null_mut(),
                    0,
                    0,
                    std::ptr::null(),
                    &mut hk_child,
                    &mut disp,
                ),
                0
            );
            assert_ne!(hk_child, 0);
            let dword = 0x1234_5678u32.to_le_bytes();
            assert_eq!(
                reg_set(
                    hk_child,
                    val_name.as_ptr(),
                    0,
                    advapi32::REG_DWORD,
                    dword.as_ptr(),
                    4,
                ),
                0
            );

            // Query size -> MORE_DATA -> exact read
            let mut ty = 0u32;
            let mut cb = 2u32;
            let mut small_buf = [0u8; 2];
            assert_eq!(
                reg_query(
                    hk_child,
                    val_name.as_ptr(),
                    std::ptr::null_mut(),
                    &mut ty,
                    small_buf.as_mut_ptr(),
                    &mut cb,
                ),
                ERROR_MORE_DATA as i32
            );
            assert_eq!(cb, 4);
            let mut out_buf = [0u8; 4];
            assert_eq!(
                reg_query(
                    hk_child,
                    val_name.as_ptr(),
                    std::ptr::null_mut(),
                    &mut ty,
                    out_buf.as_mut_ptr(),
                    &mut cb,
                ),
                0
            );
            assert_eq!(u32::from_le_bytes(out_buf), 0x1234_5678);
            assert_eq!(reg_close(hk_child), 0);

            // Enumerate parent key for `Child`
            let mut hk_parent: usize = 0;
            let reg_open: abi_fn!(fn(usize, *const u16, u32, u32, *mut usize) -> i32) =
                std::mem::transmute(
                    lookup_win64_os_export("advapi32.dll", "RegOpenKeyExW").unwrap() as usize,
                );
            assert_eq!(
                reg_open(
                    advapi32::HKEY_CURRENT_USER,
                    parent_sub.as_ptr(),
                    0,
                    0,
                    &mut hk_parent
                ),
                0
            );
            let mut name_buf = [0u16; 32];
            let mut cch = 32u32;
            assert_eq!(
                reg_enum_key(
                    hk_parent,
                    0,
                    name_buf.as_mut_ptr(),
                    &mut cch,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                0
            );
            assert_eq!(String::from_utf16_lossy(&name_buf[..cch as usize]), "Child");
            assert_eq!(reg_close(hk_parent), 0);
        }

        // ETW & CryptoAPI
        let ev_reg: abi_fn!(fn(*const Guid, *const c_void, *const c_void, *mut u64) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "EventRegister").unwrap() as usize,
            )
        };
        let ev_write: abi_fn!(fn(u64, *const c_void, u32, *const c_void) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "EventWrite").unwrap() as usize,
            )
        };
        let ev_unreg: abi_fn!(fn(u64) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "EventUnregister").unwrap() as usize,
            )
        };
        let mut etw_handle = 0u64;
        unsafe {
            assert_eq!(
                ev_reg(
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &mut etw_handle
                ),
                0
            );
            assert_ne!(etw_handle, 0);
            assert_eq!(
                ev_write(etw_handle, std::ptr::null(), 0, std::ptr::null()),
                0
            );
            assert_eq!(ev_unreg(etw_handle), 0);
        }

        let crypt_acq: abi_fn!(fn(*mut usize, *const u16, *const u16, u32, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "CryptAcquireContextW").unwrap() as usize,
            )
        };
        let crypt_rng: abi_fn!(fn(usize, u32, *mut u8) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "CryptGenRandom").unwrap() as usize,
            )
        };
        let crypt_rel: abi_fn!(fn(usize, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "CryptReleaseContext").unwrap() as usize,
            )
        };
        let mut h_prov = 0usize;
        let mut r1 = [0u8; 32];
        let mut r2 = [0u8; 32];
        unsafe {
            assert_eq!(
                crypt_acq(&mut h_prov, std::ptr::null(), std::ptr::null(), 1, 0),
                1
            );
            assert_eq!(crypt_rng(h_prov, 32, r1.as_mut_ptr()), 1);
            assert_eq!(crypt_rng(h_prov, 32, r2.as_mut_ptr()), 1);
            assert_eq!(crypt_rel(h_prov, 0), 1);
        }
        assert!(r1.iter().any(|&b| b != 0));
        assert_ne!(r1, r2);

        let rtl_gen_random: abi_fn!(fn(*mut u8, u32) -> u8) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "SystemFunction036").unwrap() as usize,
            )
        };
        assert_eq!(
            classify_win64_os_symbol(
                "api-ms-win-security-systemfunctions-l1-1-0.dll",
                "SystemFunction036"
            ),
            Some(ImportResolution::HleImplemented)
        );
        let mut s1 = [0u8; 32];
        let mut s2 = [0u8; 32];
        unsafe {
            assert_eq!(rtl_gen_random(std::ptr::null_mut(), 16), 0);
            assert_eq!(rtl_gen_random(std::ptr::null_mut(), 0), 1);
            assert_eq!(rtl_gen_random(s1.as_mut_ptr(), 32), 1);
            assert_eq!(rtl_gen_random(s2.as_mut_ptr(), 32), 1);
        }
        assert!(s1.iter().any(|&b| b != 0));
        assert_ne!(s1, s2);
    }

    #[test]
    fn bcrypt_nist_sha256_sha1_vectors_and_cng_abi_lifecycle() {
        // Direct FIPS 180-4 NIST CAVP test vectors (SHA-256)
        let mut h = bcrypt::Sha256::new();
        assert_eq!(
            to_hex(&h.clone().finalize()),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        h.update(b"abc");
        assert_eq!(
            to_hex(&h.finalize()),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let mut h2 = bcrypt::Sha256::new();
        let two_block = b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
        // Split across arbitrary unaligned boundaries to test buffering
        h2.update(&two_block[..13]);
        h2.update(&two_block[13..41]);
        h2.update(&two_block[41..]);
        assert_eq!(
            to_hex(&h2.finalize()),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );

        // Direct FIPS 180-4 NIST CAVP test vectors (SHA-1)
        let s1_empty = bcrypt::Sha1::new().finalize();
        assert_eq!(
            to_hex(&s1_empty),
            "da39a3ee5e6b4b0d3255bfef95601890afd80709"
        );
        let mut s1_abc = bcrypt::Sha1::new();
        s1_abc.update(b"abc");
        assert_eq!(
            to_hex(&s1_abc.finalize()),
            "a9993e364706816aba3e25717850c26c9cd0d89d"
        );
        let mut s1_two = bcrypt::Sha1::new();
        s1_two.update(&two_block[..19]);
        s1_two.update(&two_block[19..]);
        assert_eq!(
            to_hex(&s1_two.finalize()),
            "84983e441c3bd26ebaae4aa1f95129e5e54670f1"
        );

        // Full Win64 ABI CNG provider/property/hash/CSPRNG lifecycle
        let open_alg: abi_fn!(fn(*mut *mut c_void, *const u16, *const u16, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("bcrypt.dll", "BCryptOpenAlgorithmProvider").unwrap()
                    as usize,
            )
        };
        let close_alg: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("bcrypt.dll", "BCryptCloseAlgorithmProvider").unwrap()
                    as usize,
            )
        };
        let get_prop: abi_fn!(fn(*mut c_void, *const u16, *mut u8, u32, *mut u32, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("bcrypt.dll", "BCryptGetProperty").unwrap() as usize,
            )
        };
        let create_hash: abi_fn!(
            fn(*mut c_void, *mut *mut c_void, *mut u8, u32, *const u8, u32, u32) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("bcrypt.dll", "BCryptCreateHash").unwrap() as usize,
            )
        };
        let hash_data: abi_fn!(fn(*mut c_void, *const u8, u32, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("bcrypt.dll", "BCryptHashData").unwrap() as usize,
            )
        };
        let finish_hash: abi_fn!(fn(*mut c_void, *mut u8, u32, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("bcrypt.dll", "BCryptFinishHash").unwrap() as usize,
            )
        };
        let destroy_hash: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("bcrypt.dll", "BCryptDestroyHash").unwrap() as usize,
            )
        };
        let gen_rng: abi_fn!(fn(*mut c_void, *mut u8, u32, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("bcrypt.dll", "BCryptGenRandom").unwrap() as usize,
            )
        };

        for (alg_name, expected_digest_len, expected_hex) in [
            (
                "SHA256",
                32u32,
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            ("SHA1", 20u32, "a9993e364706816aba3e25717850c26c9cd0d89d"),
        ] {
            let w_alg = wide_z(alg_name);
            let w_obj_len = wide_z("ObjectLength");
            let w_hash_len = wide_z("HashDigestLength");
            let mut h_alg: *mut c_void = std::ptr::null_mut();
            let mut obj_len = 0u32;
            let mut digest_len = 0u32;
            let mut cb_res = 0u32;
            unsafe {
                assert_eq!(open_alg(&mut h_alg, w_alg.as_ptr(), std::ptr::null(), 0), 0);
                assert_eq!(
                    get_prop(
                        h_alg,
                        w_obj_len.as_ptr(),
                        (&raw mut obj_len).cast::<u8>(),
                        4,
                        &mut cb_res,
                        0,
                    ),
                    0
                );
                assert_eq!(cb_res, 4);
                assert!(obj_len >= 64);

                assert_eq!(
                    get_prop(
                        h_alg,
                        w_hash_len.as_ptr(),
                        (&raw mut digest_len).cast::<u8>(),
                        4,
                        &mut cb_res,
                        0,
                    ),
                    0
                );
                assert_eq!(digest_len, expected_digest_len);

                let mut hash_obj = vec![0u8; obj_len as usize];
                let mut h_hash: *mut c_void = std::ptr::null_mut();
                assert_eq!(
                    create_hash(
                        h_alg,
                        &mut h_hash,
                        hash_obj.as_mut_ptr(),
                        obj_len,
                        std::ptr::null(),
                        0,
                        0,
                    ),
                    0
                );
                assert_eq!(hash_data(h_hash, b"ab".as_ptr(), 2, 0), 0);
                assert_eq!(hash_data(h_hash, b"c".as_ptr(), 1, 0), 0);
                let mut out = vec![0u8; digest_len as usize];
                assert_eq!(finish_hash(h_hash, out.as_mut_ptr(), digest_len, 0), 0);
                assert_eq!(to_hex(&out), expected_hex);
                assert_eq!(destroy_hash(h_hash), 0);
                assert_eq!(close_alg(h_alg, 0), 0);
            }
        }

        // BCryptGenRandom non-zero and distinct via OS CSPRNG
        let mut r_a = [0u8; 32];
        let mut r_b = [0u8; 32];
        unsafe {
            assert_eq!(
                gen_rng(
                    std::ptr::null_mut(),
                    r_a.as_mut_ptr(),
                    32,
                    bcrypt::BCRYPT_USE_SYSTEM_PREFERRED_RNG,
                ),
                0
            );
            assert_eq!(
                gen_rng(
                    std::ptr::null_mut(),
                    r_b.as_mut_ptr(),
                    32,
                    bcrypt::BCRYPT_USE_SYSTEM_PREFERRED_RNG,
                ),
                0
            );
        }
        assert!(r_a.iter().any(|&b| b != 0));
        assert_ne!(r_a, r_b);
    }

    #[test]
    fn ole32_combase_lifecycle_cotaskmem_guids_propvariant_and_cocreate() {
        let ctx = Win64OsExtContext::new();
        let rec = test_recorder();

        // CoInitialize / CoInitializeEx apartment tracking + RPC_E_CHANGED_MODE
        assert_eq!(
            ctx.com.co_initialize_ex(
                std::ptr::null_mut(),
                ole32::COINIT_APARTMENTTHREADED,
                Some(&rec)
            ),
            S_OK
        );
        assert_eq!(
            ctx.com.co_initialize_ex(
                std::ptr::null_mut(),
                ole32::COINIT_APARTMENTTHREADED,
                Some(&rec)
            ),
            S_FALSE
        );
        assert_eq!(
            ctx.com.co_initialize_ex(
                std::ptr::null_mut(),
                ole32::COINIT_MULTITHREADED,
                Some(&rec)
            ),
            RPC_E_CHANGED_MODE
        );
        ctx.com.co_uninitialize(Some(&rec));
        ctx.com.co_uninitialize(Some(&rec));

        // RoInitialize / RoUninitialize
        assert_eq!(
            ctx.com
                .ro_initialize(ole32::RO_INIT_MULTITHREADED, Some(&rec)),
            S_OK
        );
        assert_eq!(
            ctx.com
                .ro_initialize(ole32::RO_INIT_MULTITHREADED, Some(&rec)),
            S_FALSE
        );
        assert_eq!(
            ctx.com
                .ro_initialize(ole32::RO_INIT_SINGLETHREADED, Some(&rec)),
            RPC_E_CHANGED_MODE
        );
        ctx.com.ro_uninitialize(Some(&rec));
        ctx.com.ro_uninitialize(Some(&rec));

        // CoTaskMemAlloc / CoTaskMemRealloc / CoTaskMemFree zero-leak check
        let p1 = ctx.com.task_mem_alloc(16, Some(&rec));
        assert!(!p1.is_null());
        assert_eq!(p1 as usize % 16, 0);
        unsafe { std::ptr::copy_nonoverlapping(b"HelloCOM".as_ptr(), p1.cast::<u8>(), 8) };
        let p2 = ctx.com.task_mem_realloc(p1, 64, Some(&rec));
        assert!(!p2.is_null());
        let head = unsafe { std::slice::from_raw_parts(p2.cast::<u8>(), 8) };
        assert_eq!(head, b"HelloCOM");
        assert_eq!(ctx.com.active_alloc_count(), 1);
        assert_eq!(ctx.com.active_alloc_bytes(), 64);

        // CoTaskMemRealloc(p, 0) frees and returns NULL
        assert!(ctx.com.task_mem_realloc(p2, 0, Some(&rec)).is_null());
        assert_eq!(ctx.com.active_alloc_count(), 0);
        assert_eq!(ctx.com.active_alloc_bytes(), 0);

        // CoCreateGuid + StringFromGUID2
        let guid = ctx.com.create_guid(Some(&rec)).expect("CoCreateGuid");
        assert_eq!((guid.data3 >> 12) & 0xF, 4); // RFC 4122 v4
        assert_eq!((guid.data4[0] >> 6) & 0x3, 2); // RFC 4122 variant 1
        let s_guid = ole32::ComRuntimeState::format_guid(&guid);
        assert_eq!(s_guid.len(), 38);
        assert!(s_guid.starts_with('{') && s_guid.ends_with('}'));
        assert_eq!(s_guid.as_bytes()[15], b'4');

        let str_from_guid2: abi_fn!(fn(*const Guid, *mut u16, i32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("ole32.dll", "StringFromGUID2").unwrap() as usize,
            )
        };
        let mut buf_too_small = [0u16; 38];
        let mut buf_ok = [0u16; 39];
        unsafe {
            assert_eq!(str_from_guid2(&guid, buf_too_small.as_mut_ptr(), 38), 0);
            assert_eq!(str_from_guid2(&guid, buf_ok.as_mut_ptr(), 39), 39);
            assert_eq!(String::from_utf16_lossy(&buf_ok[..38]), s_guid);
        }

        // PropVariantClear frees tracked CoTaskMem LPWSTR and zeroes PROPVARIANT
        let str_ptr = ctx.com.alloc_wide_string("PropVal", Some(&rec));
        assert_eq!(ctx.com.active_alloc_count(), 1);
        let mut propvar = [0u8; 24];
        propvar[0..2].copy_from_slice(&31u16.to_le_bytes()); // VT_LPWSTR
        propvar[8..16].copy_from_slice(&(str_ptr as usize as u64).to_le_bytes());
        unsafe {
            assert_eq!(
                ctx.com
                    .prop_variant_clear(propvar.as_mut_ptr().cast(), Some(&rec)),
                S_OK
            );
        }
        assert_eq!(propvar, [0u8; 24]);
        assert_eq!(ctx.com.active_alloc_count(), 0);

        // CoCreateInstance returns REGDB_E_CLASSNOTREG and E_NOINTERFACE cleanly
        let unknown_clsid = Guid::new(0x1111_2222, 0x3333, 0x4444, [0; 8]);
        let iid_unknown = Guid::new(0, 0, 0, [0xC0, 0, 0, 0, 0, 0, 0, 0x46]);
        assert_eq!(
            ctx.com.co_create_instance(
                &unknown_clsid,
                std::ptr::null_mut(),
                &iid_unknown,
                Some(&rec),
            ),
            REGDB_E_CLASSNOTREG
        );
        assert_eq!(
            ctx.com.co_create_instance(
                &ole32::CLSID_GLOBAL_OPTIONS,
                std::ptr::null_mut(),
                &unknown_clsid,
                Some(&rec),
            ),
            E_NOINTERFACE
        );
    }

    #[test]
    fn shell32_known_folders_cotaskmem_argv_quoting_and_shlwapi_paths() {
        let _os_ext_guard = lock_global_os_ext_for_test();
        let sh_known: abi_fn!(fn(*const Guid, u32, *mut c_void, *mut *mut u16) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("shell32.dll", "SHGetKnownFolderPath").unwrap() as usize,
            )
        };
        let sh_folder: abi_fn!(fn(*mut c_void, i32, *mut c_void, u32, *mut u16) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("shell32.dll", "SHGetFolderPathW").unwrap() as usize,
            )
        };
        let co_free: abi_fn!(fn(*mut c_void)) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("ole32.dll", "CoTaskMemFree").unwrap() as usize,
            )
        };

        let ctx = default_os_ext();
        let base_allocs = ctx.com.active_alloc_count();
        for (guid, expected) in [
            (
                shell32::FOLDERID_ROAMING_APPDATA,
                "C:\\Users\\AnotherLayer\\AppData\\Roaming",
            ),
            (
                shell32::FOLDERID_LOCAL_APPDATA,
                "C:\\Users\\AnotherLayer\\AppData\\Local",
            ),
            (
                shell32::FOLDERID_DOCUMENTS,
                "C:\\Users\\AnotherLayer\\Documents",
            ),
            (shell32::FOLDERID_PROGRAM_DATA, "C:\\ProgramData"),
            (shell32::FOLDERID_PROFILE, "C:\\Users\\AnotherLayer"),
            (
                shell32::FOLDERID_PUBLIC_DOCUMENTS,
                "C:\\Users\\Public\\Documents",
            ),
            (
                shell32::FOLDERID_USER_SAVES,
                "C:\\Users\\AnotherLayer\\SavedData",
            ),
        ] {
            let mut out_ptr: *mut u16 = std::ptr::null_mut();
            unsafe {
                assert_eq!(sh_known(&guid, 0, std::ptr::null_mut(), &mut out_ptr), S_OK);
                assert!(!out_ptr.is_null());
                let text = read_wstr_bounded(out_ptr, 260).unwrap();
                assert_eq!(text, expected);
                co_free(out_ptr.cast());
            }
        }
        assert_eq!(ctx.com.active_alloc_count(), base_allocs);

        let mut legacy_buf = [0u16; 260];
        unsafe {
            assert_eq!(
                sh_folder(
                    std::ptr::null_mut(),
                    shell32::CSIDL_LOCAL_APPDATA,
                    std::ptr::null_mut(),
                    0,
                    legacy_buf.as_mut_ptr(),
                ),
                S_OK
            );
            assert_eq!(
                read_wstr_bounded(legacy_buf.as_ptr(), 260).unwrap(),
                "C:\\Users\\AnotherLayer\\AppData\\Local"
            );
        }

        // CommandLineToArgvW quoting and backslash escaping
        let parsed = shell32::parse_command_line_w(
            r#""C:\Program Files\App\host.exe" --flag "hello world" "a\"b" c\\d "e\\""#,
        );
        assert_eq!(
            parsed,
            vec![
                r"C:\Program Files\App\host.exe",
                "--flag",
                "hello world",
                r#"a"b"#,
                r"c\\d",
                r"e\",
            ]
        );

        let cmd_to_argv: abi_fn!(fn(*const u16, *mut i32) -> *mut *mut u16) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("shell32.dll", "CommandLineToArgvW").unwrap() as usize,
            )
        };
        let w_cmd = wide_z(r#"app.exe -v "arg two""#);
        let mut argc = 0i32;
        let base_argv = ctx.shell.active_argv_alloc_count();
        unsafe {
            let argv = cmd_to_argv(w_cmd.as_ptr(), &mut argc);
            assert_eq!(argc, 3);
            assert_eq!(read_wstr_bounded(*argv.add(0), 128).unwrap(), "app.exe");
            assert_eq!(read_wstr_bounded(*argv.add(1), 128).unwrap(), "-v");
            assert_eq!(read_wstr_bounded(*argv.add(2), 128).unwrap(), "arg two");
            assert!((*argv.add(3)).is_null());
            assert!(ctx.shell.free_argv_w(argv));
        }
        assert_eq!(ctx.shell.active_argv_alloc_count(), base_argv);

        // shlwapi PathRemoveFileSpecW / PathFindExtensionW / sandboxed PathFileExistsW
        let mut p1: Vec<u16> = "C:\\dir\\sub\\file.ext".encode_utf16().collect();
        assert!(shell32::path_remove_file_spec_units(&mut p1));
        assert_eq!(String::from_utf16_lossy(&p1), "C:\\dir\\sub");
        assert!(shell32::path_remove_file_spec_units(&mut p1));
        assert_eq!(String::from_utf16_lossy(&p1), "C:\\dir");
        assert!(shell32::path_remove_file_spec_units(&mut p1));
        assert_eq!(String::from_utf16_lossy(&p1), "C:\\");
        assert!(!shell32::path_remove_file_spec_units(&mut p1));

        let path_ext: abi_fn!(fn(*const u16) -> *const u16) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("shlwapi.dll", "PathFindExtensionW").unwrap() as usize,
            )
        };
        let with_ext = wide_z("C:\\dir.v1\\shader.dxbc");
        let no_ext = wide_z("C:\\dir.v1\\shader");
        unsafe {
            let ext1 = path_ext(with_ext.as_ptr());
            assert_eq!(read_wstr_bounded(ext1, 64).unwrap(), ".dxbc");
            let ext2 = path_ext(no_ext.as_ptr());
            assert_eq!(read_wstr_bounded(ext2, 64).unwrap(), "");
        }

        // PathFileExistsW must respect sandbox containment
        let local_ctx = Win64OsExtContext::new();
        assert!(local_ctx
            .shell
            .path_file_exists("C:\\Users\\AnotherLayer\\AppData\\Local", None));
        assert!(!local_ctx
            .shell
            .path_file_exists("C:\\Windows\\System32\\..\\..\\secret", None));
        assert!(!local_ctx
            .shell
            .path_file_exists("\\\\server\\share\\file", None));
    }

    #[test]
    fn mfplat_lifecycle_stubs_and_resolver_coverage() {
        let _os_ext_guard = lock_global_os_ext_for_test();
        let _mf_guard = crate::mfplat_com::MF_GLOBAL_TEST_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mf_startup: abi_fn!(fn(u32, u32) -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("mfplat.dll", "MFStartup").unwrap() as usize)
        };
        let mf_shutdown: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(lookup_win64_os_export("mfplat.dll", "MFShutdown").unwrap() as usize)
        };
        let mf_lock: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("mfplat.dll", "MFLockPlatform").unwrap() as usize,
            )
        };
        let mf_unlock: abi_fn!(fn() -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("mfplat.dll", "MFUnlockPlatform").unwrap() as usize,
            )
        };
        let mf_attrs: abi_fn!(fn(*mut *mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("mfplat.dll", "MFCreateAttributes").unwrap() as usize,
            )
        };
        let mf_media: abi_fn!(fn(*mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("mfplat.dll", "MFCreateMediaType").unwrap() as usize,
            )
        };
        let mf_async: abi_fn!(fn(*mut c_void, *mut c_void, *mut c_void, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("mfplat.dll", "MFCreateAsyncResult").unwrap() as usize,
            )
        };

        let ctx = default_os_ext();
        let initial_objects = ctx.mfplat.active_object_count();
        unsafe {
            assert_eq!(mf_startup(0x0002_0070, 0), S_OK);
            assert_eq!(mf_lock(), S_OK);
            let mut out = std::ptr::null_mut();
            assert_eq!(mf_attrs(&mut out, 4), S_OK);
            assert!(!out.is_null());
            let attrs_rel: abi_fn!(fn(*mut c_void) -> u32) = {
                let vtbl = *out.cast::<*const *const c_void>();
                std::mem::transmute_copy(&*vtbl.add(2))
            };
            assert_eq!(attrs_rel(out), 0);

            out = std::ptr::null_mut();
            assert_eq!(mf_media(&mut out), S_OK);
            assert!(!out.is_null());
            let media_rel: abi_fn!(fn(*mut c_void) -> u32) = {
                let vtbl = *out.cast::<*const *const c_void>();
                std::mem::transmute_copy(&*vtbl.add(2))
            };
            assert_eq!(media_rel(out), 0);

            out = 1usize as *mut c_void;
            assert_eq!(
                mf_async(
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut out
                ),
                E_NOTIMPL
            );
            assert!(out.is_null());
            assert_eq!(mf_unlock(), S_OK);
            assert_eq!(mf_shutdown(), S_OK);
        }
        assert_eq!(ctx.mfplat.startup_ref_count(), 0);
        assert_eq!(ctx.mfplat.platform_lock_count(), 0);
        assert_eq!(ctx.mfplat.active_object_count(), initial_objects);
        assert!(!ctx.mfplat.recent_logs().is_empty());

        // Resolver classification checks (direct DLLs + API-Sets)
        for (dll, sym, expected) in [
            (
                "advapi32.dll",
                "RegOpenKeyExW",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-core-registry-l1-1-0.dll",
                "RegGetValueW",
                ImportResolution::HleImplemented,
            ),
            (
                "advapi32.dll",
                "EventRegister",
                ImportResolution::HleStubbed,
            ),
            (
                "bcrypt.dll",
                "BCryptCreateHash",
                ImportResolution::HleImplemented,
            ),
            (
                "api-ms-win-core-bcrypt-l1-1-0.dll",
                "BCryptFinishHash",
                ImportResolution::HleImplemented,
            ),
            (
                "ole32.dll",
                "CoTaskMemRealloc",
                ImportResolution::HleImplemented,
            ),
            (
                "combase.dll",
                "RoInitialize",
                ImportResolution::HleImplemented,
            ),
            (
                "shell32.dll",
                "SHGetKnownFolderPath",
                ImportResolution::HleImplemented,
            ),
            (
                "shlwapi.dll",
                "PathFindExtensionW",
                ImportResolution::HleImplemented,
            ),
            ("mfplat.dll", "MFStartup", ImportResolution::HleImplemented),
            (
                "mfplat.dll",
                "MFCreateAttributes",
                ImportResolution::HleImplemented,
            ),
            (
                "mfplat.dll",
                "MFCreateMediaType",
                ImportResolution::HleImplemented,
            ),
            (
                "mfplat.dll",
                "MFCreateMemoryBuffer",
                ImportResolution::HleImplemented,
            ),
            (
                "mfplat.dll",
                "MFCreateAlignedMemoryBuffer",
                ImportResolution::HleImplemented,
            ),
            (
                "mfplat.dll",
                "MFCreateSample",
                ImportResolution::HleImplemented,
            ),
            (
                "mfplat.dll",
                "MFCreateAsyncResult",
                ImportResolution::HleStubbed,
            ),
            (
                "mfreadwrite.dll",
                "MFCreateSourceReaderFromURL",
                ImportResolution::HleImplemented,
            ),
            (
                "mfreadwrite.dll",
                "MFCreateSourceReaderFromByteStream",
                ImportResolution::HleImplemented,
            ),
        ] {
            assert_eq!(
                classify_import(
                    dll,
                    &ImportSymbol::ByName {
                        hint: 0,
                        name: sym.to_owned(),
                    },
                ),
                expected,
                "classification mismatch for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "missing export lookup for {dll}!{sym}"
            );
        }
    }

    #[test]
    fn all_required_exports_and_extended_abi_edge_cases() {
        let _os_ext_guard = lock_global_os_ext_for_test();
        // 1. Every requested symbol across all 7 DLLs resolves via lookup_win64_os_export
        let required_exports: &[(&str, &[&str])] = &[
            (
                "advapi32.dll",
                &[
                    "RegOpenKeyExW",
                    "RegOpenKeyExA",
                    "RegCreateKeyExW",
                    "RegCreateKeyExA",
                    "RegQueryValueExW",
                    "RegQueryValueExA",
                    "RegSetValueExW",
                    "RegSetValueExA",
                    "RegCloseKey",
                    "RegEnumKeyExW",
                    "RegEnumValueW",
                    "RegDeleteValueW",
                    "RegGetValueW",
                    "EventRegister",
                    "EventUnregister",
                    "EventWrite",
                    "CryptAcquireContextW",
                    "CryptGenRandom",
                    "CryptReleaseContext",
                    "SystemFunction036",
                ],
            ),
            (
                "bcrypt.dll",
                &[
                    "BCryptGenRandom",
                    "BCryptOpenAlgorithmProvider",
                    "BCryptCloseAlgorithmProvider",
                    "BCryptGetProperty",
                    "BCryptCreateHash",
                    "BCryptHashData",
                    "BCryptFinishHash",
                    "BCryptDestroyHash",
                ],
            ),
            (
                "ole32.dll",
                &[
                    "CoInitialize",
                    "CoInitializeEx",
                    "CoUninitialize",
                    "CoTaskMemAlloc",
                    "CoTaskMemRealloc",
                    "CoTaskMemFree",
                    "CoCreateGuid",
                    "StringFromGUID2",
                    "PropVariantClear",
                    "CoCreateInstance",
                ],
            ),
            (
                "combase.dll",
                &[
                    "CoInitialize",
                    "CoInitializeEx",
                    "CoUninitialize",
                    "RoInitialize",
                    "RoUninitialize",
                    "CoTaskMemAlloc",
                    "CoTaskMemRealloc",
                    "CoTaskMemFree",
                    "CoCreateGuid",
                    "StringFromGUID2",
                    "PropVariantClear",
                    "CoCreateInstance",
                ],
            ),
            (
                "shell32.dll",
                &[
                    "SHGetKnownFolderPath",
                    "SHGetFolderPathW",
                    "CommandLineToArgvW",
                ],
            ),
            (
                "shlwapi.dll",
                &[
                    "PathFileExistsW",
                    "PathRemoveFileSpecW",
                    "PathFindExtensionW",
                ],
            ),
            (
                "mfplat.dll",
                &[
                    "MFStartup",
                    "MFShutdown",
                    "MFLockPlatform",
                    "MFUnlockPlatform",
                    "MFCreateAttributes",
                    "MFCreateMediaType",
                    "MFCreateMemoryBuffer",
                    "MFCreateAlignedMemoryBuffer",
                    "MFCreateSample",
                    "MFCreateAsyncResult",
                    "MFTEnumEx",
                    "MFTEnum",
                    "MFCreateFile",
                ],
            ),
            (
                "mfreadwrite.dll",
                &[
                    "MFCreateSourceReaderFromURL",
                    "MFCreateSourceReaderFromByteStream",
                    "MFCreateSinkWriterFromURL",
                    "MFCreateSinkWriterFromMediaSink",
                ],
            ),
        ];
        for &(dll, syms) in required_exports {
            for &sym in syms {
                assert!(
                    lookup_win64_os_export(dll, sym).is_some(),
                    "missing export {dll}!{sym}"
                );
            }
        }

        // 2. NIST FIPS 180-4 1,000,000 'a' SHA-256 & SHA-1 vectors
        let million_a = vec![b'a'; 1_000_000];
        let mut sha256_m = bcrypt::Sha256::new();
        sha256_m.update(&million_a);
        assert_eq!(
            to_hex(&sha256_m.finalize()),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
        let mut sha1_m = bcrypt::Sha1::new();
        sha1_m.update(&million_a);
        assert_eq!(
            to_hex(&sha1_m.finalize()),
            "34aa973cd4c4daa4f61eeb2bdbad27316534016f"
        );

        // 3. BCryptGenRandom with explicit RNG algorithm handle
        let open_alg: abi_fn!(fn(*mut *mut c_void, *const u16, *const u16, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("bcrypt.dll", "BCryptOpenAlgorithmProvider").unwrap()
                    as usize,
            )
        };
        let close_alg: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("bcrypt.dll", "BCryptCloseAlgorithmProvider").unwrap()
                    as usize,
            )
        };
        let gen_rng: abi_fn!(fn(*mut c_void, *mut u8, u32, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("bcrypt.dll", "BCryptGenRandom").unwrap() as usize,
            )
        };
        let w_rng = wide_z("RNG");
        let mut h_rng: *mut c_void = std::ptr::null_mut();
        let mut rng_buf = [0u8; 24];
        unsafe {
            assert_eq!(open_alg(&mut h_rng, w_rng.as_ptr(), std::ptr::null(), 0), 0);
            assert_eq!(gen_rng(h_rng, rng_buf.as_mut_ptr(), 24, 0), 0);
            assert_eq!(close_alg(h_rng, 0), 0);
        }
        assert!(rng_buf.iter().any(|&b| b != 0));

        // 4. Advapi32 ANSI/Wide ABI RegCreateKeyExA, RegSetValueExA, RegQueryValueExA, RegEnumValueW, RegGetValueW, RegDeleteValueW
        let reg_create_a: abi_fn!(
            fn(
                usize,
                *const u8,
                u32,
                *mut u8,
                u32,
                u32,
                *const c_void,
                *mut usize,
                *mut u32,
            ) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegCreateKeyExA").unwrap() as usize,
            )
        };
        let reg_set_a: abi_fn!(fn(usize, *const u8, u32, u32, *const u8, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegSetValueExA").unwrap() as usize,
            )
        };
        let reg_query_a: abi_fn!(
            fn(usize, *const u8, *mut u32, *mut u32, *mut u8, *mut u32) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegQueryValueExA").unwrap() as usize,
            )
        };
        let reg_enum_val: abi_fn!(
            fn(usize, u32, *mut u16, *mut u32, *mut u32, *mut u32, *mut u8, *mut u32) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegEnumValueW").unwrap() as usize,
            )
        };
        let reg_get_w: abi_fn!(
            fn(usize, *const u16, *const u16, u32, *mut u32, *mut c_void, *mut u32) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegGetValueW").unwrap() as usize,
            )
        };
        let reg_del_w: abi_fn!(fn(usize, *const u16) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegDeleteValueW").unwrap() as usize,
            )
        };
        let reg_close: abi_fn!(fn(usize) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegCloseKey").unwrap() as usize,
            )
        };

        let mut hk_a = 0usize;
        let sub_a = b"Software\\ExtAbiTest\0";
        let val_a = b"Label\0";
        let w_sub = wide_z("Software\\ExtAbiTest");
        let w_val = wide_z("Label");
        unsafe {
            assert_eq!(
                reg_create_a(
                    advapi32::HKEY_CURRENT_USER,
                    sub_a.as_ptr(),
                    0,
                    std::ptr::null_mut(),
                    0,
                    0,
                    std::ptr::null(),
                    &mut hk_a,
                    std::ptr::null_mut(),
                ),
                0
            );
            assert_eq!(
                reg_set_a(
                    hk_a,
                    val_a.as_ptr(),
                    0,
                    advapi32::REG_SZ,
                    c"OkVal".as_ptr().cast::<u8>(),
                    6
                ),
                0
            );
            let mut qbuf = [0u8; 16];
            let mut qcb = 16u32;
            let mut qty = 0u32;
            assert_eq!(
                reg_query_a(
                    hk_a,
                    val_a.as_ptr(),
                    std::ptr::null_mut(),
                    &mut qty,
                    qbuf.as_mut_ptr(),
                    &mut qcb,
                ),
                0
            );
            assert_eq!(&qbuf[..qcb as usize], b"OkVal\0");

            let mut ev_name = [0u16; 32];
            let mut ev_cch = 32u32;
            let mut ev_ty = 0u32;
            let mut ev_data = [0u8; 32];
            let mut ev_cb = 32u32;
            assert_eq!(
                reg_enum_val(
                    hk_a,
                    0,
                    ev_name.as_mut_ptr(),
                    &mut ev_cch,
                    std::ptr::null_mut(),
                    &mut ev_ty,
                    ev_data.as_mut_ptr(),
                    &mut ev_cb,
                ),
                0
            );
            assert_eq!(
                String::from_utf16_lossy(&ev_name[..ev_cch as usize]),
                "Label"
            );

            let mut gw_buf = [0u16; 16];
            let mut gw_cb = 32u32;
            assert_eq!(
                reg_get_w(
                    advapi32::HKEY_CURRENT_USER,
                    w_sub.as_ptr(),
                    w_val.as_ptr(),
                    advapi32::RRF_RT_REG_SZ,
                    std::ptr::null_mut(),
                    gw_buf.as_mut_ptr().cast(),
                    &mut gw_cb,
                ),
                0
            );
            assert_eq!(read_wstr_bounded(gw_buf.as_ptr(), 16).unwrap(), "OkVal");
            assert_eq!(reg_del_w(hk_a, w_val.as_ptr()), 0);
            assert_eq!(reg_close(hk_a), 0);
        }

        // 5. VfsRouter-backed PathFileExistsW + PathRemoveFileSpecW ABI + VT_BLOB PropVariantClear
        let unique = format!(
            "al_win64_os_ext_test_{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(1)
        );
        let tmp_dir = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&tmp_dir).expect("create temp sandbox dir");
        std::fs::write(tmp_dir.join("hello.txt"), b"ok").expect("write temp file");
        let vfs = Arc::new(VfsRouter::default());
        vfs.mount_root("T:\\", &tmp_dir).expect("mount T:\\");
        let local_ctx = Win64OsExtContext::new();
        local_ctx.attach_vfs(vfs);
        assert!(local_ctx.shell.path_file_exists("T:\\hello.txt", None));
        assert!(!local_ctx.shell.path_file_exists("T:\\missing.txt", None));
        assert!(!local_ctx
            .shell
            .path_file_exists("T:\\..\\outside.txt", None));
        let _ = std::fs::remove_dir_all(&tmp_dir);

        let path_remove: abi_fn!(fn(*mut u16) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("shlwapi.dll", "PathRemoveFileSpecW").unwrap() as usize,
            )
        };
        let mut p_abi = wide_z("C:\\Folder\\Item.dat");
        unsafe {
            assert_eq!(path_remove(p_abi.as_mut_ptr()), 1);
            assert_eq!(read_wstr_bounded(p_abi.as_ptr(), 64).unwrap(), "C:\\Folder");
        }

        // VT_BLOB PropVariantClear ABI frees CoTaskMemAlloc'd blob pointer cleanly
        let co_alloc: abi_fn!(fn(usize) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("combase.dll", "CoTaskMemAlloc").unwrap() as usize,
            )
        };
        let pv_clear: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("ole32.dll", "PropVariantClear").unwrap() as usize,
            )
        };
        let base_allocs = default_os_ext().com.active_alloc_count();
        unsafe {
            let blob = co_alloc(32);
            assert!(!blob.is_null());
            let mut pv = [0u8; 24];
            pv[0..2].copy_from_slice(&65u16.to_le_bytes()); // VT_BLOB
            pv[8..12].copy_from_slice(&32u32.to_le_bytes());
            pv[16..24].copy_from_slice(&(blob as usize as u64).to_le_bytes());
            assert_eq!(pv_clear(pv.as_mut_ptr().cast()), S_OK);
            assert_eq!(pv, [0u8; 24]);
        }
        assert_eq!(default_os_ext().com.active_alloc_count(), base_allocs);
    }

    #[test]
    fn ro_get_activation_factory_handles_nulls_and_returns_classnotreg() {
        let _os_ext_guard = lock_global_os_ext_for_test();
        assert_eq!(
            classify_win64_os_symbol("combase.dll", "RoGetActivationFactory"),
            Some(ImportResolution::HleImplemented)
        );
        assert_eq!(
            classify_win64_os_symbol("ole32.dll", "RoGetActivationFactory"),
            Some(ImportResolution::HleImplemented)
        );
        let addr_combase = lookup_win64_os_export("combase.dll", "RoGetActivationFactory")
            .expect("combase!RoGetActivationFactory");
        let addr_ole32 = lookup_win64_os_export("ole32.dll", "RoGetActivationFactory")
            .expect("ole32!RoGetActivationFactory");
        assert_eq!(addr_combase, addr_ole32);

        let ro_get: abi_fn!(fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32) =
            unsafe { std::mem::transmute(addr_combase as usize) };
        let iid = Guid::new(0x0000_0035, 0, 0, [0xC0, 0, 0, 0, 0, 0, 0, 0x46]);
        let mut out: *mut c_void = 1usize as *mut c_void;
        unsafe {
            assert_eq!(
                ro_get(std::ptr::null_mut(), &iid, std::ptr::null_mut()),
                E_POINTER
            );
            assert_eq!(ro_get(std::ptr::null_mut(), &iid, &mut out), E_INVALIDARG);
            assert!(out.is_null());

            let class_name = wide_z("Windows.UI.ViewManagement.UISettings");
            let mut hstr: *mut c_void = std::ptr::null_mut();
            let create_str: abi_fn!(fn(*const u16, u32, *mut *mut c_void) -> i32) =
                std::mem::transmute(
                    lookup_win64_os_export("combase.dll", "WindowsCreateString").unwrap() as usize,
                );
            let del_str: abi_fn!(fn(*mut c_void) -> i32) = std::mem::transmute(
                lookup_win64_os_export("combase.dll", "WindowsDeleteString").unwrap() as usize,
            );
            assert_eq!(
                create_str(
                    class_name.as_ptr(),
                    (class_name.len() - 1) as u32,
                    &mut hstr
                ),
                S_OK
            );
            out = 1usize as *mut c_void;
            assert_eq!(ro_get(hstr, &iid, &mut out), REGDB_E_CLASSNOTREG);
            assert!(out.is_null());
            assert_eq!(del_str(hstr), S_OK);
        }

        let inc_mta: abi_fn!(fn(*mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("combase.dll", "CoIncrementMTAUsage")
                    .expect("combase!CoIncrementMTAUsage") as usize,
            )
        };
        let dec_mta: abi_fn!(fn(*mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("ole32.dll", "CoDecrementMTAUsage")
                    .expect("ole32!CoDecrementMTAUsage") as usize,
            )
        };
        unsafe {
            assert_eq!(inc_mta(std::ptr::null_mut()), E_INVALIDARG);
            let mut cookie = std::ptr::null_mut();
            assert_eq!(inc_mta(&mut cookie), S_OK);
            assert!(!cookie.is_null());
            assert_eq!(dec_mta(cookie), S_OK);
            assert_eq!(dec_mta(cookie), E_INVALIDARG);
        }
    }

    #[test]
    fn entry142_existing_module_uv_exports_work_end_to_end() {
        let _os_ext_guard = lock_global_os_ext_for_test();
        for (dll, sym) in [
            ("advapi32.dll", "RegGetValueA"),
            ("advapi32.dll", "RegDeleteTreeW"),
            ("advapi32.dll", "RegCreateKeyTransactedW"),
            ("advapi32.dll", "RegOpenKeyTransactedW"),
            ("advapi32.dll", "LookupPrivilegeValueA"),
            ("kernel32.dll", "GetConsoleCursorInfo"),
            ("kernel32.dll", "UnregisterWaitEx"),
            ("cfgmgr32.dll", "CM_Get_Device_ID_List_SizeW"),
            ("cfgmgr32.dll", "CM_Get_Device_ID_ListW"),
            ("crypt32.dll", "CertOpenStore"),
            ("crypt32.dll", "CertCreateCertificateChainEngine"),
            ("crypt32.dll", "CertFreeCertificateChainEngine"),
            ("crypt32.dll", "CertSetCertificateContextProperty"),
            ("crypt32.dll", "CertAddEncodedCertificateToStore"),
        ] {
            assert_eq!(
                classify_win64_os_symbol(dll, sym),
                Some(ImportResolution::HleImplemented),
                "classification mismatch for {dll}!{sym}"
            );
            assert!(
                lookup_win64_os_export(dll, sym).is_some(),
                "missing lookup for {dll}!{sym}"
            );
        }

        // 1. Advapi32 transacted registry + RegGetValueA + RegDeleteTreeW + LookupPrivilegeValueA
        let reg_create_tx: abi_fn!(
            fn(
                usize,
                *const u16,
                u32,
                *mut u16,
                u32,
                u32,
                *const c_void,
                *mut usize,
                *mut u32,
                *mut c_void,
                *mut c_void,
            ) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegCreateKeyTransactedW").unwrap() as usize,
            )
        };
        let reg_open_tx: abi_fn!(
            fn(usize, *const u16, u32, u32, *mut usize, *mut c_void, *mut c_void) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegOpenKeyTransactedW").unwrap() as usize,
            )
        };
        let reg_set_a: abi_fn!(fn(usize, *const u8, u32, u32, *const u8, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegSetValueExA").unwrap() as usize,
            )
        };
        let reg_get_a: abi_fn!(
            fn(usize, *const u8, *const u8, u32, *mut u32, *mut c_void, *mut u32) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegGetValueA").unwrap() as usize,
            )
        };
        let reg_del_tree: abi_fn!(fn(usize, *const u16) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegDeleteTreeW").unwrap() as usize,
            )
        };
        let reg_close: abi_fn!(fn(usize) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "RegCloseKey").unwrap() as usize,
            )
        };
        let lookup_priv_a: abi_fn!(fn(*const u8, *const u8, *mut u64) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("advapi32.dll", "LookupPrivilegeValueA").unwrap() as usize,
            )
        };

        const HKEY_CURRENT_USER: usize = 0x8000_0001;
        let sub_w = wide_z("Software\\AnotherLayerUvTest\\Leaf");
        let root_w = wide_z("Software\\AnotherLayerUvTest");
        unsafe {
            let mut hk = 0usize;
            let mut disp = 0u32;
            assert_eq!(
                reg_create_tx(
                    HKEY_CURRENT_USER,
                    sub_w.as_ptr(),
                    0,
                    std::ptr::null_mut(),
                    0,
                    0,
                    std::ptr::null(),
                    &mut hk,
                    &mut disp,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                ERROR_SUCCESS as i32
            );
            assert_eq!(
                reg_set_a(
                    hk,
                    c"Mode".as_ptr().cast::<u8>(),
                    0,
                    1,
                    c"offline".as_ptr().cast::<u8>(),
                    8,
                ),
                ERROR_SUCCESS as i32
            );
            assert_eq!(reg_close(hk), ERROR_SUCCESS as i32);

            let mut hk_open = 0usize;
            assert_eq!(
                reg_open_tx(
                    HKEY_CURRENT_USER,
                    sub_w.as_ptr(),
                    0,
                    0,
                    &mut hk_open,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                ERROR_SUCCESS as i32
            );
            assert_eq!(reg_close(hk_open), ERROR_SUCCESS as i32);

            let mut ty = 0u32;
            let mut buf = [0u8; 32];
            let mut cb = buf.len() as u32;
            assert_eq!(
                reg_get_a(
                    HKEY_CURRENT_USER,
                    c"Software\\AnotherLayerUvTest\\Leaf".as_ptr().cast::<u8>(),
                    c"Mode".as_ptr().cast::<u8>(),
                    0x0000_0002,
                    &mut ty,
                    buf.as_mut_ptr().cast(),
                    &mut cb,
                ),
                ERROR_SUCCESS as i32
            );
            assert_eq!(ty, 1);
            assert_eq!(&buf[..cb as usize], b"offline\0");

            assert_eq!(
                reg_del_tree(HKEY_CURRENT_USER, root_w.as_ptr()),
                ERROR_SUCCESS as i32
            );
            assert_ne!(
                reg_open_tx(
                    HKEY_CURRENT_USER,
                    sub_w.as_ptr(),
                    0,
                    0,
                    &mut hk_open,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
                ERROR_SUCCESS as i32
            );

            let mut luid = 0u64;
            assert_eq!(
                lookup_priv_a(
                    std::ptr::null(),
                    c"SeCreateSymbolicLinkPrivilege".as_ptr().cast::<u8>(),
                    &mut luid
                ),
                1
            );
            assert_ne!(luid, 0);
        }

        // 2. GetConsoleCursorInfo + UnregisterWaitEx + cfgmgr32
        let set_cursor: abi_fn!(fn(*mut c_void, *const cli_batch_ext::ConsoleCursorInfo) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "SetConsoleCursorInfo").unwrap() as usize,
            )
        };
        let get_cursor: abi_fn!(fn(*mut c_void, *mut cli_batch_ext::ConsoleCursorInfo) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "GetConsoleCursorInfo").unwrap() as usize,
            )
        };
        let create_buf: abi_fn!(fn(u32, u32, *const c_void, u32, *mut c_void) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "CreateConsoleScreenBuffer").unwrap()
                    as usize,
            )
        };
        let reg_wait: abi_fn!(
            fn(*mut *mut c_void, *mut c_void, *const c_void, *mut c_void, u32, u32) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "RegisterWaitForSingleObject").unwrap()
                    as usize,
            )
        };
        let unreg_wait_ex: abi_fn!(fn(*mut c_void, *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("kernel32.dll", "UnregisterWaitEx").unwrap() as usize,
            )
        };
        let cm_size: abi_fn!(fn(*mut u32, *const u16, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("cfgmgr32.dll", "CM_Get_Device_ID_List_SizeW").unwrap()
                    as usize,
            )
        };
        let cm_list: abi_fn!(fn(*const u16, *mut u16, u32, u32) -> u32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("cfgmgr32.dll", "CM_Get_Device_ID_ListW").unwrap() as usize,
            )
        };
        unsafe {
            // Cursor calls also write the CLI fallback last error.
            let cli_guard = cli_batch_ext::TEST_LOCK
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let con = create_buf(0, 0, std::ptr::null(), 1, std::ptr::null_mut());
            assert!(!con.is_null());
            let desired = cli_batch_ext::ConsoleCursorInfo {
                dw_size: 50,
                b_visible: 0,
            };
            assert_eq!(set_cursor(con, &desired), 1);
            let mut read_back = cli_batch_ext::ConsoleCursorInfo {
                dw_size: 0,
                b_visible: 1,
            };
            assert_eq!(get_cursor(con, &mut read_back), 1);
            assert_eq!(read_back, desired);
            drop(cli_guard);

            let mut wait_h = std::ptr::null_mut();
            let cb_dummy = 0x1000_0000usize as *const c_void;
            assert_eq!(
                reg_wait(
                    &mut wait_h,
                    1usize as *mut c_void,
                    cb_dummy,
                    std::ptr::null_mut(),
                    0,
                    0
                ),
                1
            );
            assert_eq!(unreg_wait_ex(wait_h, usize::MAX as *mut c_void), 1);

            let mut len = 0u32;
            assert_eq!(cm_size(&mut len, std::ptr::null(), 0), 0);
            assert_eq!(len, 2);
            let mut list_buf = [0xFFFFu16; 4];
            assert_eq!(cm_list(std::ptr::null(), list_buf.as_mut_ptr(), 4, 0), 0);
            assert_eq!(&list_buf[..2], &[0u16, 0u16]);
        }

        // 3. crypt32 CertOpenStore + CertAddEncodedCertificateToStore + CertSetCertificateContextProperty + ChainEngine
        let cert_open: abi_fn!(fn(*const u8, u32, usize, u32, *const c_void) -> *mut c_void) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertOpenStore").unwrap() as usize,
            )
        };
        let cert_add: abi_fn!(
            fn(*mut c_void, u32, *const u8, u32, u32, *mut *const c_void) -> i32
        ) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertAddEncodedCertificateToStore").unwrap()
                    as usize,
            )
        };
        let cert_set_prop: abi_fn!(fn(*const c_void, u32, u32, *const c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertSetCertificateContextProperty").unwrap()
                    as usize,
            )
        };
        let cert_free_ctx: abi_fn!(fn(*const c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertFreeCertificateContext").unwrap()
                    as usize,
            )
        };
        let cert_close: abi_fn!(fn(*mut c_void, u32) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertCloseStore").unwrap() as usize,
            )
        };
        let engine_create: abi_fn!(fn(*const u32, *mut *mut c_void) -> i32) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertCreateCertificateChainEngine").unwrap()
                    as usize,
            )
        };
        let engine_free: abi_fn!(fn(*mut c_void)) = unsafe {
            std::mem::transmute(
                lookup_win64_os_export("crypt32.dll", "CertFreeCertificateChainEngine").unwrap()
                    as usize,
            )
        };
        unsafe {
            let store = cert_open(2usize as *const u8, 1, 0, 0, std::ptr::null());
            assert!(!store.is_null());
            let fake_der = [0x30u8, 0x03, 0x01, 0x01, 0xFF];
            let mut ctx_ptr: *const c_void = std::ptr::null();
            assert_eq!(
                cert_add(
                    store,
                    1,
                    fake_der.as_ptr(),
                    fake_der.len() as u32,
                    3,
                    &mut ctx_ptr
                ),
                1
            );
            assert!(!ctx_ptr.is_null());
            let prop_val = [1u8; 16];
            assert_eq!(cert_set_prop(ctx_ptr, 15, 0, prop_val.as_ptr().cast()), 1);
            assert_eq!(cert_free_ctx(ctx_ptr), 1);
            assert_eq!(cert_close(store, 0), 1);

            let cfg = [64u32; 4];
            let mut engine = std::ptr::null_mut();
            assert_eq!(engine_create(cfg.as_ptr(), &mut engine), 1);
            assert!(!engine.is_null());
            engine_free(engine);
        }
    }
}
