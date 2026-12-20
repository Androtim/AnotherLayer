#![forbid(unsafe_code)]
//! Entry #377: Pure-Rust PE64 resource decoding tests (`RT_DIALOG`, `RT_STRING`, `RT_VERSION`,
//! `RT_ICON` / `RT_GROUP_ICON`, `RT_MENU`, and general `.rsrc` traversal) plus **4,000
//! deterministic adversarial fuzz cases**.

use al_loader::resource_decoders::{
    extract_string_resource, extract_string_resource_in_pe, extract_version_info_full,
    extract_version_info_full_in_pe, parse_dialog_template, parse_group_icon,
    parse_icon_image_info, parse_menu_template, parse_string_table_block, parse_string_table_entry,
    parse_version_info, string_table_location, DialogOrOrd, IconImageFormat, BITMAPINFOHEADER_SIZE,
    DLGTEMPLATEEX_SIGNATURE, DLG_CTRL_BUTTON, DLG_CTRL_COMBOBOX, DLG_CTRL_EDIT, DLG_CTRL_STATIC,
    DS_SETFONT, DS_SHELLFONT, ICON_TYPE_ICON, MAX_DIALOG_ITEMS, MAX_GROUP_ICON_ENTRIES,
    MAX_MENU_DEPTH, MAX_MENU_ITEMS, MAX_VERSION_NODES, MENUEX_RESINFO_END, MENUEX_RESINFO_POPUP,
    MFT_SEPARATOR, MF_END, MF_POPUP, PNG_SIGNATURE,
};
use al_loader::resources::{
    find_resource_data, find_resource_data_in_pe, list_resource_types, list_resource_types_in_pe,
    list_resources, list_resources_in_pe, list_resources_of_type, list_resources_of_type_in_pe,
    parse_vs_fixed_file_info, resource_directory, ResourceId, IMAGE_DIRECTORY_ENTRY_RESOURCE,
    IMAGE_RESOURCE_DATA_IS_DIRECTORY, IMAGE_RESOURCE_NAME_IS_STRING, LANG_EN_US, RT_DIALOG,
    RT_GROUP_ICON, RT_ICON, RT_MENU, RT_STRING, RT_VERSION, VFT_APP, VOS_NT_WINDOWS32,
    VS_FFI_SIGNATURE, VS_FF_SPECIALBUILD,
};
use al_loader::{
    Pe64Image, IMAGE_DOS_SIGNATURE, IMAGE_FILE_MACHINE_AMD64, IMAGE_NT_OPTIONAL_HDR64_MAGIC,
    IMAGE_NT_SIGNATURE,
};

#[derive(Clone)]
struct SplitMix64(u64);

impl SplitMix64 {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() as usize) % bound
    }

    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }

    fn next_u16(&mut self) -> u16 {
        self.next_u64() as u16
    }

    fn fill_bytes(&mut self, dst: &mut [u8]) {
        for chunk in dst.chunks_mut(8) {
            let v = self.next_u64().to_le_bytes();
            let n = chunk.len();
            chunk.copy_from_slice(&v[..n]);
        }
    }
}

fn write_u16(buf: &mut [u8], off: usize, val: u16) {
    buf[off..off + 2].copy_from_slice(&val.to_le_bytes());
}

fn write_u32(buf: &mut [u8], off: usize, val: u32) {
    buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u64(buf: &mut [u8], off: usize, val: u64) {
    buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

fn push_utf16_nul(out: &mut Vec<u8>, s: &str) {
    for u in s.encode_utf16() {
        out.extend_from_slice(&u.to_le_bytes());
    }
    out.extend_from_slice(&0u16.to_le_bytes());
}

fn utf16_nul_bytes(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    push_utf16_nul(&mut out, s);
    out
}

fn align4(out: &mut Vec<u8>) {
    while out.len() % 4 != 0 {
        out.push(0);
    }
}

fn build_std_dialog_sample() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&(0x80C8_0080u32 | DS_SETFONT).to_le_bytes());
    buf.extend_from_slice(&0x0000_0000u32.to_le_bytes());
    buf.extend_from_slice(&3u16.to_le_bytes()); // 3 controls
    buf.extend_from_slice(&0i16.to_le_bytes());
    buf.extend_from_slice(&0i16.to_le_bytes());
    buf.extend_from_slice(&260i16.to_le_bytes());
    buf.extend_from_slice(&160i16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes()); // no menu
    buf.extend_from_slice(&0u16.to_le_bytes()); // default class
    push_utf16_nul(&mut buf, "Session Config");
    buf.extend_from_slice(&8u16.to_le_bytes());
    push_utf16_nul(&mut buf, "MS Shell Dlg");

    // Control 0: Static label
    align4(&mut buf);
    buf.extend_from_slice(&0x5000_0000u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&10i16.to_le_bytes());
    buf.extend_from_slice(&12i16.to_le_bytes());
    buf.extend_from_slice(&60i16.to_le_bytes());
    buf.extend_from_slice(&10i16.to_le_bytes());
    buf.extend_from_slice(&1001u16.to_le_bytes());
    buf.extend_from_slice(&0xFFFFu16.to_le_bytes());
    buf.extend_from_slice(&DLG_CTRL_STATIC.to_le_bytes());
    push_utf16_nul(&mut buf, "Host:");
    buf.extend_from_slice(&1u16.to_le_bytes()); // odd 1-byte creation data
    buf.push(0xAB);

    // Control 1: ComboBox (requires DWORD alignment past odd byte)
    align4(&mut buf);
    buf.extend_from_slice(&0x5021_0003u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&80i16.to_le_bytes());
    buf.extend_from_slice(&10i16.to_le_bytes());
    buf.extend_from_slice(&140i16.to_le_bytes());
    buf.extend_from_slice(&60i16.to_le_bytes());
    buf.extend_from_slice(&1002u16.to_le_bytes());
    buf.extend_from_slice(&0xFFFFu16.to_le_bytes());
    buf.extend_from_slice(&DLG_CTRL_COMBOBOX.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());

    // Control 2: Custom named class button
    align4(&mut buf);
    buf.extend_from_slice(&0x5001_0001u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&190i16.to_le_bytes());
    buf.extend_from_slice(&135i16.to_le_bytes());
    buf.extend_from_slice(&55i16.to_le_bytes());
    buf.extend_from_slice(&14i16.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes());
    push_utf16_nul(&mut buf, "CustomBtn");
    push_utf16_nul(&mut buf, "Open");
    buf.extend_from_slice(&0u16.to_le_bytes());

    buf
}

fn build_ex_dialog_sample() -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(&1u16.to_le_bytes());
    buf.extend_from_slice(&DLGTEMPLATEEX_SIGNATURE.to_le_bytes());
    buf.extend_from_slice(&7u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&(0x80C8_0080u32 | DS_SHELLFONT).to_le_bytes());
    buf.extend_from_slice(&2u16.to_le_bytes());
    buf.extend_from_slice(&5i16.to_le_bytes());
    buf.extend_from_slice(&5i16.to_le_bytes());
    buf.extend_from_slice(&200i16.to_le_bytes());
    buf.extend_from_slice(&100i16.to_le_bytes());
    buf.extend_from_slice(&0xFFFFu16.to_le_bytes());
    buf.extend_from_slice(&200u16.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    push_utf16_nul(&mut buf, "Find Text");
    buf.extend_from_slice(&9u16.to_le_bytes());
    buf.extend_from_slice(&400u16.to_le_bytes());
    buf.push(0);
    buf.push(1);
    push_utf16_nul(&mut buf, "Segoe UI");

    align4(&mut buf);
    buf.extend_from_slice(&10u32.to_le_bytes());
    buf.extend_from_slice(&0x200u32.to_le_bytes());
    buf.extend_from_slice(&0x5081_0080u32.to_le_bytes());
    buf.extend_from_slice(&10i16.to_le_bytes());
    buf.extend_from_slice(&10i16.to_le_bytes());
    buf.extend_from_slice(&120i16.to_le_bytes());
    buf.extend_from_slice(&14i16.to_le_bytes());
    buf.extend_from_slice(&50001u32.to_le_bytes());
    buf.extend_from_slice(&0xFFFFu16.to_le_bytes());
    buf.extend_from_slice(&DLG_CTRL_EDIT.to_le_bytes());
    buf.extend_from_slice(&0u16.to_le_bytes());
    buf.extend_from_slice(&5u16.to_le_bytes());
    buf.extend_from_slice(&[1, 2, 3, 4, 5]);

    align4(&mut buf);
    buf.extend_from_slice(&11u32.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(&0x5001_0001u32.to_le_bytes());
    buf.extend_from_slice(&140i16.to_le_bytes());
    buf.extend_from_slice(&10i16.to_le_bytes());
    buf.extend_from_slice(&50i16.to_le_bytes());
    buf.extend_from_slice(&14i16.to_le_bytes());
    buf.extend_from_slice(&50002u32.to_le_bytes());
    buf.extend_from_slice(&0xFFFFu16.to_le_bytes());
    buf.extend_from_slice(&DLG_CTRL_BUTTON.to_le_bytes());
    push_utf16_nul(&mut buf, "Find");
    buf.extend_from_slice(&0u16.to_le_bytes());

    buf
}

fn build_string_block_sample(entries: &[&str]) -> Vec<u8> {
    let mut buf = Vec::new();
    for i in 0..16 {
        let text = entries.get(i).copied().unwrap_or("");
        let units: Vec<u16> = text.encode_utf16().collect();
        buf.extend_from_slice(&(units.len() as u16).to_le_bytes());
        for u in units {
            buf.extend_from_slice(&u.to_le_bytes());
        }
    }
    buf
}

fn build_version_node(key: &str, w_type: u16, value: &[u8], children: &[Vec<u8>]) -> Vec<u8> {
    let mut node = Vec::new();
    node.extend_from_slice(&0u16.to_le_bytes());
    let val_len = if w_type == 1 {
        value.len() / 2
    } else {
        value.len()
    };
    node.extend_from_slice(&(val_len as u16).to_le_bytes());
    node.extend_from_slice(&w_type.to_le_bytes());
    push_utf16_nul(&mut node, key);
    align4(&mut node);
    node.extend_from_slice(value);
    if !children.is_empty() {
        align4(&mut node);
        for (i, ch) in children.iter().enumerate() {
            node.extend_from_slice(ch);
            if i + 1 < children.len() {
                align4(&mut node);
            }
        }
    }
    let len = node.len() as u16;
    write_u16(&mut node, 0, len);
    node
}

fn build_version_sample() -> Vec<u8> {
    let s_company = build_version_node("CompanyName", 1, &utf16_nul_bytes("Classic Tools"), &[]);
    let s_product = build_version_node("ProductName", 1, &utf16_nul_bytes("Terminal Suite"), &[]);
    let s_ver = build_version_node("FileVersion", 1, &utf16_nul_bytes("0.81.0.0"), &[]);
    let s_desc = build_version_node("FileDescription", 1, &utf16_nul_bytes("SSH Client"), &[]);
    let tbl_en = build_version_node("040904B0", 1, &[], &[s_company, s_product, s_ver, s_desc]);
    let s_fr_prod = build_version_node("ProductName", 1, &utf16_nul_bytes("Suite Terminal"), &[]);
    let tbl_fr = build_version_node("040C04B0", 1, &[], &[s_fr_prod]);
    let sfi = build_version_node("StringFileInfo", 1, &[], &[tbl_en, tbl_fr]);

    let mut trans = Vec::new();
    trans.extend_from_slice(&0x0409u16.to_le_bytes());
    trans.extend_from_slice(&0x04B0u16.to_le_bytes());
    trans.extend_from_slice(&0x040Cu16.to_le_bytes());
    trans.extend_from_slice(&0x04B0u16.to_le_bytes());
    let var = build_version_node("Translation", 0, &trans, &[]);
    let vfi = build_version_node("VarFileInfo", 1, &[], &[var]);

    let mut ffi = Vec::new();
    for field in [
        VS_FFI_SIGNATURE,
        0x0001_0000,
        0x0000_0051,
        0x0000_0000,
        0x0000_0051,
        0x0000_0002,
        0x3F,
        VS_FF_SPECIALBUILD,
        VOS_NT_WINDOWS32,
        VFT_APP,
        0,
        0,
        0,
    ] {
        ffi.extend_from_slice(&field.to_le_bytes());
    }
    build_version_node("VS_VERSION_INFO", 0, &ffi, &[sfi, vfi])
}

fn build_png_icon_sample(width: u32, height: u32, bit_depth: u8, color_type: u8) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&PNG_SIGNATURE);
    out.extend_from_slice(&13u32.to_be_bytes());
    out.extend_from_slice(b"IHDR");
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&height.to_be_bytes());
    out.push(bit_depth);
    out.push(color_type);
    out.extend_from_slice(&[0, 0, 0]); // compression/filter/interlace
    out.extend_from_slice(&[0xDE, 0xAD, 0xBE, 0xEF]); // CRC placeholder
    out
}

fn build_dib_icon_sample(width: i32, raw_height: i32, bpp: u16) -> Vec<u8> {
    let mut out = vec![0u8; BITMAPINFOHEADER_SIZE + 32];
    write_u32(&mut out, 0, BITMAPINFOHEADER_SIZE as u32);
    write_u32(&mut out, 4, width as u32);
    write_u32(&mut out, 8, raw_height as u32);
    write_u16(&mut out, 12, 1);
    write_u16(&mut out, 14, bpp);
    out
}

fn build_group_icon_sample() -> Vec<u8> {
    let mut grp = Vec::new();
    grp.extend_from_slice(&0u16.to_le_bytes());
    grp.extend_from_slice(&ICON_TYPE_ICON.to_le_bytes());
    grp.extend_from_slice(&2u16.to_le_bytes());
    // 16x16 32bpp DIB -> RT_ICON 1
    grp.extend_from_slice(&[16, 16, 0, 0]);
    grp.extend_from_slice(&1u16.to_le_bytes());
    grp.extend_from_slice(&32u16.to_le_bytes());
    grp.extend_from_slice(&1128u32.to_le_bytes());
    grp.extend_from_slice(&1u16.to_le_bytes());
    // 256x256 PNG -> RT_ICON 2
    grp.extend_from_slice(&[0, 0, 0, 0]);
    grp.extend_from_slice(&1u16.to_le_bytes());
    grp.extend_from_slice(&32u16.to_le_bytes());
    grp.extend_from_slice(&3200u32.to_le_bytes());
    grp.extend_from_slice(&2u16.to_le_bytes());
    grp
}

fn build_std_menu_sample() -> Vec<u8> {
    let mut m = Vec::new();
    m.extend_from_slice(&0u16.to_le_bytes());
    m.extend_from_slice(&0u16.to_le_bytes());
    // &File popup
    m.extend_from_slice(&MF_POPUP.to_le_bytes());
    push_utf16_nul(&mut m, "&File");
    // Nested &Recent popup
    m.extend_from_slice(&MF_POPUP.to_le_bytes());
    push_utf16_nul(&mut m, "&Recent");
    m.extend_from_slice(&MF_END.to_le_bytes());
    m.extend_from_slice(&501u16.to_le_bytes());
    push_utf16_nul(&mut m, "session1.cfg");
    // separator
    m.extend_from_slice(&0u16.to_le_bytes());
    m.extend_from_slice(&0u16.to_le_bytes());
    push_utf16_nul(&mut m, "");
    // Exit (MF_END closes &File)
    m.extend_from_slice(&MF_END.to_le_bytes());
    m.extend_from_slice(&502u16.to_le_bytes());
    push_utf16_nul(&mut m, "E&xit");
    // &Help popup (MF_END at root)
    m.extend_from_slice(&(MF_POPUP | MF_END).to_le_bytes());
    push_utf16_nul(&mut m, "&Help");
    m.extend_from_slice(&MF_END.to_le_bytes());
    m.extend_from_slice(&600u16.to_le_bytes());
    push_utf16_nul(&mut m, "&About");
    m
}

fn build_ex_menu_sample() -> Vec<u8> {
    let mut m = Vec::new();
    m.extend_from_slice(&1u16.to_le_bytes());
    m.extend_from_slice(&4u16.to_le_bytes());
    m.extend_from_slice(&0u32.to_le_bytes());

    align4(&mut m);
    m.extend_from_slice(&0u32.to_le_bytes());
    m.extend_from_slice(&0u32.to_le_bytes());
    m.extend_from_slice(&0u32.to_le_bytes());
    m.extend_from_slice(&(MENUEX_RESINFO_POPUP | MENUEX_RESINFO_END).to_le_bytes());
    push_utf16_nul(&mut m, "&Tools");
    align4(&mut m);
    m.extend_from_slice(&123u32.to_le_bytes());

    align4(&mut m);
    m.extend_from_slice(&MFT_SEPARATOR.to_le_bytes());
    m.extend_from_slice(&0u32.to_le_bytes());
    m.extend_from_slice(&0u32.to_le_bytes());
    m.extend_from_slice(&0u16.to_le_bytes());
    push_utf16_nul(&mut m, "");

    align4(&mut m);
    m.extend_from_slice(&0u32.to_le_bytes());
    m.extend_from_slice(&0u32.to_le_bytes());
    m.extend_from_slice(&700u32.to_le_bytes());
    m.extend_from_slice(&MENUEX_RESINFO_END.to_le_bytes());
    push_utf16_nul(&mut m, "&Options");

    m
}

struct RsrcBuilder {
    buf: Vec<u8>,
}

impl RsrcBuilder {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    fn alloc_zeroed(&mut self, len: usize) -> usize {
        let off = self.buf.len();
        self.buf.resize(off + len, 0);
        off
    }

    fn align4(&mut self) {
        align4(&mut self.buf);
    }

    fn write_dir_header(&mut self, off: usize, num_named: u16, num_id: u16) {
        write_u16(&mut self.buf, off + 12, num_named);
        write_u16(&mut self.buf, off + 14, num_id);
    }

    fn write_dir_entry(&mut self, off: usize, name_or_id: u32, data_or_dir: u32) {
        write_u32(&mut self.buf, off, name_or_id);
        write_u32(&mut self.buf, off + 4, data_or_dir);
    }

    fn push_payload(&mut self, bytes: &[u8]) -> (usize, u32) {
        self.align4();
        let off = self.buf.len();
        self.buf.extend_from_slice(bytes);
        (off, bytes.len() as u32)
    }

    fn push_data_entry(&mut self, data_rva: u32, size: u32, code_page: u32) -> u32 {
        self.align4();
        let off = self.buf.len();
        self.buf.extend_from_slice(&data_rva.to_le_bytes());
        self.buf.extend_from_slice(&size.to_le_bytes());
        self.buf.extend_from_slice(&code_page.to_le_bytes());
        self.buf.extend_from_slice(&0u32.to_le_bytes());
        off as u32
    }

    fn push_dir_string(&mut self, s: &str) -> u32 {
        self.align4();
        let off = self.buf.len();
        let units: Vec<u16> = s.encode_utf16().collect();
        self.buf
            .extend_from_slice(&(units.len() as u16).to_le_bytes());
        for u in units {
            self.buf.extend_from_slice(&u.to_le_bytes());
        }
        IMAGE_RESOURCE_NAME_IS_STRING | (off as u32)
    }
}

fn build_pe64_with_rsrc(rsrc_va: u32, rsrc_bytes: &[u8]) -> Vec<u8> {
    let raw_len = rsrc_bytes.len().max(0x200).div_ceil(0x200) * 0x200;
    let size_of_image = rsrc_va + (raw_len.div_ceil(0x1000) * 0x1000) as u32;
    let mut pe = vec![0u8; 0x400 + raw_len];

    write_u16(&mut pe, 0, IMAGE_DOS_SIGNATURE);
    write_u32(&mut pe, 0x3C, 0x80);
    write_u32(&mut pe, 0x80, IMAGE_NT_SIGNATURE);

    let coff = 0x84usize;
    write_u16(&mut pe, coff, IMAGE_FILE_MACHINE_AMD64);
    write_u16(&mut pe, coff + 2, 1);
    write_u16(&mut pe, coff + 16, 240);
    write_u16(&mut pe, coff + 18, 0x0022);

    let opt = coff + 20;
    write_u16(&mut pe, opt, IMAGE_NT_OPTIONAL_HDR64_MAGIC);
    write_u64(&mut pe, opt + 24, 0x1_4000_0000);
    write_u32(&mut pe, opt + 32, 0x1000);
    write_u32(&mut pe, opt + 36, 0x200);
    write_u32(&mut pe, opt + 56, size_of_image);
    write_u32(&mut pe, opt + 60, 0x400);
    write_u32(&mut pe, opt + 108, 16);

    let dd_rsrc = opt + 112 + IMAGE_DIRECTORY_ENTRY_RESOURCE * 8;
    write_u32(&mut pe, dd_rsrc, rsrc_va);
    write_u32(&mut pe, dd_rsrc + 4, rsrc_bytes.len() as u32);

    let sec = opt + 240;
    pe[sec..sec + 5].copy_from_slice(b".rsrc");
    write_u32(&mut pe, sec + 8, rsrc_bytes.len() as u32);
    write_u32(&mut pe, sec + 12, rsrc_va);
    write_u32(&mut pe, sec + 16, raw_len as u32);
    write_u32(&mut pe, sec + 20, 0x400);
    write_u32(&mut pe, sec + 36, 0x4000_0040);

    pe[0x400..0x400 + rsrc_bytes.len()].copy_from_slice(rsrc_bytes);
    pe
}

fn build_multi_type_rsrc(rsrc_va: u32) -> Vec<u8> {
    let mut b = RsrcBuilder::new();
    // 6 types: RT_ICON(3), RT_MENU(4), RT_DIALOG(5), RT_STRING(6), RT_GROUP_ICON(14), RT_VERSION(16)
    let root = b.alloc_zeroed(16 + 6 * 8);
    let icon_names = b.alloc_zeroed(16 + 2 * 8);
    let icon1_langs = b.alloc_zeroed(24);
    let icon2_langs = b.alloc_zeroed(24);
    let menu_names = b.alloc_zeroed(16 + 2 * 8);
    let menu1_langs = b.alloc_zeroed(24);
    let menu2_langs = b.alloc_zeroed(24);
    let dlg_names = b.alloc_zeroed(16 + 2 * 8);
    let dlg1_langs = b.alloc_zeroed(24);
    let dlg2_langs = b.alloc_zeroed(24);
    let str_names = b.alloc_zeroed(24);
    let str1_langs = b.alloc_zeroed(24);
    let grp_names = b.alloc_zeroed(24);
    let grp1_langs = b.alloc_zeroed(24);
    let ver_names = b.alloc_zeroed(24);
    let ver1_langs = b.alloc_zeroed(24);

    let main_icon_str = b.push_dir_string("MAINICON");

    let (ico1_off, ico1_len) = b.push_payload(&build_dib_icon_sample(16, 32, 32));
    let (ico2_off, ico2_len) = b.push_payload(&build_png_icon_sample(256, 256, 8, 6));
    let (menu1_off, menu1_len) = b.push_payload(&build_std_menu_sample());
    let (menu2_off, menu2_len) = b.push_payload(&build_ex_menu_sample());
    let (dlg1_off, dlg1_len) = b.push_payload(&build_std_dialog_sample());
    let (dlg2_off, dlg2_len) = b.push_payload(&build_ex_dialog_sample());
    let (str_off, str_len) = b.push_payload(&build_string_block_sample(&[
        "Ready",
        "Connecting...",
        "Disconnected",
    ]));
    let (grp_off, grp_len) = b.push_payload(&build_group_icon_sample());
    let (ver_off, ver_len) = b.push_payload(&build_version_sample());

    let de_ico1 = b.push_data_entry(rsrc_va + ico1_off as u32, ico1_len, 0);
    let de_ico2 = b.push_data_entry(rsrc_va + ico2_off as u32, ico2_len, 0);
    let de_menu1 = b.push_data_entry(rsrc_va + menu1_off as u32, menu1_len, 1200);
    let de_menu2 = b.push_data_entry(rsrc_va + menu2_off as u32, menu2_len, 1200);
    let de_dlg1 = b.push_data_entry(rsrc_va + dlg1_off as u32, dlg1_len, 1200);
    let de_dlg2 = b.push_data_entry(rsrc_va + dlg2_off as u32, dlg2_len, 1200);
    let de_str = b.push_data_entry(rsrc_va + str_off as u32, str_len, 1200);
    let de_grp = b.push_data_entry(rsrc_va + grp_off as u32, grp_len, 0);
    let de_ver = b.push_data_entry(rsrc_va + ver_off as u32, ver_len, 1200);

    b.write_dir_header(root, 0, 6);
    b.write_dir_entry(
        root + 16,
        RT_ICON,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | icon_names as u32,
    );
    b.write_dir_entry(
        root + 24,
        RT_MENU,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | menu_names as u32,
    );
    b.write_dir_entry(
        root + 32,
        RT_DIALOG,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | dlg_names as u32,
    );
    b.write_dir_entry(
        root + 40,
        RT_STRING,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | str_names as u32,
    );
    b.write_dir_entry(
        root + 48,
        RT_GROUP_ICON,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | grp_names as u32,
    );
    b.write_dir_entry(
        root + 56,
        RT_VERSION,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | ver_names as u32,
    );

    b.write_dir_header(icon_names, 0, 2);
    b.write_dir_entry(
        icon_names + 16,
        1,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | icon1_langs as u32,
    );
    b.write_dir_entry(
        icon_names + 24,
        2,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | icon2_langs as u32,
    );
    b.write_dir_header(icon1_langs, 0, 1);
    b.write_dir_entry(icon1_langs + 16, u32::from(LANG_EN_US), de_ico1);
    b.write_dir_header(icon2_langs, 0, 1);
    b.write_dir_entry(icon2_langs + 16, u32::from(LANG_EN_US), de_ico2);

    b.write_dir_header(menu_names, 0, 2);
    b.write_dir_entry(
        menu_names + 16,
        1,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | menu1_langs as u32,
    );
    b.write_dir_entry(
        menu_names + 24,
        2,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | menu2_langs as u32,
    );
    b.write_dir_header(menu1_langs, 0, 1);
    b.write_dir_entry(menu1_langs + 16, u32::from(LANG_EN_US), de_menu1);
    b.write_dir_header(menu2_langs, 0, 1);
    b.write_dir_entry(menu2_langs + 16, u32::from(LANG_EN_US), de_menu2);

    b.write_dir_header(dlg_names, 0, 2);
    b.write_dir_entry(
        dlg_names + 16,
        10,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | dlg1_langs as u32,
    );
    b.write_dir_entry(
        dlg_names + 24,
        20,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | dlg2_langs as u32,
    );
    b.write_dir_header(dlg1_langs, 0, 1);
    b.write_dir_entry(dlg1_langs + 16, u32::from(LANG_EN_US), de_dlg1);
    b.write_dir_header(dlg2_langs, 0, 1);
    b.write_dir_entry(dlg2_langs + 16, u32::from(LANG_EN_US), de_dlg2);

    b.write_dir_header(str_names, 0, 1);
    b.write_dir_entry(
        str_names + 16,
        1,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | str1_langs as u32,
    );
    b.write_dir_header(str1_langs, 0, 1);
    b.write_dir_entry(str1_langs + 16, u32::from(LANG_EN_US), de_str);

    b.write_dir_header(grp_names, 1, 0);
    b.write_dir_entry(
        grp_names + 16,
        main_icon_str,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | grp1_langs as u32,
    );
    b.write_dir_header(grp1_langs, 0, 1);
    b.write_dir_entry(grp1_langs + 16, u32::from(LANG_EN_US), de_grp);

    b.write_dir_header(ver_names, 0, 1);
    b.write_dir_entry(
        ver_names + 16,
        1,
        IMAGE_RESOURCE_DATA_IS_DIRECTORY | ver1_langs as u32,
    );
    b.write_dir_header(ver1_langs, 0, 1);
    b.write_dir_entry(ver1_langs + 16, u32::from(LANG_EN_US), de_ver);

    b.buf
}

#[test]
fn entry377_pe64_end_to_end_all_classic_resource_types() {
    let rsrc_va = 0x2000u32;
    let rsrc = build_multi_type_rsrc(rsrc_va);
    let pe_bytes = build_pe64_with_rsrc(rsrc_va, &rsrc);
    let pe = Pe64Image::parse(&pe_bytes).expect("PE64 parses");
    let dir = resource_directory(&pe).expect(".rsrc directory present");
    let mapped = pe.map_image_buffer(&pe_bytes, None).expect("map PE64");

    assert_eq!(list_resource_types_in_pe(&pe_bytes, &pe).unwrap().len(), 6);
    assert_eq!(list_resources_in_pe(&pe_bytes, &pe).unwrap().len(), 9);
    assert_eq!(
        list_resource_types(&mapped, dir.virtual_address, dir.size)
            .unwrap()
            .len(),
        6
    );
    assert_eq!(
        list_resources_of_type_in_pe(&pe_bytes, &pe, RT_DIALOG)
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        list_resources_of_type(&mapped, dir.virtual_address, dir.size, RT_ICON)
            .unwrap()
            .len(),
        2
    );

    // RT_DIALOG standard and extended
    let (_, dlg1_bytes) = find_resource_data_in_pe(&pe_bytes, &pe, RT_DIALOG, 10u32, 0)
        .unwrap()
        .unwrap();
    let dlg1 = parse_dialog_template(dlg1_bytes).unwrap();
    assert!(!dlg1.is_extended);
    assert_eq!(dlg1.title, "Session Config");
    assert_eq!(dlg1.items.len(), 3);
    assert_eq!(dlg1.items[0].creation_data, vec![0xAB]);
    assert_eq!(
        dlg1.items[1].window_class.standard_control_class(),
        Some("ComboBox")
    );
    assert_eq!(
        dlg1.items[2].window_class,
        DialogOrOrd::Name("CustomBtn".to_owned())
    );

    let (_, dlg2_bytes) =
        find_resource_data(&mapped, dir.virtual_address, dir.size, RT_DIALOG, 20u32, 0)
            .unwrap()
            .unwrap();
    let dlg2 = parse_dialog_template(dlg2_bytes).unwrap();
    assert!(dlg2.is_extended);
    assert_eq!(dlg2.menu, DialogOrOrd::Ordinal(200));
    assert_eq!(dlg2.items.len(), 2);
    assert_eq!(dlg2.items[0].id, 50001);
    assert_eq!(dlg2.items[0].creation_data, vec![1, 2, 3, 4, 5]);
    assert_eq!(dlg2.items[1].title, DialogOrOrd::Name("Find".to_owned()));

    // RT_STRING block 1
    assert_eq!(
        extract_string_resource_in_pe(&pe_bytes, &pe, 0, 0).unwrap(),
        Some("Ready".to_owned())
    );
    assert_eq!(
        extract_string_resource(&mapped, dir.virtual_address, dir.size, 2, 0).unwrap(),
        Some("Disconnected".to_owned())
    );
    assert_eq!(
        extract_string_resource_in_pe(&pe_bytes, &pe, 3, 0).unwrap(),
        None
    );

    // RT_VERSION full (both modes)
    let ver_raw = extract_version_info_full_in_pe(&pe_bytes, &pe)
        .unwrap()
        .unwrap();
    let ver_mapped = extract_version_info_full(&mapped, dir.virtual_address, dir.size)
        .unwrap()
        .unwrap();
    assert_eq!(ver_raw, ver_mapped);
    assert_eq!(ver_raw.fixed_info.unwrap().file_version(), (0, 81, 0, 0));
    assert_eq!(ver_raw.get_string("CompanyName"), Some("Classic Tools"));
    assert_eq!(ver_raw.get_string("ProductName"), Some("Terminal Suite"));
    assert_eq!(
        ver_raw.string_table("040c04b0").unwrap().get("ProductName"),
        Some("Suite Terminal")
    );
    assert_eq!(
        ver_raw.translations,
        vec![(0x0409, 0x04B0), (0x040C, 0x04B0)]
    );

    // RT_GROUP_ICON + RT_ICON (DIB & PNG)
    let (_, grp_bytes) = find_resource_data_in_pe(&pe_bytes, &pe, RT_GROUP_ICON, "mainicon", 0)
        .unwrap()
        .unwrap();
    let grp = parse_group_icon(grp_bytes).unwrap();
    assert_eq!(grp.entries.len(), 2);
    let (_, ico1_bytes) = find_resource_data_in_pe(
        &pe_bytes,
        &pe,
        RT_ICON,
        u32::from(grp.entries[0].icon_id),
        0,
    )
    .unwrap()
    .unwrap();
    let ico1 = parse_icon_image_info(ico1_bytes).unwrap();
    assert_eq!(ico1.format, IconImageFormat::Dib);
    assert_eq!((ico1.width, ico1.height, ico1.bit_count), (16, 16, 32));
    let (_, ico2_bytes) = find_resource_data_in_pe(
        &pe_bytes,
        &pe,
        RT_ICON,
        u32::from(grp.entries[1].icon_id),
        0,
    )
    .unwrap()
    .unwrap();
    let ico2 = parse_icon_image_info(ico2_bytes).unwrap();
    assert_eq!(ico2.format, IconImageFormat::Png);
    assert_eq!((ico2.width, ico2.height, ico2.bit_count), (256, 256, 32));

    // RT_MENU standard and MENUEX
    let (_, menu1_bytes) = find_resource_data_in_pe(&pe_bytes, &pe, RT_MENU, 1u32, 0)
        .unwrap()
        .unwrap();
    let menu1 = parse_menu_template(menu1_bytes).unwrap();
    assert_eq!(menu1.version, 0);
    assert_eq!(menu1.items[0].children[0].text, "&Recent");
    assert_eq!(menu1.items[0].children[0].children[0].id, 501);
    assert!(menu1.items[0].children[1].is_separator);
    assert_eq!(menu1.items[1].children[0].id, 600);

    let (_, menu2_bytes) = find_resource_data_in_pe(&pe_bytes, &pe, RT_MENU, 2u32, 0)
        .unwrap()
        .unwrap();
    let menu2 = parse_menu_template(menu2_bytes).unwrap();
    assert_eq!(menu2.version, 1);
    assert_eq!(menu2.items[0].help_id, 123);
    assert!(menu2.items[0].children[0].is_separator);
    assert_eq!(menu2.items[0].children[1].id, 700);
}

#[test]
fn entry377_targeted_malformed_and_overflow_edge_cases() {
    // 1. DLGTEMPLATEEX with invalid dlgVer and excessive item count
    let mut bad_ex = build_ex_dialog_sample();
    write_u16(&mut bad_ex, 0, 2);
    assert!(parse_dialog_template(&bad_ex).is_err());

    let mut huge_dlg = vec![0u8; 32];
    write_u16(&mut huge_dlg, 8, (MAX_DIALOG_ITEMS + 1) as u16);
    assert!(parse_dialog_template(&huge_dlg).is_err());

    // 2. Misaligned / truncated DLGITEMTEMPLATE creation data
    let mut trunc_dlg = build_std_dialog_sample();
    trunc_dlg.truncate(trunc_dlg.len() - 4);
    assert!(parse_dialog_template(&trunc_dlg).is_err());

    // 3. RT_STRING overflow / block_id == 0 / lone surrogate
    assert_eq!(string_table_location(0), (1, 0));
    assert_eq!(string_table_location(65535), (4096, 15));
    let mut bad_str = vec![0u8; 64];
    write_u16(&mut bad_str, 0, u16::MAX);
    assert!(parse_string_table_block(1, &bad_str).is_err());
    assert!(parse_string_table_block(0, &[0u8; 32]).is_err());
    let mut bad_surrogate = vec![0u8; 34];
    write_u16(&mut bad_surrogate, 0, 1);
    write_u16(&mut bad_surrogate, 2, 0xD800);
    assert!(parse_string_table_block(1, &bad_surrogate).is_err());

    // 4. RT_VERSION wType==1 overflow, bad Translation length, too many nodes
    let mut ver_ovf = build_version_node("VS_VERSION_INFO", 1, &[], &[]);
    write_u16(&mut ver_ovf, 2, u16::MAX);
    assert!(parse_version_info(&ver_ovf).is_err());

    let bad_var = build_version_node("Translation", 0, &[1, 2, 3], &[]);
    let bad_vfi = build_version_node("VarFileInfo", 1, &[], &[bad_var]);
    let bad_ver = build_version_node("VS_VERSION_INFO", 0, &[], &[bad_vfi]);
    assert!(parse_version_info(&bad_ver).is_err());

    let mut many_entries = Vec::new();
    for i in 0..=MAX_VERSION_NODES {
        many_entries.push(build_version_node(
            &format!("K{i}"),
            1,
            &utf16_nul_bytes("v"),
            &[],
        ));
    }
    let big_tbl = build_version_node("040904B0", 1, &[], &many_entries);
    let big_sfi = build_version_node("StringFileInfo", 1, &[], &[big_tbl]);
    let big_ver = build_version_node("VS_VERSION_INFO", 0, &[], &[big_sfi]);
    // wLength wrapped u16 if > 65535; either way must return Err without panic
    assert!(parse_version_info(&big_ver).is_err());

    // 5. RT_ICON / RT_GROUP_ICON edge cases (including i32::MIN biHeight)
    let mut bad_grp = vec![0u8; 6];
    write_u16(&mut bad_grp, 2, ICON_TYPE_ICON);
    write_u16(&mut bad_grp, 4, (MAX_GROUP_ICON_ENTRIES + 1) as u16);
    assert!(parse_group_icon(&bad_grp).is_err());

    let min_height_dib = build_dib_icon_sample(16, i32::MIN, 32);
    let parsed_min = parse_icon_image_info(&min_height_dib).unwrap();
    assert_eq!(parsed_min.height, (i32::MIN.unsigned_abs()) / 2);

    let bad_png = build_png_icon_sample(0, 16, 8, 6);
    assert!(parse_icon_image_info(&bad_png).is_err());

    // 6. RT_MENU unclosed popup, excessive depth, excessive items
    let mut unclosed = Vec::new();
    unclosed.extend_from_slice(&0u16.to_le_bytes());
    unclosed.extend_from_slice(&0u16.to_le_bytes());
    unclosed.extend_from_slice(&MF_POPUP.to_le_bytes());
    push_utf16_nul(&mut unclosed, "Popup");
    assert!(parse_menu_template(&unclosed).is_err());

    let mut deep = vec![0u8; 4];
    for i in 0..=MAX_MENU_DEPTH {
        deep.extend_from_slice(&MF_POPUP.to_le_bytes());
        push_utf16_nul(&mut deep, &format!("P{i}"));
    }
    assert!(parse_menu_template(&deep).is_err());

    let mut many_menu = vec![0u8; 4];
    for i in 0..=MAX_MENU_ITEMS {
        let flags = if i == MAX_MENU_ITEMS { MF_END } else { 0 };
        many_menu.extend_from_slice(&flags.to_le_bytes());
        many_menu.extend_from_slice(&1u16.to_le_bytes());
        push_utf16_nul(&mut many_menu, "X");
    }
    assert!(parse_menu_template(&many_menu).is_err());
}

#[test]
fn entry377_deterministic_4000_adversarial_fuzz_cases() {
    let mut rng = SplitMix64::new(0xE377_CAFE_BABE_2026);
    let mut total_cases = 0usize;

    let base_rsrc = build_multi_type_rsrc(0);
    let base_dlg_std = build_std_dialog_sample();
    let base_dlg_ex = build_ex_dialog_sample();
    let base_str = build_string_block_sample(&["A", "B", "Unicode \u{00E9}", ""]);
    let base_ver = build_version_sample();
    let base_grp = build_group_icon_sample();
    let base_png = build_png_icon_sample(64, 64, 8, 6);
    let base_dib = build_dib_icon_sample(32, 64, 32);
    let base_menu_std = build_std_menu_sample();
    let base_menu_ex = build_ex_menu_sample();

    // 1) 800 .rsrc directory traversal / cycle / depth / bogus RVA cases
    for i in 0..800 {
        let mut buf = if i % 2 == 0 {
            base_rsrc.clone()
        } else {
            let len = rng.next_usize(384);
            let mut v = vec![0u8; len];
            rng.fill_bytes(&mut v);
            v
        };
        match i % 5 {
            0 if buf.len() >= 24 => {
                // Inject root self-loop cycle
                write_u32(&mut buf, 20, IMAGE_RESOURCE_DATA_IS_DIRECTORY);
            }
            1 => {
                // Random byte mutations
                let muts = 1 + rng.next_usize(12);
                for _ in 0..muts {
                    if !buf.is_empty() {
                        let idx = rng.next_usize(buf.len());
                        buf[idx] ^= (1 + rng.next_usize(255)) as u8;
                    }
                }
            }
            2 if buf.len() > 8 => {
                // Random truncation
                let new_len = rng.next_usize(buf.len());
                buf.truncate(new_len);
            }
            3 if buf.len() >= 24 => {
                // Bogus entry counts
                write_u16(&mut buf, 12, rng.next_u16());
                write_u16(&mut buf, 14, rng.next_u16());
            }
            _ => {}
        }
        let rsrc_rva = if i % 11 == 0 { u32::MAX } else { 0 };
        let rsrc_size = if i % 13 == 0 {
            u32::MAX
        } else {
            buf.len() as u32
        };
        let _ = list_resource_types(&buf, rsrc_rva, rsrc_size);
        let _ = list_resources(&buf, rsrc_rva, rsrc_size);
        let _ = list_resources_of_type(&buf, rsrc_rva, rsrc_size, RT_DIALOG);
        let _ = find_resource_data(
            &buf,
            rsrc_rva,
            rsrc_size,
            ResourceId::Id(RT_STRING),
            ResourceId::Id(1),
            0,
        );
        let _ = extract_string_resource(&buf, rsrc_rva, rsrc_size, (i % 64) as u16, 0);
        let _ = extract_version_info_full(&buf, rsrc_rva, rsrc_size);
        total_cases += 1;
    }

    // 2) 900 RT_DIALOG fuzz cases (standard + extended + random + mutated)
    for i in 0..900 {
        let mut buf = match i % 3 {
            0 => base_dlg_std.clone(),
            1 => base_dlg_ex.clone(),
            _ => {
                let len = rng.next_usize(256);
                let mut v = vec![0u8; len];
                rng.fill_bytes(&mut v);
                v
            }
        };
        if !buf.is_empty() {
            let muts = 1 + rng.next_usize(10);
            for _ in 0..muts {
                let idx = rng.next_usize(buf.len());
                buf[idx] ^= (1 + rng.next_usize(255)) as u8;
            }
            if i % 4 == 0 {
                let new_len = rng.next_usize(buf.len());
                buf.truncate(new_len);
            }
            if i % 7 == 0 && buf.len() >= 18 {
                write_u16(&mut buf, 2, DLGTEMPLATEEX_SIGNATURE);
            }
        }
        let _ = parse_dialog_template(&buf);
        total_cases += 1;
    }

    // 3) 600 RT_STRING fuzz cases
    for i in 0..600 {
        let mut buf = if i % 2 == 0 {
            base_str.clone()
        } else {
            let len = rng.next_usize(192);
            let mut v = vec![0u8; len];
            rng.fill_bytes(&mut v);
            v
        };
        if !buf.is_empty() {
            let muts = 1 + rng.next_usize(8);
            for _ in 0..muts {
                let idx = rng.next_usize(buf.len());
                buf[idx] = rng.next_u64() as u8;
            }
            if i % 3 == 0 {
                let new_len = rng.next_usize(buf.len());
                buf.truncate(new_len);
            }
        }
        let block_id = if i % 17 == 0 { 0 } else { (i % 64) as u32 };
        let _ = parse_string_table_block(block_id, &buf);
        let _ = parse_string_table_entry(&buf, i % 18);
        let _ = string_table_location(rng.next_u16());
        total_cases += 1;
    }

    // 4) 700 RT_VERSION fuzz cases
    for i in 0..700 {
        let mut buf = if i % 2 == 0 {
            base_ver.clone()
        } else {
            let len = rng.next_usize(384);
            let mut v = vec![0u8; len];
            rng.fill_bytes(&mut v);
            v
        };
        if !buf.is_empty() {
            let muts = 1 + rng.next_usize(10);
            for _ in 0..muts {
                let idx = rng.next_usize(buf.len());
                buf[idx] ^= (1 + rng.next_usize(255)) as u8;
            }
            if i % 4 == 0 {
                let new_len = rng.next_usize(buf.len());
                buf.truncate(new_len);
            }
            if i % 9 == 0 && buf.len() >= 6 {
                // Zero-length or bogus wLength / wValueLength
                write_u16(&mut buf, 0, rng.next_u16());
                write_u16(&mut buf, 2, rng.next_u16());
            }
        }
        let _ = parse_version_info(&buf);
        let _ = parse_vs_fixed_file_info(&buf);
        total_cases += 1;
    }

    // 5) 500 RT_ICON / RT_GROUP_ICON fuzz cases
    for i in 0..500 {
        let mut buf = match i % 4 {
            0 => base_grp.clone(),
            1 => base_png.clone(),
            2 => base_dib.clone(),
            _ => {
                let len = rng.next_usize(160);
                let mut v = vec![0u8; len];
                rng.fill_bytes(&mut v);
                v
            }
        };
        if !buf.is_empty() {
            let muts = 1 + rng.next_usize(6);
            for _ in 0..muts {
                let idx = rng.next_usize(buf.len());
                buf[idx] ^= (1 + rng.next_usize(255)) as u8;
            }
            if i % 5 == 0 {
                let new_len = rng.next_usize(buf.len());
                buf.truncate(new_len);
            }
        }
        let _ = parse_group_icon(&buf);
        let _ = parse_icon_image_info(&buf);
        total_cases += 1;
    }

    // 6) 500 RT_MENU fuzz cases
    for i in 0..500 {
        let mut buf = match i % 3 {
            0 => base_menu_std.clone(),
            1 => base_menu_ex.clone(),
            _ => {
                let len = rng.next_usize(256);
                let mut v = vec![0u8; len];
                rng.fill_bytes(&mut v);
                v
            }
        };
        if !buf.is_empty() {
            let muts = 1 + rng.next_usize(10);
            for _ in 0..muts {
                let idx = rng.next_usize(buf.len());
                buf[idx] ^= (1 + rng.next_usize(255)) as u8;
            }
            if i % 4 == 0 {
                let new_len = rng.next_usize(buf.len());
                buf.truncate(new_len);
            }
        }
        let _ = parse_menu_template(&buf);
        total_cases += 1;
    }

    assert_eq!(total_cases, 4000);
    // Keep unused helper warning away when checking arbitrary next_u32 usage.
    let _ = rng.next_u32();
}
