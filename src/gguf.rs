use std::collections::HashMap;
use std::path::{Path, PathBuf};

use crate::quant::GgmlType;

// ============================================================================
// Cross-Platform Zero-Dependency Read-Only Memory Mapping (Windows + Linux)
// ============================================================================
#[cfg(windows)]
mod os_mmap {
    use std::ffi::OsStr;
    use std::os::windows::ffi::OsStrExt;
    use std::path::Path;
    use std::ptr;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileW(
            lpFileName: *const u16,
            dwDesiredAccess: u32,
            dwShareMode: u32,
            lpSecurityAttributes: *mut core::ffi::c_void,
            dwCreationDisposition: u32,
            dwFlagsAndAttributes: u32,
            hTemplateFile: *mut core::ffi::c_void,
        ) -> *mut core::ffi::c_void;
        fn GetFileSizeEx(hFile: *mut core::ffi::c_void, lpFileSize: *mut i64) -> i32;
        fn CreateFileMappingW(
            hFile: *mut core::ffi::c_void,
            lpFileMappingAttributes: *mut core::ffi::c_void,
            flProtect: u32,
            dwMaximumSizeHigh: u32,
            dwMaximumSizeLow: u32,
            lpName: *const u16,
        ) -> *mut core::ffi::c_void;
        fn MapViewOfFile(
            hFileMappingObject: *mut core::ffi::c_void,
            dwDesiredAccess: u32,
            dwFileOffsetHigh: u32,
            dwFileOffsetLow: u32,
            dwNumberOfBytesToMap: usize,
        ) -> *mut u8;
        fn UnmapViewOfFile(lpBaseAddress: *const u8) -> i32;
        fn CloseHandle(hObject: *mut core::ffi::c_void) -> i32;
    }

    const GENERIC_READ: u32 = 0x8000_0000;
    const FILE_SHARE_READ: u32 = 0x0000_0001;
    const OPEN_EXISTING: u32 = 3;
    const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x0004;
    const INVALID_HANDLE_VALUE: *mut core::ffi::c_void = -1isize as *mut core::ffi::c_void;

    pub struct MmapFile {
        file_handle: *mut core::ffi::c_void,
        map_handle: *mut core::ffi::c_void,
        ptr: *const u8,
        len: usize,
    }

    unsafe impl Send for MmapFile {}
    unsafe impl Sync for MmapFile {}

    impl MmapFile {
        pub fn open(path: &Path) -> Result<Self, String> {
            let wide: Vec<u16> = OsStr::new(path)
                .encode_wide()
                .chain(std::iter::once(0))
                .collect();
            unsafe {
                let file_handle = CreateFileW(
                    wide.as_ptr(),
                    GENERIC_READ,
                    FILE_SHARE_READ,
                    ptr::null_mut(),
                    OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL,
                    ptr::null_mut(),
                );
                if file_handle == INVALID_HANDLE_VALUE || file_handle.is_null() {
                    return Err(format!("CreateFileW failed for {:?}", path));
                }
                let mut fsize: i64 = 0;
                if GetFileSizeEx(file_handle, &mut fsize) == 0 || fsize <= 0 {
                    CloseHandle(file_handle);
                    return Err(format!("GetFileSizeEx failed or empty file: {:?}", path));
                }
                let map_handle = CreateFileMappingW(
                    file_handle,
                    ptr::null_mut(),
                    PAGE_READONLY,
                    0,
                    0,
                    ptr::null(),
                );
                if map_handle.is_null() {
                    CloseHandle(file_handle);
                    return Err(format!("CreateFileMappingW failed for {:?}", path));
                }
                let ptr = MapViewOfFile(map_handle, FILE_MAP_READ, 0, 0, 0);
                if ptr.is_null() {
                    CloseHandle(map_handle);
                    CloseHandle(file_handle);
                    return Err(format!("MapViewOfFile failed for {:?}", path));
                }
                Ok(Self {
                    file_handle,
                    map_handle,
                    ptr,
                    len: fsize as usize,
                })
            }
        }

        #[inline]
        pub fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.len
        }
    }

    impl Drop for MmapFile {
        fn drop(&mut self) {
            unsafe {
                if !self.ptr.is_null() {
                    UnmapViewOfFile(self.ptr);
                }
                if !self.map_handle.is_null() {
                    CloseHandle(self.map_handle);
                }
                if !self.file_handle.is_null() && self.file_handle != INVALID_HANDLE_VALUE {
                    CloseHandle(self.file_handle);
                }
            }
        }
    }
}

#[cfg(unix)]
mod os_mmap {
    use std::ffi::c_void;
    use std::fs::File;
    use std::os::unix::io::AsRawFd;
    use std::path::Path;
    use std::ptr;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> i32;
    }

    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    pub struct MmapFile {
        _file: File,
        ptr: *const u8,
        len: usize,
    }

    unsafe impl Send for MmapFile {}
    unsafe impl Sync for MmapFile {}

    impl MmapFile {
        pub fn open(path: &Path) -> Result<Self, String> {
            let file = File::open(path).map_err(|e| format!("open failed for {:?}: {e}", path))?;
            let meta = file.metadata().map_err(|e| format!("metadata failed for {:?}: {e}", path))?;
            let len = meta.len() as usize;
            if len == 0 {
                return Err(format!("Empty file: {:?}", path));
            }
            let ptr = unsafe { mmap(ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
            if ptr == MAP_FAILED || ptr.is_null() {
                return Err(format!("mmap failed for {:?} ({len} bytes)", path));
            }
            Ok(Self {
                _file: file,
                ptr: ptr as *const u8,
                len,
            })
        }

        #[inline]
        pub fn as_slice(&self) -> &[u8] {
            unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.len
        }
    }

    impl Drop for MmapFile {
        fn drop(&mut self) {
            unsafe {
                if !self.ptr.is_null() {
                    munmap(self.ptr as *mut c_void, self.len);
                }
            }
        }
    }
}

pub use os_mmap::MmapFile;

#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrU32(Vec<u32>),
    ArrI32(Vec<i32>),
    ArrU64(Vec<u64>),
    ArrBool(Vec<bool>),
    ArrF32(Vec<f32>),
    ArrStr(Vec<String>),
    ArrOther(usize),
}

impl GgufValue {
    pub fn as_u32(&self) -> Option<u32> {
        match *self {
            GgufValue::U32(v) => Some(v),
            GgufValue::I32(v) if v >= 0 => Some(v as u32),
            GgufValue::U64(v) => Some(v as u32),
            GgufValue::I64(v) if v >= 0 => Some(v as u32),
            GgufValue::U16(v) => Some(v as u32),
            GgufValue::U8(v) => Some(v as u32),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        match *self {
            GgufValue::U64(v) => Some(v as usize),
            GgufValue::U32(v) => Some(v as usize),
            GgufValue::I32(v) if v >= 0 => Some(v as usize),
            GgufValue::I64(v) if v >= 0 => Some(v as usize),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            GgufValue::F32(v) => Some(v),
            GgufValue::F64(v) => Some(v as f32),
            GgufValue::U32(v) => Some(v as f32),
            GgufValue::I32(v) => Some(v as f32),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            GgufValue::Bool(b) => Some(b),
            GgufValue::U32(v) => Some(v != 0),
            GgufValue::U8(v) => Some(v != 0),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,       // dims[0] = ne0 (innermost / K), dims[1] = ne1 (rows / N), dims[2] = experts
    pub ggml_type: GgmlType,
    pub rel_offset: u64,      // offset from tensor_data_offset
    pub file_offset: u64,     // absolute byte offset in file
    pub nbytes: usize,
}

pub struct GgufFile {
    pub path: PathBuf,
    pub mmap: MmapFile,
    pub version: u32,
    pub alignment: usize,
    pub tensor_data_offset: u64,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub tensor_list: Vec<String>,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(n).ok_or_else(|| {
            format!("GGUF integer overflow at {} (need {})", self.pos, n)
        })?;
        if end > self.data.len() {
            return Err(format!("GGUF unexpected EOF at {} (need {})", self.pos, n));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
    fn check_array_count(&self, count_u64: u64, min_elem_bytes: usize, key: &str) -> Result<(usize, usize), String> {
        let count = usize::try_from(count_u64)
            .map_err(|_| format!("Corrupted GGUF array '{key}': count {count_u64} overflows usize"))?;
        let min_bytes = count
            .checked_mul(min_elem_bytes)
            .ok_or_else(|| format!("Corrupted GGUF array '{key}': byte size overflow (count={count})"))?;
        let rem = self.data.len().saturating_sub(self.pos);
        if min_bytes > rem {
            return Err(format!(
                "Truncated or corrupted GGUF array '{key}': claims {count} elements ({min_bytes} bytes) but only {rem} bytes remain"
            ));
        }
        Ok((count, min_bytes))
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }
    fn i8(&mut self) -> Result<i8, String> {
        Ok(self.u8()? as i8)
    }
    fn u16(&mut self) -> Result<u16, String> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn i16(&mut self) -> Result<i16, String> {
        Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn i64(&mut self) -> Result<i64, String> {
        Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, String> {
        let len_u64 = self.u64()?;
        let len = usize::try_from(len_u64)
            .map_err(|_| format!("Corrupted GGUF string length: {len_u64}"))?;
        let b = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(b).into_owned())
    }
    fn value(&mut self, vtype: u32, key: &str) -> Result<GgufValue, String> {
        match vtype {
            0 => Ok(GgufValue::U8(self.u8()?)),
            1 => Ok(GgufValue::I8(self.i8()?)),
            2 => Ok(GgufValue::U16(self.u16()?)),
            3 => Ok(GgufValue::I16(self.i16()?)),
            4 => Ok(GgufValue::U32(self.u32()?)),
            5 => Ok(GgufValue::I32(self.i32()?)),
            6 => Ok(GgufValue::F32(self.f32()?)),
            7 => Ok(GgufValue::Bool(self.u8()? != 0)),
            8 => Ok(GgufValue::Str(self.string()?)),
            10 => Ok(GgufValue::U64(self.u64()?)),
            11 => Ok(GgufValue::I64(self.i64()?)),
            12 => Ok(GgufValue::F64(self.f64()?)),
            9 => {
                let etype = self.u32()?;
                let count_u64 = self.u64()?;
                let keep_str = key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges";
                match etype {
                    4 => {
                        let (count, _) = self.check_array_count(count_u64, 4, key)?;
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.u32()?);
                        }
                        Ok(GgufValue::ArrU32(v))
                    }
                    5 => {
                        let (count, _) = self.check_array_count(count_u64, 4, key)?;
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.i32()?);
                        }
                        Ok(GgufValue::ArrI32(v))
                    }
                    6 => {
                        let (count, _) = self.check_array_count(count_u64, 4, key)?;
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.f32()?);
                        }
                        Ok(GgufValue::ArrF32(v))
                    }
                    8 => {
                        let (count, _) = self.check_array_count(count_u64, 8, key)?;
                        if keep_str {
                            let mut v = Vec::with_capacity(count);
                            for _ in 0..count {
                                v.push(self.string()?);
                            }
                            Ok(GgufValue::ArrStr(v))
                        } else {
                            for _ in 0..count {
                                let len_u64 = self.u64()?;
                                let len = usize::try_from(len_u64)
                                    .map_err(|_| format!("Corrupted GGUF string element length: {len_u64}"))?;
                                self.read_bytes(len)?;
                            }
                            Ok(GgufValue::ArrOther(count))
                        }
                    }
                    7 => {
                        let (count, _) = self.check_array_count(count_u64, 1, key)?;
                        let raw = self.read_bytes(count)?;
                        let v: Vec<bool> = raw.iter().map(|&b| b != 0).collect();
                        Ok(GgufValue::ArrBool(v))
                    }
                    0 | 1 => {
                        let (count, _) = self.check_array_count(count_u64, 1, key)?;
                        self.read_bytes(count)?;
                        Ok(GgufValue::ArrOther(count))
                    }
                    2 | 3 => {
                        let (count, bytes) = self.check_array_count(count_u64, 2, key)?;
                        self.read_bytes(bytes)?;
                        Ok(GgufValue::ArrOther(count))
                    }
                    10 => {
                        let (count, _) = self.check_array_count(count_u64, 8, key)?;
                        let mut v = Vec::with_capacity(count);
                        for _ in 0..count {
                            v.push(self.u64()?);
                        }
                        Ok(GgufValue::ArrU64(v))
                    }
                    11 | 12 => {
                        let (count, bytes) = self.check_array_count(count_u64, 8, key)?;
                        self.read_bytes(bytes)?;
                        Ok(GgufValue::ArrOther(count))
                    }
                    _ => Err(format!("Unsupported GGUF array element type {etype} for {key}")),
                }
            }
            _ => Err(format!("Unsupported GGUF value type {vtype} for {key}")),
        }
    }
}

impl GgufFile {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let path_buf = path.as_ref().to_path_buf();
        let mmap = MmapFile::open(&path_buf)?;
        let data = mmap.as_slice();
        let mut cur = Cursor::new(data);

        let magic = cur.read_bytes(4)?;
        if magic != b"GGUF" {
            return Err(format!("Invalid GGUF magic: {:?}", magic));
        }
        let version = cur.u32()?;
        if version != 2 && version != 3 {
            return Err(format!("Unsupported GGUF version: {version}"));
        }
        let tensor_count_u64 = cur.u64()?;
        let kv_count_u64 = cur.u64()?;
        if tensor_count_u64 > 1_000_000 || kv_count_u64 > 1_000_000 {
            return Err(format!(
                "Corrupted GGUF header: unreasonable counts (tensors={tensor_count_u64}, kvs={kv_count_u64})"
            ));
        }
        let tensor_count = tensor_count_u64 as usize;
        let kv_count = kv_count_u64 as usize;

        let mut metadata = HashMap::with_capacity(kv_count.min(4096));
        for _ in 0..kv_count {
            let key = cur.string()?;
            let vtype = cur.u32()?;
            let val = cur.value(vtype, &key)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_usize())
            .unwrap_or(32);
        if alignment == 0 || !alignment.is_power_of_two() || alignment > 65536 {
            return Err(format!("Corrupted GGUF header: invalid general.alignment={alignment}"));
        }

        let mut raw_tensors = Vec::with_capacity(tensor_count.min(4096));
        for _ in 0..tensor_count {
            let name = cur.string()?;
            let n_dims = cur.u32()? as usize;
            if n_dims == 0 || n_dims > 8 {
                return Err(format!("Corrupted GGUF tensor '{name}': invalid n_dims={n_dims}"));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let d = cur.u64()?;
                if d == 0 {
                    return Err(format!("Corrupted GGUF tensor '{name}': zero dimension"));
                }
                dims.push(d);
            }
            let type_id = cur.u32()?;
            let ggml_type = GgmlType::from_u32(type_id)
                .ok_or_else(|| format!("Unsupported GGML type {type_id} for tensor '{name}'"))?;
            let rel_offset = cur.u64()?;
            raw_tensors.push((name, dims, ggml_type, rel_offset));
        }

        let rem = cur.pos % alignment;
        let tensor_data_offset = if rem == 0 {
            cur.pos as u64
        } else {
            (cur.pos + alignment - rem) as u64
        };

        let file_len = mmap.len() as u64;
        if tensor_data_offset > file_len {
            return Err(format!(
                "Truncated GGUF file: tensor_data_offset ({tensor_data_offset}) exceeds file size ({file_len})"
            ));
        }

        let mut tensors = HashMap::with_capacity(tensor_count.min(4096));
        let mut tensor_list = Vec::with_capacity(tensor_count.min(4096));
        for (name, dims, ggml_type, rel_offset) in raw_tensors {
            let ne0 = dims.first().copied().unwrap_or(1) as usize;
            let bsz = ggml_type.block_size();
            if ne0 % bsz != 0 {
                return Err(format!(
                    "Corrupted GGUF tensor '{name}': ne0={ne0} not divisible by {} block size {bsz}",
                    ggml_type.name()
                ));
            }
            let mut n_rows: usize = 1;
            for &d in dims.iter().skip(1) {
                n_rows = n_rows
                    .checked_mul(d as usize)
                    .ok_or_else(|| format!("Corrupted GGUF tensor '{name}': dimension overflow"))?;
            }
            let rbytes = ggml_type.row_bytes(ne0);
            let nbytes = n_rows
                .checked_mul(rbytes)
                .ok_or_else(|| format!("Corrupted GGUF tensor '{name}': byte-size overflow"))?;
            let file_offset = tensor_data_offset
                .checked_add(rel_offset)
                .ok_or_else(|| format!("Corrupted GGUF tensor '{name}': offset overflow"))?;
            let end_offset = file_offset
                .checked_add(nbytes as u64)
                .ok_or_else(|| format!("Corrupted GGUF tensor '{name}': end-offset overflow"))?;
            if end_offset > file_len {
                return Err(format!(
                    "Truncated or corrupted GGUF tensor '{name}': spans bytes [{file_offset}..{end_offset}) past EOF ({file_len})"
                ));
            }
            tensor_list.push(name.clone());
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    rel_offset,
                    file_offset,
                    nbytes,
                },
            );
        }

        Ok(Self {
            path: path_buf,
            mmap,
            version,
            alignment,
            tensor_data_offset,
            metadata,
            tensors,
            tensor_list,
        })
    }

    pub fn arch(&self) -> &str {
        self.metadata
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
    }

    pub fn get_u32(&self, key: &str) -> Option<u32> {
        self.metadata.get(key).and_then(|v| v.as_u32())
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(|v| v.as_f32())
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.metadata.get(key).and_then(|v| v.as_bool())
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(|v| v.as_str())
    }

    pub fn get_u32_arr(&self, key: &str) -> Option<Vec<u32>> {
        match self.metadata.get(key)? {
            GgufValue::ArrU32(v) => Some(v.clone()),
            GgufValue::ArrI32(v) => Some(v.iter().map(|&x| x as u32).collect()),
            GgufValue::ArrU64(v) => Some(v.iter().map(|&x| x as u32).collect()),
            _ => None,
        }
    }

    pub fn get_u64_arr(&self, key: &str) -> Option<Vec<u64>> {
        match self.metadata.get(key)? {
            GgufValue::ArrU64(v) => Some(v.clone()),
            GgufValue::ArrU32(v) => Some(v.iter().map(|&x| x as u64).collect()),
            GgufValue::ArrI32(v) => Some(v.iter().map(|&x| x as u64).collect()),
            _ => None,
        }
    }

    pub fn get_bool_arr(&self, key: &str) -> Option<Vec<bool>> {
        match self.metadata.get(key)? {
            GgufValue::ArrBool(v) => Some(v.clone()),
            GgufValue::ArrU32(v) => Some(v.iter().map(|&x| x != 0).collect()),
            GgufValue::ArrI32(v) => Some(v.iter().map(|&x| x != 0).collect()),
            _ => None,
        }
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("Missing GGUF tensor: {name}"))
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Direct zero-copy slice into mmap (only call for VRAM-loading or CPU-resident tensors;
    /// for cold NVMe MoE experts, use TieredEngine Direct I/O to avoid OS page cache bloat!).
    pub fn tensor_bytes(&self, info: &TensorInfo) -> &[u8] {
        let start = info.file_offset as usize;
        &self.mmap.as_slice()[start..start + info.nbytes]
    }
}

/// Lightweight header-only GGUF reader for huge external split files (e.g., 21.76 GB Qwen4 PLE Engram Split 2)
/// Reads ONLY the first 64 KiB header without mmapping 21.76 GB into virtual/working-set memory!
pub struct GgufSplitMeta {
    pub path: PathBuf,
    pub tensor_data_offset: u64,
    pub tensors: HashMap<String, TensorInfo>,
}

impl GgufSplitMeta {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        use std::io::Read;
        let path_buf = path.as_ref().to_path_buf();
        let mut f = std::fs::File::open(&path_buf)
            .map_err(|e| format!("Failed to open split GGUF {:?}: {e}", path_buf))?;
        let file_len = f
            .metadata()
            .map_err(|e| format!("Failed to stat split GGUF {:?}: {e}", path_buf))?
            .len();
        // Read up to 4 MiB of header cleanly (looping over short reads) without mmapping multi-GB payloads!
        let to_read = (file_len as usize).min(4 * 1024 * 1024);
        let mut header = vec![0u8; to_read];
        let mut got = 0usize;
        while got < to_read {
            let n = f
                .read(&mut header[got..])
                .map_err(|e| format!("Read split GGUF header failed: {e}"))?;
            if n == 0 {
                break;
            }
            got += n;
        }
        header.truncate(got);

        let mut cur = Cursor::new(&header);
        if cur.read_bytes(4)? != b"GGUF" {
            return Err(format!("Invalid split GGUF magic in {:?}", path_buf));
        }
        let version = cur.u32()?;
        if version != 2 && version != 3 {
            return Err(format!("Unsupported split GGUF version: {version}"));
        }
        let tensor_count_u64 = cur.u64()?;
        let kv_count_u64 = cur.u64()?;
        if tensor_count_u64 > 1_000_000 || kv_count_u64 > 1_000_000 {
            return Err(format!(
                "Corrupted split GGUF header: unreasonable counts (tensors={tensor_count_u64}, kvs={kv_count_u64})"
            ));
        }
        let tensor_count = tensor_count_u64 as usize;
        let kv_count = kv_count_u64 as usize;

        let mut alignment = 32usize;
        for _ in 0..kv_count {
            let key = cur.string()?;
            let vtype = cur.u32()?;
            let val = cur.value(vtype, &key)?;
            if key == "general.alignment" {
                if let Some(a) = val.as_usize() {
                    alignment = a;
                }
            }
        }
        if alignment == 0 || !alignment.is_power_of_two() || alignment > 65536 {
            return Err(format!("Corrupted split GGUF header: invalid general.alignment={alignment}"));
        }

        let mut raw_tensors = Vec::with_capacity(tensor_count.min(4096));
        for _ in 0..tensor_count {
            let name = cur.string()?;
            let n_dims = cur.u32()? as usize;
            if n_dims == 0 || n_dims > 8 {
                return Err(format!("Corrupted split GGUF tensor '{name}': invalid n_dims={n_dims}"));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let d = cur.u64()?;
                if d == 0 {
                    return Err(format!("Corrupted split GGUF tensor '{name}': zero dimension"));
                }
                dims.push(d);
            }
            let type_id = cur.u32()?;
            let ggml_type = GgmlType::from_u32(type_id)
                .ok_or_else(|| format!("Unsupported GGML type {type_id} in split for '{name}'"))?;
            let rel_offset = cur.u64()?;
            raw_tensors.push((name, dims, ggml_type, rel_offset));
        }

        let rem = cur.pos % alignment;
        let tensor_data_offset = if rem == 0 {
            cur.pos as u64
        } else {
            (cur.pos + alignment - rem) as u64
        };
        if tensor_data_offset > file_len {
            return Err(format!(
                "Truncated split GGUF: tensor_data_offset ({tensor_data_offset}) exceeds file size ({file_len})"
            ));
        }

        let mut tensors = HashMap::with_capacity(tensor_count.min(4096));
        for (name, dims, ggml_type, rel_offset) in raw_tensors {
            let ne0 = dims.first().copied().unwrap_or(1) as usize;
            let bsz = ggml_type.block_size();
            if ne0 % bsz != 0 {
                return Err(format!(
                    "Corrupted split GGUF tensor '{name}': ne0={ne0} not divisible by {} block size {bsz}",
                    ggml_type.name()
                ));
            }
            let mut n_rows: usize = 1;
            for &d in dims.iter().skip(1) {
                n_rows = n_rows
                    .checked_mul(d as usize)
                    .ok_or_else(|| format!("Corrupted split GGUF tensor '{name}': dimension overflow"))?;
            }
            let rbytes = ggml_type.row_bytes(ne0);
            let nbytes = n_rows
                .checked_mul(rbytes)
                .ok_or_else(|| format!("Corrupted split GGUF tensor '{name}': byte-size overflow"))?;
            let file_offset = tensor_data_offset
                .checked_add(rel_offset)
                .ok_or_else(|| format!("Corrupted split GGUF tensor '{name}': offset overflow"))?;
            let end_offset = file_offset
                .checked_add(nbytes as u64)
                .ok_or_else(|| format!("Corrupted split GGUF tensor '{name}': end-offset overflow"))?;
            if end_offset > file_len {
                return Err(format!(
                    "Truncated or corrupted split GGUF tensor '{name}': spans bytes [{file_offset}..{end_offset}) past EOF ({file_len})"
                ));
            }
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    rel_offset,
                    file_offset,
                    nbytes,
                },
            );
        }

        Ok(Self {
            path: path_buf,
            tensor_data_offset,
            tensors,
        })
    }
}
