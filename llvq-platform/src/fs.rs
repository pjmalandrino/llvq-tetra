//! Files: private creation, identity, positioned reads, links.

use std::fs::{File, Metadata};
use std::io;
use std::path::Path;

/// Create `p`, which must not exist, readable and writable by the user only.
///
/// Unix: mode 0600. Windows: no mode bits exist; the file inherits the ACL of
/// its directory, which under `%LOCALAPPDATA%` is the user's alone.
pub fn create_private(p: &Path) -> io::Result<File> {
    crate::sys::create_private(p)
}

/// Create `p` and its parents, the last one usable by the user only (Unix:
/// mode 0700; Windows: the inherited ACL, as [`create_private`]).
pub fn make_private_dir(p: &Path) -> io::Result<()> {
    crate::sys::make_private_dir(p)
}

/// The permission bits of a file where the system has them (Unix), `None`
/// on Windows. For tests that check [`create_private`].
pub fn mode_bits(m: &Metadata) -> Option<u32> {
    crate::sys::mode_bits(m)
}

/// Which file `p` is now, beyond its length and modification time: four
/// numbers that change when the path is made to name another file, or when
/// the file's metadata changes.
///
/// Unix: device, inode, and status-change time in seconds and nanoseconds,
/// read from `m`. Windows: volume serial number, 64-bit file index, change
/// time in 100 ns ticks, and 0, read from a handle opened on `p`; zeros when
/// the file cannot be opened. The numbers are compared, never interpreted.
pub fn file_identity(p: &Path, m: &Metadata) -> (u64, u64, i64, i64) {
    crate::sys::file_identity(p, m)
}

/// Fill `buf` from `f` at byte `offset`, as `pread` does.
///
/// Windows has no read that leaves the file position alone: there this moves
/// it. Callers that mix this with sequential reads of the same handle must not
/// rely on the position.
pub fn read_exact_at(f: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    crate::sys::read_exact_at(f, buf, offset)
}

/// A symbolic link at `link` to the file `target`. On Windows this needs the
/// symbolic-link privilege or Developer Mode, and fails without it.
pub fn symlink_file(target: impl AsRef<Path>, link: impl AsRef<Path>) -> io::Result<()> {
    crate::sys::symlink_file(target.as_ref(), link.as_ref())
}

/// The read loop of [`read_exact_at`] where the system's positioned read may
/// return short: on Windows `seek_read` does. Kept apart so a test drives it
/// with a reader that returns one byte at a time and fails once.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn read_exact_with(
    mut read_at: impl FnMut(&mut [u8], u64) -> io::Result<usize>,
    buf: &mut [u8],
    offset: u64,
) -> io::Result<()> {
    let mut done = 0usize;
    while done < buf.len() {
        match read_at(&mut buf[done..], offset + done as u64) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    format!("end of file at byte {} of a {}-byte read at offset {offset}", done, buf.len()),
                ))
            }
            Ok(n) => done += n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn scratch(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("llvq-platform-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn the_read_loop_survives_short_reads_and_one_interruption() {
        let data: Vec<u8> = (0..=255u8).collect();
        let mut interrupted = false;
        let mut buf = [0u8; 40];
        read_exact_with(
            |b, off| {
                if !interrupted {
                    interrupted = true;
                    return Err(io::Error::from(io::ErrorKind::Interrupted));
                }
                b[0] = data[off as usize];
                Ok(1)
            },
            &mut buf,
            100,
        )
        .unwrap();
        assert_eq!(&buf[..], &data[100..140]);
        // A reader at its end returns 0: the loop must stop with an error, not spin. The call
        // count bounds the test if it does not.
        let mut calls = 0;
        let e = read_exact_with(
            |_, off| {
                calls += 1;
                assert!(calls < 1000, "the read loop spins at the end of the file");
                Ok(usize::from(off < 105))
            },
            &mut buf,
            100,
        )
        .unwrap_err();
        assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn positioned_reads_private_files_and_identity() {
        let d = scratch("fs");
        let p = d.join("a.bin");
        let mut f = create_private(&p).unwrap();
        f.write_all(&(0..200u8).collect::<Vec<_>>()).unwrap();
        drop(f);
        assert!(create_private(&p).is_err(), "create_private must refuse an existing file");
        let m = std::fs::metadata(&p).unwrap();
        if let Some(bits) = mode_bits(&m) {
            assert_eq!(bits & 0o777, 0o600);
        }
        let f = File::open(&p).unwrap();
        let mut buf = [0u8; 10];
        read_exact_at(&f, &mut buf, 50).unwrap();
        assert_eq!(buf, [50, 51, 52, 53, 54, 55, 56, 57, 58, 59]);
        assert!(read_exact_at(&f, &mut buf, 195).is_err());
        // Another file at the same path is another identity.
        let id = file_identity(&p, &m);
        let q = d.join("b.bin");
        std::fs::write(&q, [1u8; 200]).unwrap();
        std::fs::rename(&q, &p).unwrap();
        let m2 = std::fs::metadata(&p).unwrap();
        assert_ne!(file_identity(&p, &m2), id);
        let sub = d.join("x").join("y");
        make_private_dir(&sub).unwrap();
        if let Some(bits) = mode_bits(&std::fs::metadata(&sub).unwrap()) {
            assert_eq!(bits & 0o777, 0o700);
        }
        let _ = std::fs::remove_dir_all(&d);
    }
}
