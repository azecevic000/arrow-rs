// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use arrow_buffer::Buffer;
use arrow_schema::ArrowError;

/// The maximum number of bytes that can be stored inline in a byte view.
///
/// See [`ByteView`] and [`GenericByteViewArray`] for more information on the
/// layout of the views.
///
/// [`GenericByteViewArray`]: https://docs.rs/arrow/latest/arrow/array/struct.GenericByteViewArray.html
pub const MAX_INLINE_VIEW_LEN: u32 = 12;

/// Helper to access views of [`GenericByteViewArray`] (`StringViewArray` and
/// `BinaryViewArray`) where the length is greater than 12 bytes.
///
/// See Also:
/// * [`GenericByteViewArray`] for more information on the layout of the views.
/// * [`validate_binary_view`] and [`validate_string_view`] to validate
///
/// # Example: Create a new u128 view
///
/// ```rust
/// # use arrow_data::ByteView;;
/// // Create a view for a string of length 20
/// // first four bytes are "Rust"
/// // stored in buffer 3
/// // at offset 42
/// let prefix = "Rust";
/// let view = ByteView::new(20, prefix.as_bytes())
///   .with_buffer_index(3)
///   .with_offset(42);
///
/// // create the final u128
/// let v = view.as_u128();
/// assert_eq!(v, 0x2a000000037473755200000014);
/// ```
///
/// # Example: decode a `u128` into its constituent fields
/// ```rust
/// # use arrow_data::ByteView;
/// // Convert a u128 to a ByteView
/// // See validate_{string,binary}_view functions to validate
/// let v = ByteView::from(0x2a000000037473755200000014);
///
/// assert_eq!(v.length, 20);
/// assert_eq!(v.prefix, 0x74737552);
/// assert_eq!(v.buffer_index, 3);
/// assert_eq!(v.offset, 42);
/// ```
///
/// [`GenericByteViewArray`]: https://docs.rs/arrow/latest/arrow/array/struct.GenericByteViewArray.html
#[derive(Debug, Copy, Clone, Default)]
#[repr(C)]
pub struct ByteView {
    /// The length of the string/bytes.
    pub length: u32,
    /// First 4 bytes of string/bytes data.
    pub prefix: u32,
    /// The buffer index.
    pub buffer_index: u32,
    /// The offset into the buffer.
    pub offset: u32,
}

impl ByteView {
    /// Construct a [`ByteView`] for data `length` of bytes with the specified prefix.
    ///
    /// See example on [`ByteView`] docs
    ///
    /// Notes:
    /// * the length should always be greater than [`MAX_INLINE_VIEW_LEN`]
    ///   (Data less than 12 bytes is stored as an inline view)
    /// * buffer and offset are set to `0`
    ///
    /// # Panics
    /// If the prefix is not exactly 4 bytes
    #[inline]
    pub fn new(length: u32, prefix: &[u8]) -> Self {
        debug_assert!(length > MAX_INLINE_VIEW_LEN);
        Self {
            length,
            prefix: u32::from_le_bytes(prefix.try_into().unwrap()),
            buffer_index: 0,
            offset: 0,
        }
    }

    /// Set the [`Self::buffer_index`] field
    #[inline]
    pub fn with_buffer_index(mut self, buffer_index: u32) -> Self {
        self.buffer_index = buffer_index;
        self
    }

    /// Set the [`Self::offset`] field
    #[inline]
    pub fn with_offset(mut self, offset: u32) -> Self {
        self.offset = offset;
        self
    }

    #[inline(always)]
    /// Convert `ByteView` to `u128` by concatenating the fields
    pub fn as_u128(self) -> u128 {
        (self.length as u128)
            | ((self.prefix as u128) << 32)
            | ((self.buffer_index as u128) << 64)
            | ((self.offset as u128) << 96)
    }
}

impl From<u128> for ByteView {
    #[inline]
    fn from(value: u128) -> Self {
        Self {
            length: value as u32,
            prefix: (value >> 32) as u32,
            buffer_index: (value >> 64) as u32,
            offset: (value >> 96) as u32,
        }
    }
}

impl From<ByteView> for u128 {
    #[inline]
    fn from(value: ByteView) -> Self {
        value.as_u128()
    }
}

/// Validates the combination of `views` and `buffers` is a valid BinaryView
pub fn validate_binary_view(views: &[u128], buffers: &[Buffer]) -> Result<(), ArrowError> {
    validate_view_impl(views, buffers, |_, _| Ok(()))
}

/// Validates the combination of `views` and `buffers` is a valid StringView
pub fn validate_string_view(views: &[u128], buffers: &[Buffer]) -> Result<(), ArrowError> {
    if is_valid_ascii(views, buffers) {
        return Ok(());
    }
    validate_view_impl(views, buffers, |idx, b| {
        std::str::from_utf8(b).map_err(|e| {
            ArrowError::InvalidArgumentError(format!(
                "Encountered non-UTF-8 data at index {idx}: {e}"
            ))
        })?;
        Ok(())
    })
}

/// Returns whether `views` and `buffers` are a valid StringView of ASCII data, which is
/// cheaper to check than UTF-8
fn is_valid_ascii(views: &[u128], buffers: &[Buffer]) -> bool {
    // The high bit of each of the 12 data bytes of an inline view
    const HIGH_BITS: u128 = 0x8080_8080_8080_8080_8080_8080;
    let mut referenced_len = 0usize;
    let views_valid = views.iter().all(|&v| {
        let len = v as u32;
        if len <= MAX_INLINE_VIEW_LEN {
            // ASCII data and zero padding
            return (v >> 32) & (HIGH_BITS | (u128::MAX << (8 * len))) == 0;
        }
        referenced_len = referenced_len.saturating_add(len as usize);
        let view = ByteView::from(v);
        // Exits early for most non-ASCII data
        view.prefix & 0x8080_8080 == 0
            && view_data(view, buffers).is_some_and(|b| b.starts_with(&view.prefix.to_le_bytes()))
    });
    if !views_valid {
        return false;
    }
    // Whole buffers are cheaper to check, unless views reference less than half of their bytes
    let buffers_len = buffers
        .iter()
        .fold(0usize, |len, b| len.saturating_add(b.len()));
    if buffers_len / 2 <= referenced_len {
        return buffers.iter().all(|b| b.is_ascii());
    }
    views.iter().all(|&v| {
        let view = ByteView::from(v);
        view.length <= MAX_INLINE_VIEW_LEN || view_data(view, buffers).is_some_and(<[u8]>::is_ascii)
    })
}

/// Returns the data of the long view `view`, or `None` if it is out of bounds
fn view_data(view: ByteView, buffers: &[Buffer]) -> Option<&[u8]> {
    let start = view.offset as usize;
    buffers
        .get(view.buffer_index as usize)?
        .get(start..start + view.length as usize)
}

fn validate_view_impl<F>(views: &[u128], buffers: &[Buffer], f: F) -> Result<(), ArrowError>
where
    F: Fn(usize, &[u8]) -> Result<(), ArrowError>,
{
    for (idx, v) in views.iter().enumerate() {
        let len = *v as u32;
        if len <= MAX_INLINE_VIEW_LEN {
            if len < MAX_INLINE_VIEW_LEN && (v >> (32 + len * 8)) != 0 {
                return Err(ArrowError::InvalidArgumentError(format!(
                    "View at index {idx} contained non-zero padding for string of length {len}",
                )));
            }
            f(idx, &v.to_le_bytes()[4..4 + len as usize])?;
        } else {
            let view = ByteView::from(*v);
            let data = buffers.get(view.buffer_index as usize).ok_or_else(|| {
                ArrowError::InvalidArgumentError(format!(
                    "Invalid buffer index at {idx}: got index {} but only has {} buffers",
                    view.buffer_index,
                    buffers.len()
                ))
            })?;

            let start = view.offset as usize;
            let end = start + len as usize;
            let b = data.get(start..end).ok_or_else(|| {
                ArrowError::InvalidArgumentError(format!(
                    "Invalid buffer slice at {idx}: got {start}..{end} but buffer {} has length {}",
                    view.buffer_index,
                    data.len()
                ))
            })?;

            if !b.starts_with(&view.prefix.to_le_bytes()) {
                return Err(ArrowError::InvalidArgumentError(
                    "Mismatch between embedded prefix and data".to_string(),
                ));
            }

            f(idx, b)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Returns the view of `data` at `offset` of buffer `buffer_index`, inline if it fits
    fn make_view(data: &[u8], buffer_index: u32, offset: u32) -> u128 {
        let len = data.len() as u32;
        if len > MAX_INLINE_VIEW_LEN {
            return ByteView::new(len, &data[..4])
                .with_buffer_index(buffer_index)
                .with_offset(offset)
                .as_u128();
        }
        let mut view = [0; 16];
        view[..4].copy_from_slice(&len.to_le_bytes());
        view[4..4 + data.len()].copy_from_slice(data);
        u128::from_le_bytes(view)
    }

    fn string_view_error(views: &[u128], buffers: &[Buffer]) -> String {
        validate_string_view(views, buffers)
            .unwrap_err()
            .to_string()
    }

    #[test]
    fn test_validate_string_view_ascii() {
        let data = b"abcdefghijklmnopqrstuvwxyz";
        let buffers = [Buffer::from(data), Buffer::from(&data[1..])];
        let mut views: Vec<_> = (0..=12).map(|len| make_view(&data[..len], 0, 0)).collect();
        views.push(make_view(&data[..13], 0, 0));
        views.push(make_view(&data[3..], 0, 3));
        views.push(make_view(&data[1..14], 1, 0));
        assert!(is_valid_ascii(&views, &buffers));
        validate_string_view(&views, &buffers).unwrap();
    }

    #[test]
    fn test_validate_string_view_non_ascii() {
        let long = "ab\u{e9}cdefghijklmn\u{1f600}";
        let buffers = [
            Buffer::from(long.as_bytes()),
            Buffer::from("\u{4e2d}".repeat(5).as_bytes()),
        ];
        let views = [
            make_view("\u{e9}".as_bytes(), 0, 0),
            make_view("abc\u{20ac}".as_bytes(), 0, 0),
            make_view("\u{e9}".repeat(6).as_bytes(), 0, 0),
            make_view(long.as_bytes(), 0, 0),
            make_view(&long.as_bytes()[4..], 0, 4),
            make_view("\u{4e2d}".repeat(5).as_bytes(), 1, 0),
        ];
        validate_string_view(&views, &buffers).unwrap();
    }

    #[test]
    fn test_validate_string_view_non_ascii_gap() {
        // Bytes that no view references need not be UTF-8
        for gap in [1, 100] {
            let mut data = b"abcdefghijklmnopqrstu".to_vec();
            data.extend(std::iter::repeat_n(0xff, gap));
            data.extend_from_slice(b"vwxyz0123456789");
            let views = [
                make_view(&data[..21], 0, 0),
                make_view(b"abcdefghijkl", 0, 0),
                make_view(&data[21 + gap..], 0, 21 + gap as u32),
            ];
            let buffers = [Buffer::from_vec(data)];
            // The fast path checks the whole buffer for a small gap, and each view for a large one
            assert_eq!(is_valid_ascii(&views, &buffers), gap == 100);
            validate_string_view(&views, &buffers).unwrap();
        }
    }

    #[test]
    fn test_validate_string_view_invalid_utf8() {
        let data = b"abcdefghijklmnopqrstuvwxyz";
        for len in 1..=12 {
            // Invalid at the last byte of an inline view
            let mut value = data[..len].to_vec();
            value[len - 1] = 0xff;
            let views = [make_view(b"ok", 0, 0), make_view(&value, 0, 0)];
            assert_eq!(
                string_view_error(&views, &[]),
                format!(
                    "Invalid argument error: Encountered non-UTF-8 data at index 1: invalid utf-8 sequence of 1 bytes from index {}",
                    len - 1
                )
            );
        }
        for (len, invalid) in [(13, 12), (13, 4), (26, 25), (26, 4)] {
            // Invalid inside a long view, in the second buffer
            let mut value = data[..len].to_vec();
            value[invalid] = 0xff;
            let buffers = [Buffer::from(data), Buffer::from_vec(value.clone())];
            let views = [make_view(data, 0, 0), make_view(&value, 1, 0)];
            assert_eq!(
                string_view_error(&views, &buffers),
                format!(
                    "Invalid argument error: Encountered non-UTF-8 data at index 1: invalid utf-8 sequence of 1 bytes from index {invalid}"
                )
            );
            // Few referenced bytes of a larger buffer
            let mut large = data.repeat(10);
            large[100..100 + len].copy_from_slice(&value);
            let views = [make_view(&value, 0, 100)];
            assert_eq!(
                string_view_error(&views, &[Buffer::from_vec(large)]),
                format!(
                    "Invalid argument error: Encountered non-UTF-8 data at index 0: invalid utf-8 sequence of 1 bytes from index {invalid}"
                )
            );
        }
    }

    #[test]
    fn test_validate_string_view_non_zero_padding() {
        for len in 0..12 {
            for padding in [len, 11] {
                let mut view = make_view(&b"abcdefghijkl"[..len], 0, 0).to_le_bytes();
                view[4 + padding] = 1;
                let views = [make_view(b"ok", 0, 0), u128::from_le_bytes(view)];
                assert_eq!(
                    string_view_error(&views, &[]),
                    format!(
                        "Invalid argument error: View at index 1 contained non-zero padding for string of length {len}"
                    )
                );
            }
        }
    }

    #[test]
    fn test_validate_string_view_invalid_long_view() {
        let data = b"abcdefghijklmnopqrstuvwxyz";
        let buffers = [Buffer::from(&data[..13])];
        let ok = make_view(&data[..13], 0, 0);
        let cases = [
            (
                make_view(&data[..13], 1, 0),
                "Invalid buffer index at 1: got index 1 but only has 1 buffers",
            ),
            (
                make_view(&data[..13], 0, 1),
                "Invalid buffer slice at 1: got 1..14 but buffer 0 has length 13",
            ),
            (
                make_view(&data[..14], 0, 0),
                "Invalid buffer slice at 1: got 0..14 but buffer 0 has length 13",
            ),
            (
                make_view(b"abcEefghijklm", 0, 0),
                "Mismatch between embedded prefix and data",
            ),
        ];
        for (view, expected) in cases {
            assert_eq!(
                string_view_error(&[ok, view], &buffers),
                format!("Invalid argument error: {expected}")
            );
        }
    }
}
