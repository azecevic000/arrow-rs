// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#[macro_use]
extern crate criterion;
use criterion::Criterion;

use arrow::{array::*, buffer::Buffer, datatypes::DataType};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use std::hint::black_box;
use std::ops::RangeInclusive;

fn create_binary_array_data(length: i32) -> ArrayData {
    let value_buffer = Buffer::from_iter(0_i32..length);
    let offsets_buffer = Buffer::from_iter(0_i32..length + 1);
    ArrayData::try_new(
        DataType::Binary,
        length as usize,
        None,
        0,
        vec![offsets_buffer, value_buffer],
        vec![],
    )
    .unwrap()
}

fn validate_utf8_array(arr: &ArrayData) {
    arr.validate_values().unwrap();
}

/// Creates a [`StringViewArray`] of 20000 strings of `chars` random chars from `alphabet`,
/// each followed by `suffix`
fn create_string_view_array(
    chars: RangeInclusive<usize>,
    alphabet: &[char],
    suffix: &str,
) -> StringViewArray {
    let rng = &mut StdRng::seed_from_u64(42);
    StringViewArray::from_iter_values((0..20000).map(|_| {
        let len = rng.random_range(chars.clone());
        let mut value: String = (0..len)
            .map(|_| alphabet[rng.random_range(0..alphabet.len())])
            .collect();
        value.push_str(suffix);
        value
    }))
}

fn validate_benchmark(c: &mut Criterion) {
    //Binary Array
    c.bench_function("validate_binary_array_data 20000", |b| {
        b.iter(|| create_binary_array_data(20000))
    });

    //Utf8 Array
    let str_arr = StringArray::from(vec!["test"; 20000]).to_data();
    c.bench_function("validate_utf8_array_data 20000", |b| {
        b.iter(|| validate_utf8_array(&str_arr))
    });

    //Utf8View Array, values of at most 12 bytes are inline
    let ascii: Vec<char> = ('0'..='9').chain('A'..='Z').chain('a'..='z').collect();
    let utf8: Vec<char> = ascii.iter().copied().chain(['é', 'ü', '€', '中']).collect();
    for (name, arr) in [
        (
            "inline fixed",
            StringViewArray::from_iter_values(std::iter::repeat_n("test", 20000)),
        ),
        ("inline", create_string_view_array(0..=12, &ascii, "")),
        ("long", create_string_view_array(13..=64, &ascii, "")),
        ("mixed", create_string_view_array(0..=40, &ascii, "")),
        ("utf8", create_string_view_array(0..=40, &utf8, "")),
        (
            "long utf8 suffix",
            create_string_view_array(13..=40, &ascii, "é"),
        ),
    ] {
        let data = arr.to_data();
        c.bench_function(
            &format!("validate_utf8_view_array_data {name} 20000"),
            |b| b.iter(|| validate_utf8_array(black_box(&data))),
        );
    }

    //BinaryView Array
    let data = create_string_view_array(0..=40, &ascii, "")
        .to_binary_view()
        .to_data();
    c.bench_function("validate_binary_view_array_data mixed 20000", |b| {
        b.iter(|| validate_utf8_array(black_box(&data)))
    });

    let byte_array = BinaryArray::from_iter_values(std::iter::repeat_n(b"test", 20000));
    c.bench_function("byte_array_to_string_array 20000", |b| {
        b.iter(|| StringArray::from(BinaryArray::from(byte_array.to_data())))
    });
}

criterion_group!(benches, validate_benchmark);
criterion_main!(benches);
