//! Building the file's columns: every column is a nullable Arrow array with its unit and group in the field
//! metadata. Per-player and per-pad values are one column each (`car_0_position_x`), which compresses 9-11%
//! better as floats and about 30% better as integers than lists of players (RESULTS.md, "v2: file layout").

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::builder::StringDictionaryBuilder;
use arrow_array::types::UInt8Type;
use arrow_array::{
    Array, ArrayRef, BooleanArray, Float32Array, Int16Array, Int32Array, Int64Array, ListArray,
    RecordBatch, StringArray, StructArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow_buffer::OffsetBuffer;
use arrow_schema::{ArrowError, DataType, Field, Fields, Schema};

/// Builds the columns of a file, in order: each nullable, with its group and unit in the field metadata.
#[derive(Default)]
pub struct Columns {
    pub(crate) fields: Vec<Field>,
    pub(crate) arrays: Vec<ArrayRef>,
}

fn metadata(g: &str, u: Option<&str>) -> HashMap<String, String> {
    let mut m = HashMap::from([("group".to_owned(), g.to_owned())]);
    if let Some(u) = u {
        m.insert("unit".to_owned(), u.to_owned());
    }
    m
}

macro_rules! col_fn {
    ($($fn:ident($item:ty, $arr:ty $(, $u:ident)?);)*) => {$(
        col_fn!(@one $fn, $item, $arr $(, $u)?);
    )*};
    (@one $fn:ident, $item:ty, $arr:ty, unit) => {
        pub fn $fn(&mut self, name: impl Into<String>, group: &str, unit: Option<&str>, values: impl IntoIterator<Item = Option<$item>>) {
            self.push(name.into(), group, unit, Arc::new(<$arr>::from_iter(values)));
        }
    };
    (@one $fn:ident, $item:ty, $arr:ty) => {
        pub fn $fn(&mut self, name: impl Into<String>, group: &str, values: impl IntoIterator<Item = Option<$item>>) {
            self.push(name.into(), group, None, Arc::new(<$arr>::from_iter(values)));
        }
    };
}

impl Columns {
    fn push_meta(&mut self, name: String, meta: HashMap<String, String>, array: ArrayRef) {
        self.fields
            .push(Field::new(name, array.data_type().clone(), true).with_metadata(meta));
        self.arrays.push(array);
    }

    fn push(&mut self, name: String, group: &str, unit: Option<&str>, array: ArrayRef) {
        self.push_meta(name, metadata(group, unit), array);
    }

    col_fn! {
        f32(f32, Float32Array, unit);
        u8(u8, UInt8Array, unit);
        u32(u32, UInt32Array, unit);
        u64(u64, UInt64Array, unit);
        bool(bool, BooleanArray);
        i32(i32, Int32Array);
        strings(String, StringArray);
    }

    /// A float column stored as integers of `scale` (the value is the integer times `scale`, which the field
    /// metadata records): 16-bit when `narrow`, else 32-bit. A value out of range or not finite is null.
    pub fn quantized(
        &mut self,
        name: impl Into<String>,
        group: &str,
        unit: Option<&str>,
        scale: f64,
        narrow: bool,
        values: impl IntoIterator<Item = Option<f32>>,
    ) {
        let lim = f64::from(if narrow { i16::MAX as i32 } else { i32::MAX });
        let q = |x: f32| Some((f64::from(x) / scale).round()).filter(|i| i.abs() <= lim);
        let it = values.into_iter().map(|v| v.and_then(q));
        let arr: ArrayRef = if narrow {
            Arc::new(Int16Array::from_iter(it.map(|i| i.map(|i| i as i16))))
        } else {
            Arc::new(Int32Array::from_iter(it.map(|i| i.map(|i| i as i32))))
        };
        let mut meta = metadata(group, unit);
        meta.insert("scale".to_owned(), format!("{scale:e}"));
        self.push_meta(name.into(), meta, arr);
    }

    /// The columns as one batch.
    pub fn finish(self) -> Result<RecordBatch, ArrowError> {
        RecordBatch::try_new(Arc::new(Schema::new(self.fields)), self.arrays)
    }

    /// A dictionary-encoded string column: the strings, not the keys, are the contract.
    pub fn names(
        &mut self,
        name: impl Into<String>,
        group: &str,
        values: impl IntoIterator<Item = Option<&'static str>>,
    ) {
        let mut b = StringDictionaryBuilder::<UInt8Type>::new();
        for v in values {
            match v {
                Some(t) => _ = b.append(t).expect("a name column has fewer than 256 names"),
                None => b.append_null(),
            }
        }
        self.push(name.into(), group, None, Arc::new(b.finish()));
    }

    /// A column of lists of records: `lengths` records per row, the records' fields as `children`.
    pub fn records(
        &mut self,
        name: impl Into<String>,
        group: &str,
        lengths: &[usize],
        children: Vec<(Field, ArrayRef)>,
    ) {
        let arr = Arc::new(list_array(lengths, children));
        self.push(name.into(), group, None, arr);
    }
}

pub(crate) fn child_arr(name: &str, a: impl Array + 'static) -> (Field, ArrayRef) {
    (Field::new(name, a.data_type().clone(), true), Arc::new(a))
}

pub(crate) fn struct_array(ch: Vec<(Field, ArrayRef)>, mask: Option<Vec<bool>>) -> StructArray {
    let (fs, arrs): (Vec<Field>, Vec<ArrayRef>) = ch.into_iter().unzip();
    if arrs.is_empty() {
        StructArray::new_empty_fields(0, None)
    } else {
        StructArray::new(Fields::from(fs), arrs, mask.map(Into::into))
    }
}

pub(crate) fn list_array(lengths: &[usize], children: Vec<(Field, ArrayRef)>) -> ListArray {
    let values = Arc::new(struct_array(children, None));
    let item = Arc::new(Field::new("item", values.data_type().clone(), false));
    let off = OffsetBuffer::from_lengths(lengths.iter().copied());
    ListArray::new(item, off, values, None)
}

macro_rules! child_col {
    ($($vis:vis $fn:ident($item:ty, $dt:expr, $arr:ty);)*) => {$(
        /// One field of a record column, built from every record of every row in order.
        $vis fn $fn(name: &str, values: Vec<Option<$item>>) -> (Field, ArrayRef) {
            (Field::new(name, $dt, true), Arc::new(<$arr>::from(values)))
        }
    )*};
}

child_col! {
    pub child_f32(f32, DataType::Float32, Float32Array);
    pub child_bool(bool, DataType::Boolean, BooleanArray);
    pub child_u8(u8, DataType::UInt8, UInt8Array);
    pub child_u16(u16, DataType::UInt16, UInt16Array);
    pub child_i32(i32, DataType::Int32, Int32Array);
    pub child_u64(u64, DataType::UInt64, UInt64Array);
    pub child_str(&'static str, DataType::Utf8, StringArray);
    pub(crate) child_u32(u32, DataType::UInt32, UInt32Array);
    pub(crate) child_i64(i64, DataType::Int64, Int64Array);
    pub(crate) child_utf8(&str, DataType::Utf8, StringArray);
}
