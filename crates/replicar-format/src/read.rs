//! Reading a replicar file: the header, checked, and the columns as Arrow arrays.

use std::fs::File;
use std::path::Path;

use arrow_array::{Array, ArrayRef, RecordBatch};
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::errors::ParquetError;

use crate::header::{FORMAT_VERSION, HEADER_KEY, Header};

/// The error of a read.
#[derive(Debug, thiserror::Error)]
pub enum ReadError {
    #[error("I/O: {0}")]
    Io(#[from] std::io::Error),
    #[error("Parquet: {0}")]
    Parquet(#[from] parquet::errors::ParquetError),
    #[error("Arrow: {0}")]
    Arrow(#[from] arrow_schema::ArrowError),
    #[error("the file has no replicar header: not a replicar file")]
    NoHeader,
    #[error("the header is not valid: {0}")]
    Header(#[from] serde_json::Error),
    #[error(
        "the file is format version {0}; this reader reads version {FORMAT_VERSION} and earlier"
    )]
    Version(u32),
    #[error("the file has no column {0}")]
    MissingColumn(String),
}

pub(crate) fn missing(name: &str) -> ReadError {
    ReadError::MissingColumn(name.to_owned())
}

pub(crate) fn col<'a, A: Array + 'static>(
    a: Option<&'a ArrayRef>,
    n: &str,
) -> Result<&'a A, ReadError> {
    a.and_then(|c| c.as_any().downcast_ref())
        .ok_or_else(|| missing(n))
}

/// The header and the columns named in `columns` (every column when `None`), all rows in one batch.
pub fn read(path: &Path, columns: Option<&[&str]>) -> Result<(Header, RecordBatch), ReadError> {
    let mut builder = ParquetRecordBatchReaderBuilder::try_new(File::open(path)?)?;
    let kv = builder.metadata().file_metadata().key_value_metadata();
    let raw = kv
        .and_then(|v| v.iter().find(|k| k.key == HEADER_KEY))
        .and_then(|k| k.value.as_deref())
        .ok_or(ReadError::NoHeader)?;
    let header: Header = serde_json::from_str(raw)?;
    if header.format_version > FORMAT_VERSION {
        return Err(ReadError::Version(header.format_version));
    }
    if let Some(names) = columns {
        let s = builder.schema().clone();
        let idx: Vec<_> = names
            .iter()
            .map(|n| s.index_of(n).map_err(|_| missing(n)))
            .collect::<Result<_, _>>()?;
        let ps = builder.parquet_schema().clone();
        builder = builder.with_projection(ProjectionMask::roots(&ps, idx));
    }
    let schema = builder.schema().clone();
    let batches: Vec<_> = builder
        .with_batch_size(1 << 20)
        .build()?
        .collect::<Result<_, _>>()?;
    let batch = match batches.as_slice() {
        [one] => one.clone(),
        [] => RecordBatch::new_empty(schema),
        _ => {
            return Err(ReadError::Parquet(ParquetError::General(
                "a replicar file has one row group".into(),
            )));
        }
    };
    let Some(names) = columns else {
        return Ok((header, batch));
    };
    let idx: Vec<_> = names
        .iter()
        .map(|n| batch.schema().index_of(n))
        .collect::<Result<_, _>>()?;
    Ok((header, batch.project(&idx)?))
}
