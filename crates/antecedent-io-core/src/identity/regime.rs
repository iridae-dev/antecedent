// SPDX-License-Identifier: MIT OR Apache-2.0
//! Producer-side CBOR for dense regime declarations. Serde still determines
//! field count, names, order and omissions. Only the path to the query and its
//! dense scalar sequences is specialized. Consumers use ordinary Ciborium.

use std::io::{BufWriter, Write};

use serde::ser::{Error as _, Impossible, Serialize, SerializeSeq, SerializeStruct, Serializer};

use super::{CausalQueryWire, IoError, TargetIdentityWire};
use crate::AnalysisResultWire;

type Error = ciborium::ser::Error<std::io::Error>;
type Result<T> = std::result::Result<T, Error>;

fn dense(query: &CausalQueryWire) -> bool {
    matches!(query, CausalQueryWire::LongitudinalRegime(q) if q.treatment_history.len() >= 256)
}

// PartialEq alone conflates signed zeros. Check every floating field of the
// declaration as bits before replaying the first query at the second site.
fn same_query(a: &CausalQueryWire, b: &CausalQueryWire) -> bool {
    let (CausalQueryWire::LongitudinalRegime(a), CausalQueryWire::LongitudinalRegime(b)) = (a, b)
    else {
        return false;
    };
    let bits =
        |x: &[f64], y: &[f64]| x.iter().map(|v| v.to_bits()).eq(y.iter().map(|v| v.to_bits()));
    a == b
        && a.minimum_probability.to_bits() == b.minimum_probability.to_bits()
        && bits(&a.treatment_probabilities, &b.treatment_probabilities)
        && bits(&a.censoring_probabilities, &b.censoring_probabilities)
        && bits(&a.q_predictions, &b.q_predictions)
        && bits(&a.period_outcome_predictions, &b.period_outcome_predictions)
        && bits(&a.stabilizing_numerator_probabilities, &b.stabilizing_numerator_probabilities)
}

/// Compute the producer's target identity using the standard wire layout.
///
/// # Errors
/// Returns an error if the wire cannot be encoded.
pub fn target_digest(
    target: &TargetIdentityWire,
) -> std::result::Result<super::SemanticDigest, IoError> {
    let domain = super::IdentityDomain::Target;
    if !dense(&target.query) {
        return super::digest_wire(domain, target);
    }
    let mut hasher = blake3::Hasher::new_derive_key(domain.derive_key());
    hasher.update(&super::IDENTITY_FORMAT.to_le_bytes());
    encode(target, &mut hasher).map_err(IoError::cbor_encode)?;
    Ok(super::SemanticDigest::from_bytes(*hasher.finalize().as_bytes()))
}

/// Hash a producer body whose execution observations have already been set aside.
///
/// # Errors
/// Returns an error if the body cannot be encoded.
pub fn sealed_body_digest(body: &AnalysisResultWire) -> std::result::Result<[u8; 32], IoError> {
    if body.native_execution.is_some()
        || !dense(&body.query)
        || !same_query(&body.query, &body.identification.query)
    {
        return crate::result_digest(body);
    }
    let mut hasher = super::payload_hasher("analysis_result.body");
    encode(body, &mut hasher).map_err(IoError::cbor_encode)?;
    Ok(*hasher.finalize().as_bytes())
}

pub(super) fn encode(value: &impl Serialize, sink: impl Write) -> Result<()> {
    let mut writer = BufWriter::with_capacity(16384, sink);
    let mut encoder = Encoder { writer: &mut writer, query: Vec::new(), in_query: false };
    value.serialize(&mut encoder)?;
    writer.flush()?;
    Ok(())
}

struct Encoder<'a> {
    writer: &'a mut dyn Write,
    query: Vec<u8>,
    in_query: bool,
}

impl Encoder<'_> {
    fn output(&mut self) -> &mut dyn Write {
        if self.in_query { &mut self.query } else { self.writer }
    }

    fn ordinary<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<()> {
        ciborium::into_writer(value, self.output())
    }

    // Definite map and array lengths use the same argument as unsigned
    // integers. Let Ciborium choose the width, then set the major type.
    fn header(&mut self, major: u8, len: usize) -> Result<()> {
        let mut bytes = [0u8; 9];
        let mut dst = &mut bytes[..];
        ciborium::into_writer(&len, &mut dst)?;
        let used = 9 - dst.len();
        bytes[0] |= major;
        self.output().write_all(&bytes[..used])?;
        Ok(())
    }
}

struct Fields<'a, 'b> {
    name: &'static str,
    encoder: &'a mut Encoder<'b>,
}

impl SerializeStruct for Fields<'_, '_> {
    type Ok = ();
    type Error = Error;

    fn serialize_field<T: ?Sized + Serialize>(
        &mut self,
        key: &'static str,
        value: &T,
    ) -> Result<()> {
        let enc = &mut *self.encoder;
        enc.ordinary(key)?;
        match (self.name, key) {
            ("TargetIdentityWire" | "AnalysisResultWire" | "IdentificationResultWire", "query") => {
                if enc.query.is_empty() {
                    enc.in_query = true;
                    value.serialize(&mut *enc)?;
                    enc.in_query = false;
                }
                enc.writer.write_all(&enc.query)?;
                Ok(())
            }
            ("AnalysisResultWire", "identification")
            | (
                "LongitudinalRegimeQueryWire",
                "treatment_history"
                | "regime_actions"
                | "observation_history"
                | "outcome_observed"
                | "treatment_probabilities"
                | "censoring_probabilities"
                | "q_predictions"
                | "period_outcome_predictions"
                | "stabilizing_numerator_probabilities",
            ) => value.serialize(enc),
            _ => enc.ordinary(value),
        }
    }

    fn end(self) -> Result<()> {
        Ok(())
    }
}

impl SerializeSeq for &mut Encoder<'_> {
    type Ok = ();
    type Error = Error;
    fn serialize_element<T: ?Sized + Serialize>(&mut self, value: &T) -> Result<()> {
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<()> {
        Ok(())
    }
}

// This is a private projection of four derived structs, not a general
// serializer. Reject unsupported shapes instead of producing ambiguous bytes.
macro_rules! unsupported {
    ($($method:ident($($arg:ty),*) -> $output:ty;)*) => {$(
        fn $method(self, $(_: $arg),*) -> Result<$output> {
            Err(Error::custom(stringify!($method)))
        }
    )*};
}

impl<'a, 'b> Serializer for &'a mut Encoder<'b> {
    type Ok = ();
    type Error = Error;
    type SerializeStruct = Fields<'a, 'b>;
    type SerializeSeq = Self;
    type SerializeTuple = Impossible<(), Error>;
    type SerializeTupleStruct = Impossible<(), Error>;
    type SerializeTupleVariant = Impossible<(), Error>;
    type SerializeMap = Impossible<(), Error>;
    type SerializeStructVariant = Impossible<(), Error>;

    fn is_human_readable(&self) -> bool {
        false
    }
    fn serialize_struct(self, name: &'static str, len: usize) -> Result<Self::SerializeStruct> {
        self.header(0xa0, len)?;
        Ok(Fields { name, encoder: self })
    }
    fn serialize_newtype_variant<T: ?Sized + Serialize>(
        self,
        _: &'static str,
        _: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<()> {
        self.header(0xa0, 1)?;
        self.ordinary(variant)?;
        value.serialize(self)
    }
    fn serialize_seq(self, len: Option<usize>) -> Result<Self> {
        self.header(0x80, len.ok_or_else(|| Error::custom("expected dense column length"))?)?;
        Ok(self)
    }
    fn serialize_bool(self, value: bool) -> Result<()> {
        self.query.push(0xf4 + u8::from(value));
        Ok(())
    }
    #[allow(
        clippy::cast_possible_truncation,
        clippy::float_cmp,
        reason = "CBOR width selection tests exact representability after narrowing"
    )]
    fn serialize_f64(self, value: f64) -> Result<()> {
        // Ciborium uses the shortest bit-preserving width. A finite number
        // not exactly representable in binary32 cannot fit binary16 either.
        if value == 1.0 {
            self.query.extend_from_slice(&[0xf9, 0x3c, 0x00]);
        } else if value.is_finite() && f64::from(value as f32) != value {
            self.query.push(0xfb);
            self.query.extend_from_slice(&value.to_be_bytes());
        } else {
            self.ordinary(&value)?;
        }
        Ok(())
    }
    fn serialize_some<T: ?Sized + Serialize>(self, _: &T) -> Result<()> {
        Err(Error::custom("unexpected option"))
    }
    fn serialize_newtype_struct<T: ?Sized + Serialize>(self, _: &'static str, _: &T) -> Result<()> {
        Err(Error::custom("unexpected newtype"))
    }
    unsupported! {
        serialize_i8(i8)->(); serialize_i16(i16)->(); serialize_i32(i32)->(); serialize_i64(i64)->();
        serialize_u8(u8)->(); serialize_u16(u16)->(); serialize_u32(u32)->(); serialize_u64(u64)->();
        serialize_f32(f32)->(); serialize_char(char)->(); serialize_str(&str)->(); serialize_bytes(&[u8])->();
        serialize_none()->(); serialize_unit()->(); serialize_unit_struct(&'static str)->();
        serialize_unit_variant(&'static str,u32,&'static str)->();
        serialize_tuple(usize)->Self::SerializeTuple;
        serialize_tuple_struct(&'static str,usize)->Self::SerializeTupleStruct;
        serialize_tuple_variant(&'static str,u32,&'static str,usize)->Self::SerializeTupleVariant;
        serialize_map(Option<usize>)->Self::SerializeMap;
        serialize_struct_variant(&'static str,u32,&'static str,usize)->Self::SerializeStructVariant;
    }
}
