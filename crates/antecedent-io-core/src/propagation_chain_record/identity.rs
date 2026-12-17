//! Canonical identity for retained propagation-chain records.

use antecedent_contract::ScientificQuantity;
use antecedent_contract::dependence::SharedFactorKind;
use antecedent_contract::propagation_chain::{
    ChainReading, LawMeaning, Representation, StageKind, TableConstruction,
};
use antecedent_core::{CanonicalEncode, CanonicalWriter};

use super::{
    ChainChangeWire, ChainDeclaredBlockWire, ChainDeferredTableWire, ChainFactorWire, Error,
    PROPAGATION_CHAIN_ASSUMPTION_TAG, PROPAGATION_CHAIN_ASSUMPTION_VERSION,
    PROPAGATION_CHAIN_DEFERRED_TAG, PROPAGATION_CHAIN_JOINT_LAW_TAG,
    PROPAGATION_CHAIN_JOINT_LAW_VERSION, PROPAGATION_CHAIN_LAW_TAG, PROPAGATION_CHAIN_LAW_VERSION,
    PROPAGATION_CHAIN_TAG, PropagationChainDraftWire, PropagationChainRecordWire, operator_class,
    parse, stage_op,
};

/// [`CanonicalWriter::ordered_items`] for a writer that can fail: the first error stops the
/// writing of later items and is returned.
fn try_ordered_items<T>(
    writer: &mut CanonicalWriter,
    items: &[T],
    mut write: impl FnMut(&mut CanonicalWriter, &T) -> Result<(), Error>,
) -> Result<(), Error> {
    let mut outcome = Ok(());
    writer.ordered_items(items, |writer, item| {
        if outcome.is_ok() {
            outcome = write(writer, item);
        }
    });
    outcome
}

fn write_factors(writer: &mut CanonicalWriter, factors: &[ChainFactorWire]) -> Result<(), Error> {
    let mut canonical: Vec<(u64, String)> = Vec::with_capacity(factors.len());
    for factor in factors {
        let kind = parse(SharedFactorKind::from_name(&factor.kind), "factor kind", &factor.kind)?;
        let tag = factor_kind_tag(kind).ok_or_else(|| {
            Error::Malformed(format!("factor kind {} has no canonical tag", factor.kind))
        })?;
        canonical.push((tag, factor.id.clone()));
    }
    writer.sorted_set(canonical, |writer, (tag, id)| {
        writer.word(*tag).text(id);
    });
    Ok(())
}

/// Canonical tag of a factor kind. Append-only. A kind added to the (non-exhaustive) enum
/// without a tag here has none, and the identity refuses it rather than giving two kinds one
/// tag.
const fn factor_kind_tag(kind: SharedFactorKind) -> Option<u64> {
    match kind {
        SharedFactorKind::Row => Some(1),
        SharedFactorKind::Cluster => Some(2),
        SharedFactorKind::Model => Some(3),
        SharedFactorKind::Parameter => Some(4),
        SharedFactorKind::Prior => Some(5),
        SharedFactorKind::Disturbance => Some(6),
        SharedFactorKind::Period => Some(7),
        _ => None,
    }
}

/// The deferred family table's declaration: its construction, rows, seed, slots, the
/// within-study blocks and the declared cross-study blocks. Slots and groups are ordered (the
/// blocks index the groups, the groups name the slots); the declared blocks are a set keyed by
/// their pair of groups (the plan refuses a repeated pair), written in pair order.
fn write_deferred(writer: &mut CanonicalWriter, deferred: &ChainDeferredTableWire) {
    writer
        .text(&deferred.construction)
        .word(deferred.rows)
        .word(deferred.seed)
        .texts(&deferred.slots)
        .ordered_items(&deferred.within_blocks, |writer, group| {
            writer.texts(group);
        });
    // Repeats stay visible: a repeated pair of groups is refused when the plan is built.
    writer.sorted_multiset(
        deferred.declared_cross.iter().collect::<Vec<&ChainDeclaredBlockWire>>(),
        |writer, block| {
            writer.word(block.first).word(block.second).words(&block.terms);
        },
    );
}

/// Identity of everything the record rests on, excluding its results.
///
/// The stream is a [`CanonicalWriter`] under [`PROPAGATION_CHAIN_TAG`]. Every
/// enum enters as its append-only numeric tag, every real as its bit pattern,
/// and the factors of a source or stage as a sorted set, so the order a caller
/// listed them in does not reach the digest.
///
/// # Errors
/// A stored name that is not one of the format's names.
pub fn propagation_chain_identity(record: &PropagationChainRecordWire) -> Result<String, Error> {
    identity_of(record, None)
}

/// Identity of a draft whose family table is bound at execution: the record's stream with the
/// table's declaration written after the sources, under its own domain
/// ([`PROPAGATION_CHAIN_DEFERRED_TAG`]).
///
/// # Errors
/// As [`propagation_chain_identity`].
pub fn propagation_chain_draft_identity(
    draft: &PropagationChainDraftWire,
) -> Result<String, Error> {
    identity_of(&draft.record, Some(&draft.deferred))
}

fn identity_of(
    record: &PropagationChainRecordWire,
    deferred: Option<&ChainDeferredTableWire>,
) -> Result<String, Error> {
    let tag = if deferred.is_some() {
        // A draft whose family table is bound at execution is another kind of object than any
        // sealed record: its identity lives in its own domain.
        PROPAGATION_CHAIN_DEFERRED_TAG
    } else if record.version == PROPAGATION_CHAIN_JOINT_LAW_VERSION {
        PROPAGATION_CHAIN_JOINT_LAW_TAG
    } else if record.version == PROPAGATION_CHAIN_ASSUMPTION_VERSION {
        PROPAGATION_CHAIN_ASSUMPTION_TAG
    } else if record.version == PROPAGATION_CHAIN_LAW_VERSION {
        PROPAGATION_CHAIN_LAW_TAG
    } else {
        PROPAGATION_CHAIN_TAG
    };
    let mut writer = CanonicalWriter::new(tag);
    writer.word(u64::from(record.version));
    let construction = parse(
        TableConstruction::from_name(&record.construction),
        "construction",
        &record.construction,
    )?;
    let reading = parse(ChainReading::from_name(&record.reading), "reading", &record.reading)?;
    writer.word(construction.tag()).word(reading.tag()).text(&record.output);
    if matches!(
        record.version,
        PROPAGATION_CHAIN_LAW_VERSION
            | PROPAGATION_CHAIN_ASSUMPTION_VERSION
            | PROPAGATION_CHAIN_JOINT_LAW_VERSION
    ) {
        if let Some(wire) = &record.output_quantity {
            let quantity: ScientificQuantity = wire
                .clone()
                .try_into()
                .map_err(|message| Error::Malformed(format!("output quantity: {message}")))?;
            writer.word(1).text(&quantity.canonical_identity());
        } else {
            writer.word(0);
        }
    }
    if record.version == PROPAGATION_CHAIN_JOINT_LAW_VERSION {
        try_ordered_items(&mut writer, &record.joint_outputs, |writer, output| {
            let quantity: ScientificQuantity =
                output.quantity.clone().try_into().map_err(|message| {
                    Error::Malformed(format!("joint output quantity: {message}"))
                })?;
            writer.text(&output.stage).text(&quantity.canonical_identity());
            Ok(())
        })?;
    }
    try_ordered_items(&mut writer, &record.sources, |writer, source| {
        let representation = parse(
            Representation::from_name(&source.representation),
            "representation",
            &source.representation,
        )?;
        let meaning = match &source.meaning {
            Some(name) => Some(parse(LawMeaning::from_name(name), "law meaning", name)?.tag()),
            None => None,
        };
        writer
            .text(&source.id)
            .word(representation.tag())
            .opt_word(meaning)
            .opt_text(source.alignment.as_deref())
            .word(u64::from(source.complete_disclosure));
        write_factors(writer, &source.factors)?;
        writer.words(&source.values);
        Ok(())
    })?;
    if let Some(deferred) = deferred {
        write_deferred(&mut writer, deferred);
    }
    try_ordered_items(&mut writer, &record.stages, |writer, stage| {
        let kind = parse(StageKind::from_name(&stage.kind), "stage kind", &stage.kind)?;
        writer
            .text(&stage.id)
            .word(kind.tag())
            .word(operator_class(&stage.op).tag())
            .texts(&stage.inputs);
        write_factors(writer, &stage.own_factors)?;
        stage_op(&stage.op)?.encode(writer);
        writer.opt_word(stage.decision_reference);
        Ok(())
    })?;
    writer.ordered_items(&record.changes, |writer, change| match change {
        ChainChangeWire::Withdraw { source } => {
            writer.word(1).text(source);
        }
        ChainChangeWire::Reweight { source, log_weights } => {
            writer.word(2).text(source).words(log_weights);
        }
    });
    writer.text(&record.label);
    Ok(writer.finish_hex())
}
