//! The theorem-scoped capability matrix of cross-world execution.
//!
//! Each row names one quantity class, model class, conditioning, intervention
//! kind, population, history and evidence combination, and whether it is
//! executed here, keeps its own theorem-scoped route, or is not supported. A request
//! outside every executed row is a **scientific** refusal that names the
//! unmet dimension and the declaration that would open it; it is never a cache
//! miss. No row is listed here: each executor declares the queries it serves
//! (`FiniteScmExecutor::SERVES`, `TemporalExecutor::SERVES` and the transported
//! path-specific route's `SERVES`), and each unsupported row is an
//! [`UnsupportedRow`]. Python reads them through the native binding.
//!
//! The matrix does not decide whether draws may be paired: a row only records
//! that a coupling is required. The pairing decision is the one joint-law rule
//! (`antecedent_contract::check_propagation`), applied by the executor.
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::transported_gate::TransportedCounterfactualPrerequisites;

/// The class of cross-world quantity.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum QuantityClass {
    /// A counterfactual probability or mean contrast within the worlds' own
    /// marginals (no cross-world event).
    CounterfactualMarginal,
    /// A probability of an event over several worlds (needs the joint law).
    CounterfactualJoint,
    /// A natural or path-specific contrast (a world reads a mediator from
    /// another world).
    NaturalPathSpecific,
    /// A fixed-population temporal counterfactual over named action histories.
    Temporal,
    /// A cross-world quantity in a target population other than the one the
    /// mechanisms were declared for.
    TransportedCrossWorld,
}

impl QuantityClass {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::CounterfactualMarginal => "counterfactual_marginal",
            Self::CounterfactualJoint => "counterfactual_joint",
            Self::NaturalPathSpecific => "natural_path_specific",
            Self::Temporal => "temporal",
            Self::TransportedCrossWorld => "transported_cross_world",
        }
    }
}

/// The structural-model class.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ModelClass {
    /// A static Markovian SCM over finite variables with finite independent
    /// exogenous terms.
    FiniteMarkovianScm,
    /// A fully declared static SCM over finite variables in which an exogenous
    /// term feeds several endogenous variables (a shared term). Every mechanism
    /// and every exogenous law is declared, so the counterfactual is enumerated.
    FiniteSharedExogenousScm,
    /// The fixed two-slice additive-noise linear-Gaussian temporal SCM.
    AdditiveLinearTwoSlice,
    /// The static additive linear SCM of the transported path-specific route.
    AdditiveLinearStaticTransported,
    /// Latent confounding whose mechanisms and exogenous law are not declared
    /// (they would have to be identified or fitted from observational data).
    SemiMarkovian,
    /// A nonparametric model over an ADMG with no declared mechanisms.
    NonparametricAdmg,
}

impl ModelClass {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::FiniteMarkovianScm => "finite_markovian_scm",
            Self::FiniteSharedExogenousScm => "finite_shared_exogenous_scm",
            Self::AdditiveLinearTwoSlice => "additive_linear_two_slice",
            Self::AdditiveLinearStaticTransported => "additive_linear_static_transported",
            Self::SemiMarkovian => "semi_markovian",
            Self::NonparametricAdmg => "nonparametric_admg",
        }
    }
}

/// Whether the quantity conditions on factual evidence.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum ConditioningKind {
    /// No factual evidence: the prior counterfactual.
    NoEvidence,
    /// Per-unit factual evidence (abduction).
    FactualEvidence,
}

/// The kind of intervention defining a world.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum InterventionKind {
    /// Hard `do(V = v)`.
    Hard,
    /// A stochastic, soft or policy intervention.
    Soft,
}

/// Population scope.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum PopulationKind {
    /// The population the mechanisms were declared for.
    Single,
    /// A different target population.
    Transported,
}

/// History scope.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum HistoryKind {
    /// A static model: no history.
    NoHistory,
    /// One fixed-population two-slice history.
    FixedPopulationTwoSlice,
    /// Factual evidence gathered under a history or regime other than the one
    /// the mechanisms were declared for.
    Incompatible,
}

/// Where the mechanisms come from.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum EvidenceKind {
    /// Mechanisms declared by the caller (not fitted here).
    DeclaredMechanisms,
    /// A fitted mechanism identity supplied with its coefficients.
    SuppliedFittedIdentity,
    /// Data from which the mechanisms would be fitted by this route.
    DataToFit,
}

/// The coupling a row requires between worlds.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum CouplingKind {
    /// No cross-world event: the marginals of each world suffice.
    NotRequired,
    /// One shared abduced exogenous term per unit, read by every world.
    SharedAbducedExogenous,
}

impl ConditioningKind {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::NoEvidence => "no_evidence",
            Self::FactualEvidence => "factual_evidence",
        }
    }
}

impl PopulationKind {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Transported => "transported",
        }
    }
}

impl HistoryKind {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::NoHistory => "no_history",
            Self::FixedPopulationTwoSlice => "fixed_population_two_slice",
            Self::Incompatible => "incompatible",
        }
    }
}

impl EvidenceKind {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::DeclaredMechanisms => "declared_mechanisms",
            Self::SuppliedFittedIdentity => "supplied_fitted_identity",
            Self::DataToFit => "data_to_fit",
        }
    }
}

impl CouplingKind {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::NotRequired => "not_required",
            Self::SharedAbducedExogenous => "shared_abduced_exogenous",
        }
    }
}

/// What a row is.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub enum CapabilityStatus {
    /// Executed by cross-world selective execution.
    Executed,
    /// Executed by its own existing theorem-scoped route; selective execution
    /// does not run it and does not widen its boundary.
    ExistingTheoremRoute,
    /// Not supported, with a typed refusal and the prerequisites that would support it.
    NotSupported,
}

impl CapabilityStatus {
    /// Stable `snake_case` name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Executed => "executed",
            Self::ExistingTheoremRoute => "existing_theorem_route",
            Self::NotSupported => "not_supported",
        }
    }
}

/// One row of the matrix.
#[derive(Clone, Copy, Debug)]
pub struct MatrixRow {
    /// Stable row identity.
    pub id: &'static str,
    /// Quantity class.
    pub quantity: QuantityClass,
    /// Model class.
    pub model: ModelClass,
    /// Allowed conditioning.
    pub conditioning: &'static [ConditioningKind],
    /// Allowed history.
    pub history: &'static [HistoryKind],
    /// Allowed evidence source.
    pub evidence: &'static [EvidenceKind],
    /// Population scope.
    pub population: PopulationKind,
    /// Coupling the row requires.
    pub coupling: CouplingKind,
    /// Status.
    pub status: CapabilityStatus,
    /// The route that executes the row, or the refusal's subject for a unsupported row.
    pub route: &'static str,
    /// The theorem or assumption set the row is scoped to.
    pub theorem: &'static str,
    /// Reason code of the refusal a unsupported row returns.
    pub refusal_code: Option<&'static str>,
    /// Detail of the refusal a unsupported row returns.
    pub refusal_detail: Option<&'static str>,
    /// What would open the row.
    pub remedy: &'static str,
}

impl MatrixRow {
    /// Whether the row needs one shared exogenous term across worlds.
    #[must_use]
    pub const fn needs_shared_exogenous(&self) -> bool {
        matches!(self.coupling, CouplingKind::SharedAbducedExogenous)
    }
}

/// The route of a cross-world executor: the path of the type or function that executes its rows.
///
/// The item is named, not spelled: an executor renamed or moved without its declaration fails to
/// compile.
macro_rules! executor_route {
    (type $item:ident) => {{
        const _: ::core::marker::PhantomData<$item> = ::core::marker::PhantomData;
        concat!(module_path!(), "::", stringify!($item))
    }};
    (fn $item:ident) => {{
        const _: () = {
            let _ = $item;
        };
        concat!(module_path!(), "::", stringify!($item))
    }};
}
pub(crate) use executor_route;

/// A cross-world request no executor serves, refused with its own reason.
///
/// Each refusal is a scientific statement (the theorem that is missing and what would supply it),
/// with its detail registered in `contract/reason_details.toml`.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[non_exhaustive]
pub enum UnsupportedRow {
    /// Cross-world execution in a target population other than the declared one.
    TransportedCrossWorld,
    /// Latent confounding whose mechanisms and exogenous law are not declared.
    SemiMarkovian,
    /// A nonparametric ADMG with no declared mechanisms.
    NonparametricAdmg,
    /// Factual evidence from a history other than the declared one.
    IncompatibleHistory,
    /// A stochastic, soft or policy intervention.
    SoftIntervention,
    /// Mechanisms to be fitted from data.
    FitFromData,
}

impl UnsupportedRow {
    /// Every unsupported row, in the order [`decide`] checks them.
    pub const ALL: [Self; 6] = [
        Self::TransportedCrossWorld,
        Self::SemiMarkovian,
        Self::NonparametricAdmg,
        Self::IncompatibleHistory,
        Self::SoftIntervention,
        Self::FitFromData,
    ];

    /// Whether `request` falls in this row.
    #[must_use]
    pub fn refuses(self, request: &MatrixRequest) -> bool {
        match self {
            Self::TransportedCrossWorld => request.population == PopulationKind::Transported,
            Self::SemiMarkovian => request.model == ModelClass::SemiMarkovian,
            Self::NonparametricAdmg => request.model == ModelClass::NonparametricAdmg,
            Self::IncompatibleHistory => request.history == HistoryKind::Incompatible,
            Self::SoftIntervention => request.interventions == InterventionKind::Soft,
            Self::FitFromData => request.evidence == EvidenceKind::DataToFit,
        }
    }

    /// The row of the matrix this refusal states.
    #[must_use]
    #[allow(
        clippy::too_many_lines,
        reason = "The match is the published coordinate table for all selective refusals."
    )]
    pub const fn row(self) -> MatrixRow {
        use antecedent_core::reason_details::cross_world_execution as detail;
        let (id, quantity, model, population, coupling) = match self {
            Self::TransportedCrossWorld => (
                "transported.cross_world_execution",
                QuantityClass::TransportedCrossWorld,
                ModelClass::FiniteMarkovianScm,
                PopulationKind::Transported,
                CouplingKind::SharedAbducedExogenous,
            ),
            Self::SemiMarkovian => (
                "model.semi_markovian",
                QuantityClass::CounterfactualJoint,
                ModelClass::SemiMarkovian,
                PopulationKind::Single,
                CouplingKind::SharedAbducedExogenous,
            ),
            Self::NonparametricAdmg => (
                "model.nonparametric_admg",
                QuantityClass::CounterfactualJoint,
                ModelClass::NonparametricAdmg,
                PopulationKind::Single,
                CouplingKind::SharedAbducedExogenous,
            ),
            Self::IncompatibleHistory => (
                "history.incompatible",
                QuantityClass::Temporal,
                ModelClass::AdditiveLinearTwoSlice,
                PopulationKind::Single,
                CouplingKind::SharedAbducedExogenous,
            ),
            Self::SoftIntervention => (
                "intervention.soft",
                QuantityClass::CounterfactualMarginal,
                ModelClass::FiniteMarkovianScm,
                PopulationKind::Single,
                CouplingKind::NotRequired,
            ),
            Self::FitFromData => (
                "evidence.fit_from_data",
                QuantityClass::CounterfactualMarginal,
                ModelClass::FiniteMarkovianScm,
                PopulationKind::Single,
                CouplingKind::NotRequired,
            ),
        };
        let (theorem, code, refusal, remedy) = match self {
            Self::TransportedCrossWorld => (
                "No joint theorem composes a transport support with factual abduction in a \
target population: a transport identification supplies no abduction, shared-noise or per-world \
receipts, and abduction in the source population is not abduction of a target unit.",
                antecedent_core::reason_code!("route_not_supported"),
                detail::NO_TRANSPORTED_ROW_DERIVATION,
                "supply a transport support for the quantity, a fixed-population cross-world \
support, and the cross-population invariance of the exogenous law with target-population \
factual evidence; the static additive linear case has its own theorem-scoped route",
            ),
            Self::SemiMarkovian => (
                "Latent confounding whose mechanisms and exogenous law are not declared, or are \
to be fitted from observational data, does not identify a cross-world joint law; the same \
shared exogenous term is executed when every mechanism and law is declared.",
                antecedent_core::reason_code!("cross_world_not_identified"),
                detail::LATENT_CONFOUNDING_NOT_IDENTIFIED,
                "declare every mechanism and the finite law of every exogenous term (a fully \
declared finite SCM may share an exogenous term between mechanisms), or use an identification \
route that accepts the latent structure",
            ),
            Self::NonparametricAdmg => (
                "A cross-world joint law is not identified by a graph alone; mechanisms and \
a noise law must be declared.",
                antecedent_core::reason_code!("cross_world_not_identified"),
                detail::MECHANISMS_NOT_DECLARED,
                "declare the mechanisms and the exogenous law (a fully declared finite SCM or the \
two-slice additive linear model), or ask an interventional rather than a cross-world question",
            ),
            Self::IncompatibleHistory => (
                "Mechanisms hold for the history or regime they were declared under; factual \
evidence from another history needs a new compatibility and identification check.",
                antecedent_core::reason_code!("route_not_supported"),
                detail::INCOMPATIBLE_HISTORY,
                "declare the mechanisms for the history the evidence was gathered under, or \
establish and supply the invariance of the mechanisms across the two histories",
            ),
            Self::SoftIntervention => (
                "Worlds are defined by hard interventions; a stochastic or policy intervention \
adds a randomization law whose coupling across worlds is not declared.",
                antecedent_core::reason_code!("route_not_supported"),
                detail::SOFT_INTERVENTION,
                "express each world as hard interventions, or declare the intervention's own \
exogenous term as part of the SCM",
            ),
            Self::FitFromData => (
                "A finite SCM's exogenous law is not identified from observational data alone \
(response-type mass is partially identified); fitting it needs declared constraints.",
                antecedent_core::reason_code!("route_not_supported"),
                detail::FINITE_FITTING_NOT_EXECUTED,
                "declare the mechanisms and the exogenous law, or use the partial-identification \
route that returns bounds on the counterfactual",
            ),
        };
        MatrixRow {
            id,
            quantity,
            model,
            conditioning: &[],
            history: &[],
            evidence: &[],
            population,
            coupling,
            status: CapabilityStatus::NotSupported,
            route: "none",
            theorem,
            refusal_code: Some(code),
            refusal_detail: Some(refusal),
            remedy,
        }
    }

    /// The refusal of a request in this row.
    #[must_use]
    pub fn refusal(self) -> MatrixRefusal {
        let row = self.row();
        MatrixRefusal {
            code: row.refusal_code.unwrap_or(antecedent_core::reason_code!("route_not_supported")),
            detail: row.refusal_detail.unwrap_or(
                antecedent_core::reason_details::cross_world_execution::CELL_NOT_IN_MATRIX,
            ),
            subject: row.id,
            remedy: row.remedy,
            missing: Vec::new(),
        }
    }
}

/// The rows each executor declares it serves, then the unsupported rows.
const DECLARED: [&[MatrixRow]; 4] = [
    &super::FiniteScmExecutor::SERVES,
    &crate::temporal_cross_world::staged::TemporalExecutor::SERVES,
    &crate::transported_path_specific::SERVES,
    &UNSUPPORTED_ROWS,
];

const UNSUPPORTED_ROWS: [MatrixRow; 6] = {
    let mut out = [UnsupportedRow::ALL[0].row(); 6];
    let mut i = 1;
    while i < out.len() {
        out[i] = UnsupportedRow::ALL[i].row();
        i += 1;
    }
    out
};

const ROW_COUNT: usize = {
    let mut count = 0;
    let mut i = 0;
    while i < DECLARED.len() {
        count += DECLARED[i].len();
        i += 1;
    }
    count
};

/// Whether a row predates the shared-exogenous-term model class (it is in [`ROWS`]).
const fn is_released(row: &MatrixRow) -> bool {
    !matches!(row.model, ModelClass::FiniteSharedExogenousScm)
}

/// Every declared row: the released rows first, then the rest, each in declaration order, so
/// [`ROWS`] is a prefix of [`rows`].
static ALL_ROWS: [MatrixRow; ROW_COUNT] = {
    let mut out = [UNSUPPORTED_ROWS[0]; ROW_COUNT];
    let mut next = 0;
    let mut pass = 0;
    while pass < 2 {
        let mut group = 0;
        while group < DECLARED.len() {
            let mut i = 0;
            while i < DECLARED[group].len() {
                let row = DECLARED[group][i];
                if is_released(&row) == (pass == 0) {
                    out[next] = row;
                    next += 1;
                }
                i += 1;
            }
            group += 1;
        }
        pass += 1;
    }
    out
};

const RELEASED_COUNT: usize = {
    let mut count = 0;
    let mut i = 0;
    while i < ROW_COUNT {
        if is_released(&ALL_ROWS[i]) {
            count += 1;
        }
        i += 1;
    }
    count
};

/// The rows that predate the shared-exogenous-term model class, in their fixed order.
///
/// New rows are appended to the full matrix ([`rows`]); this array keeps its released length
/// so existing code that names it keeps compiling.
pub static ROWS: [MatrixRow; 11] = {
    assert!(RELEASED_COUNT == 11, "the released rows keep their length");
    let mut out = [ALL_ROWS[0]; 11];
    let mut i = 1;
    while i < 11 {
        out[i] = ALL_ROWS[i];
        i += 1;
    }
    out
};

/// Every row of the matrix.
#[must_use]
pub fn rows() -> &'static [MatrixRow] {
    &ALL_ROWS
}

/// One request's coordinates in the matrix.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MatrixRequest {
    /// Quantity class.
    pub quantity: QuantityClass,
    /// Model class.
    pub model: ModelClass,
    /// Conditioning.
    pub conditioning: ConditioningKind,
    /// Intervention kind.
    pub interventions: InterventionKind,
    /// Population scope.
    pub population: PopulationKind,
    /// History scope.
    pub history: HistoryKind,
    /// Evidence source.
    pub evidence: EvidenceKind,
}

/// The refusal of a request outside every executed row.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MatrixRefusal {
    /// Registered reason code.
    pub code: &'static str,
    /// Namespaced detail.
    pub detail: &'static str,
    /// The matrix row (or dimension) the refusal is about.
    pub subject: &'static str,
    /// What would open the request.
    pub remedy: &'static str,
    /// Named unmet prerequisites.
    pub missing: Vec<String>,
}

/// A supported row or a typed refusal.
pub type MatrixDecision = Result<&'static MatrixRow, MatrixRefusal>;

fn transported_refusal() -> MatrixRefusal {
    let prerequisites = TransportedCounterfactualPrerequisites {
        fixed_population_support: true,
        ..TransportedCounterfactualPrerequisites::default()
    };
    let mut missing: Vec<String> =
        prerequisites.missing_gates().iter().map(|g| g.name().to_owned()).collect();
    missing.push("target_population_abduction_receipt".to_owned());
    missing.push("shared_exogenous_invariance_across_populations".to_owned());
    MatrixRefusal { missing, ..UnsupportedRow::TransportedCrossWorld.refusal() }
}

/// Decide a request against the matrix.
///
/// # Errors
/// A [`MatrixRefusal`] naming the unsupported row or the first dimension no
/// executed row admits.
pub fn decide(request: &MatrixRequest) -> MatrixDecision {
    if request.population == PopulationKind::Transported {
        let own = ALL_ROWS.iter().find(|r| {
            r.status == CapabilityStatus::ExistingTheoremRoute
                && r.quantity == request.quantity
                && r.model == request.model
        });
        return own.ok_or_else(transported_refusal);
    }
    if let Some(unsupported) =
        UnsupportedRow::ALL.into_iter().find(|unsupported| unsupported.refuses(request))
    {
        return Err(unsupported.refusal());
    }
    let candidates = || {
        ALL_ROWS.iter().filter(|r| {
            r.status == CapabilityStatus::Executed
                && r.quantity == request.quantity
                && r.model == request.model
        })
    };
    let Some(row) = candidates().find(|r| {
        r.conditioning.contains(&request.conditioning)
            && r.history.contains(&request.history)
            && r.evidence.contains(&request.evidence)
    }) else {
        let subject = candidates().next().map_or("matrix", |r| r.id);
        return Err(MatrixRefusal {
            code: antecedent_core::reason_code!("route_not_supported"),
            detail: antecedent_core::reason_details::cross_world_execution::CELL_NOT_IN_MATRIX,
            subject,
            remedy: "the quantity, model, conditioning, history and evidence source must match \
an executed row of the capability matrix",
            missing: Vec::new(),
        });
    };
    Ok(row)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finite(quantity: QuantityClass) -> MatrixRequest {
        MatrixRequest {
            quantity,
            model: ModelClass::FiniteMarkovianScm,
            conditioning: ConditioningKind::FactualEvidence,
            interventions: InterventionKind::Hard,
            population: PopulationKind::Single,
            history: HistoryKind::NoHistory,
            evidence: EvidenceKind::DeclaredMechanisms,
        }
    }

    #[test]
    fn row_ids_are_unique_and_unsupported_rows_carry_a_refusal() {
        let mut ids: Vec<_> = ALL_ROWS.iter().map(|r| r.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), ALL_ROWS.len());
        for row in &ALL_ROWS {
            let closed = row.status == CapabilityStatus::NotSupported;
            assert_eq!(row.refusal_code.is_some(), closed, "{}", row.id);
            assert_eq!(row.refusal_detail.is_some(), closed, "{}", row.id);
            assert_eq!(!row.remedy.is_empty(), closed, "{}", row.id);
        }
    }

    #[test]
    fn executed_rows_are_the_executor_declarations_and_refusals_are_typed() {
        let declared: Vec<&str> =
            DECLARED.iter().flat_map(|rows| rows.iter().map(|r| r.id)).collect();
        let listed: Vec<&str> = ALL_ROWS.iter().map(|r| r.id).collect();
        assert_eq!(declared.len(), listed.len());
        for id in &declared {
            assert!(listed.contains(id), "{id}");
        }
        assert_eq!(
            &ALL_ROWS[..ROWS.len()].iter().map(|r| r.id).collect::<Vec<_>>(),
            &ROWS.iter().map(|r| r.id).collect::<Vec<_>>()
        );
        for row in &ALL_ROWS {
            let executed = row.status != CapabilityStatus::NotSupported;
            assert_eq!(row.route != "none", executed, "{}", row.id);
        }
        for unsupported in UnsupportedRow::ALL {
            let refusal = unsupported.refusal();
            assert_eq!(refusal.subject, unsupported.row().id);
            assert_eq!(Some(refusal.detail), unsupported.row().refusal_detail);
        }
    }

    #[test]
    fn executed_cells_resolve_and_every_unsupported_cell_names_its_row() {
        let row = decide(&finite(QuantityClass::NaturalPathSpecific)).unwrap();
        assert_eq!(row.id, "natural_path_specific.finite_markovian_scm");
        assert!(row.needs_shared_exogenous());
        let marginal = decide(&finite(QuantityClass::CounterfactualMarginal)).unwrap();
        assert!(!marginal.needs_shared_exogenous());

        let shared = MatrixRequest {
            model: ModelClass::FiniteSharedExogenousScm,
            ..finite(QuantityClass::CounterfactualJoint)
        };
        assert_eq!(decide(&shared).unwrap().id, "counterfactual.finite_shared_exogenous_scm.joint");

        let semi = MatrixRequest {
            model: ModelClass::SemiMarkovian,
            ..finite(QuantityClass::CounterfactualJoint)
        };
        let refused = decide(&semi).unwrap_err();
        assert_eq!(refused.code, "cross_world_not_identified");
        assert_eq!(
            refused.detail,
            antecedent_core::reason_details::cross_world_execution::LATENT_CONFOUNDING_NOT_IDENTIFIED
        );

        let history =
            MatrixRequest { history: HistoryKind::Incompatible, ..finite(QuantityClass::Temporal) };
        assert_eq!(
            decide(&history).unwrap_err().detail,
            antecedent_core::reason_details::cross_world_execution::INCOMPATIBLE_HISTORY
        );

        let soft = MatrixRequest {
            interventions: InterventionKind::Soft,
            ..finite(QuantityClass::CounterfactualMarginal)
        };
        assert_eq!(
            decide(&soft).unwrap_err().detail,
            antecedent_core::reason_details::cross_world_execution::SOFT_INTERVENTION
        );

        let fit = MatrixRequest {
            evidence: EvidenceKind::DataToFit,
            ..finite(QuantityClass::CounterfactualMarginal)
        };
        assert_eq!(
            decide(&fit).unwrap_err().detail,
            antecedent_core::reason_details::cross_world_execution::FINITE_FITTING_NOT_EXECUTED
        );

        // A temporal quantity on a finite SCM is not a row.
        let mismatch = decide(&finite(QuantityClass::Temporal)).unwrap_err();
        assert_eq!(
            mismatch.detail,
            antecedent_core::reason_details::cross_world_execution::CELL_NOT_IN_MATRIX
        );
    }

    #[test]
    fn a_transported_request_names_every_unmet_prerequisite() {
        let request = MatrixRequest {
            population: PopulationKind::Transported,
            ..finite(QuantityClass::TransportedCrossWorld)
        };
        let refused = decide(&request).unwrap_err();
        assert_eq!(refused.code, "route_not_supported");
        assert_eq!(
            refused.detail,
            antecedent_core::reason_details::cross_world_execution::NO_TRANSPORTED_ROW_DERIVATION
        );
        for gate in [
            "transport_support_missing",
            "cross_population_assumptions_missing",
            "target_population_abduction_receipt",
            "shared_exogenous_invariance_across_populations",
        ] {
            assert!(refused.missing.iter().any(|m| m == gate), "{gate} in {:?}", refused.missing);
        }
        // The static additive linear case keeps its own theorem-scoped route.
        let own = MatrixRequest {
            model: ModelClass::AdditiveLinearStaticTransported,
            conditioning: ConditioningKind::NoEvidence,
            evidence: EvidenceKind::SuppliedFittedIdentity,
            ..request
        };
        assert_eq!(decide(&own).unwrap().status, CapabilityStatus::ExistingTheoremRoute);
    }
}
