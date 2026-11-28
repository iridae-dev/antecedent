"""Verify the exact live admission and retained result for learned transport."""

import re

from _rust_source import lex
from rust_execution_transport_preparations import _local, _normalize

_TRIAL = "crates/antecedent/src/analysis/learned_trial.rs"
_CONTINUOUS = "crates/antecedent/src/analysis/learned_continuous.rs"

_TRIAL_UNITS = {
    "TRIAL_POINT": "transport.learned_trial_aipw.point",
    "TRIAL_BOOTSTRAP": "transport.learned_trial_aipw.bootstrap",
}
_CONTINUOUS_UNITS = {
    "CONTINUOUS_POINT": "transport.learned_continuous_trial",
    "CONTINUOUS_ANALYTIC": "transport.learned_continuous_trial.analytic_interval",
    "CONTINUOUS_BOOTSTRAP": "transport.learned_continuous_trial.bootstrap_interval",
}
_TRIAL_ENTRIES = {
    "estimate": "fit_with_publication(ctx,self.state.options.bootstrap!=0,||self.fit_retained(ctx))",
    "refresh": "letcandidate=self.bind_snapshot(input,ctx)?;"
    "fit_with_publication(ctx,candidate.state.options.bootstrap!=0,||{"
    "letresult=candidate.fit_retained(ctx)?;*self=candidate;Ok(result)})",
}


def _gate(unit):
    return (
        f"letpublication=begin_publication(Some(ctx),&SupportKey::Unit({unit}),{unit}.as_str())"
        ".map_err(learned_transport_refusal)?;"
    )


_CONTINUOUS_ENTRIES = {
    "estimate": _gate("CONTINUOUS_POINT")
    + "publication.finish(self.fit_artifact(ctx,CONTINUOUS_POINT,antecedent_estimate::estimate_learned_continuous))",
    "interval": _gate("CONTINUOUS_ANALYTIC")
    + "letresult=self.fit_artifact(ctx,CONTINUOUS_ANALYTIC,antecedent_estimate::learned_continuous::"
    "estimate_learned_continuous_analytic_interval)?;publication.returned_interval(\"\");Ok(result)",
    "bootstrap_interval": 'antecedent_estimate::refuse_cancelled(ctx,"").map_err(estimate_err)?;'
    + _gate("CONTINUOUS_BOOTSTRAP")
    + "letmutctx=ctx.clone();ctx.rng=antecedent_core::RngFactory::from_seed(self.seed);"
    "letrun=antecedent_estimate::learned_continuous_interval_internal("
    "&self.identification,&self.input,&self.options,&ctx).map_err(estimate_err)?;"
    "letcalibration=bootstrap_interval_slot(run.interval.is_some(),self.options.coverage_level,"
    "self.input.outcome.len()asu64,run.replicates.len());"
    "ifrun.interval.is_some(){publication.returned_interval(antecedent_estimate::PERCENTILE_BOOTSTRAP);}"
    "else{publication.returned();}Ok(LearnedContinuousBootstrapInterval{run,calibration})",
}
_TRIAL_FIT = (
    "letmutctx=ctx.clone();ctx.rng=antecedent_core::RngFactory::from_seed(self.state.seed);"
    "letresult=antecedent_estimate::estimate_trial_aipw(&self.state.identification,&self.state.input,"
    "&self.state.options,&ctx).map_err(err)?;"
    "letwire=LearnedTrialWire{version:1,graph:antecedent_io::admg_to_wire(self.state.diagram.causal_graph())?,"
    "selections:self.state.diagram.selection_targets().iter().map(|v|v.raw()).collect(),"
    "query:antecedent_io::query_wire::transport_query_to_wire(&self.state.query)?,"
    "input:(*self.state.input).clone(),options:self.state.options,seed:self.state.seed,result};"
    "letidentity=wire.identity()?;Ok(LearnedTrialResult{wire,identity})"
)
_CONTINUOUS_FIT = (
    "letmutctx=ctx.clone();ctx.rng=antecedent_core::RngFactory::from_seed(self.seed);"
    "letresult=fit(&self.identification,&self.input,&self.options,&ctx).map_err(estimate_err)?;"
    "letwire=LearnedContinuousArtifactWire::checked(LearnedContinuousArtifactInput{"
    "graph:self.diagram.causal_graph(),selections:self.diagram.selection_targets().iter().map(|v|v.raw()).collect(),"
    "query:&self.query,variable_names:&self.variable_names,identification:&self.identification,input:&self.input,"
    "options:&self.options,seed:self.seed,result:&result})?;"
    "letidentity=wire.identity()?;Ok(LearnedContinuousResult{wire,identity,publication_unit:Some(unit)})"
)


def _units(root, source, expected):
    text = lex((root / source).read_text(encoding="utf-8")).kept
    found = dict(re.findall(r'^const\s+(\w+):\s*UnitId\s*=\s*UnitId::new\("([^"\n]+)"\);', text, re.M))
    return found == expected and (
        "usecrate::support::unit::{SupportKey,UnitId,begin_publication};" in _normalize(text)
    )


def _trial_output(root):
    return (
        _units(root, _TRIAL, _TRIAL_UNITS)
        and _normalize(_local(root, _TRIAL, "fit_retained")) == _TRIAL_FIT
        and _normalize(_local(root, _TRIAL, "fit_with_publication")) == (
            "ifbootstrap{" + _gate("TRIAL_BOOTSTRAP") + "letresult=fit()?;"
            "ifresult.wire.result.interval.is_some(){publication.returned_interval(antecedent_estimate::PERCENTILE_BOOTSTRAP);}"
            "else{publication.returned();}Ok(result)}else{" + _gate("TRIAL_POINT") + "publication.finish(fit())}"
        )
    )


def _continuous_output(root, method):
    if not _units(root, _CONTINUOUS, _CONTINUOUS_UNITS):
        return False
    if method == "bootstrap_interval":
        return _normalize(_local(root, _CONTINUOUS, "bootstrap_interval_slot")) == (
            "ifreported{antecedent_io_core::calibration::capability_interval_slot(CONTINUOUS_BOOTSTRAP.as_str(),"
            "&bootstrap_interval_basis(level,row_count,replicates))}"
            "else{antecedent_io_core::contract_section::CalibrationSlotWire::not_measured("
            "antecedent_io_core::calibration::NO_INTERVAL_REPORTED)}"
        )
    return _normalize(_local(root, _CONTINUOUS, "fit_artifact")) == _CONTINUOUS_FIT


def classify_learned_transport(root, fn, definition, body):
    """Prove one live result's exact support admission and successful return."""
    source, owner, name = definition.source, fn.impl_owner, fn.name
    text = _normalize(body)
    if (source, owner) == (_TRIAL, "antecedent::PreparedStudy<antecedent::LearnedTrialState>"):
        proven = text == _TRIAL_ENTRIES.get(name) and _trial_output(root)
    elif (source, owner) == (_CONTINUOUS, "antecedent::PreparedLearnedContinuous"):
        proven = text == _CONTINUOUS_ENTRIES.get(name) and _continuous_output(root, name)
        if proven and name == "interval":
            proven = 'publication.returned_interval("analytic_se")' in lex(definition.text(root)).kept
    else:
        return None
    if proven:
        return dict(disposition="computed", source=source,
                    witness="Admits the exact learned transport product before fitting and publishes only the returned result")
    return None
