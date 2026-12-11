from antecedent import provider_callbacks as pc
from antecedent.joint_distribution import ScientificQuantity
from antecedent.outcomes import require_success

# Declare what your function computes, who stands behind it and how it can be replayed.
identity = pc.ProviderIdentity("lab", "gaussian", "1.0", "snap-1", "req-1")
outcome = ScientificQuantity.of(
    "outcome", "systolic", units="mmHg", population="trial", regime="do(a=1)"
)
declaration = pc.CallbackDeclaration(
    "gaussian_law",
    "law",
    identity,
    outcome,
    "estimand:outcome_law",
    "interventional_predictive",
    pc.Support.real(),
    operations=("mean",),
    dependencies=pc.Dependencies.complete(
        [pc.Dependency("model", "parameters", "mu=2")]
    ),
    replay=pc.Replay.deterministic_pure(),
    trust=pc.Trust.externally_attested("lab"),
    evidence=(),
)
provider = pc.FunctionProvider(identity, lambda query, context: pc.Output.mean(2.0))

session = pc.CallbackSession()
result = require_success(
    session.execute(provider, declaration, pc.Request(pc.Query.mean()))
)
print(result.output.values, result.standing)
assert result.output.values == (2.0,)
assert result.invocations == 1
