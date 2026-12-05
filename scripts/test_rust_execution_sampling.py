import unittest
from types import SimpleNamespace

from _repo import REPO_ROOT
from rust_execution_sampling import _SOURCE, classify_sampling
from test_evidence import rust_items


class SamplingPublicationTests(unittest.TestCase):
    def classify(self, name, change=lambda body: body):
        masked, items = rust_items(REPO_ROOT / _SOURCE)
        item = next(it for it in items if it.kind == "fn" and it.name == name)
        body = masked.skeleton[item.body[0] + 1:item.body[1] - 1]
        fn = SimpleNamespace(
            name=name,
            ret="core::result::Result<antecedent::analysis::sampling_assumption_union::"
                "CompiledStratifiedClusterSamplingAssumptionUnion, SamplingAssumptionUnionError>",
        )
        definition = SimpleNamespace(source=_SOURCE, source_sha256=None)
        return classify_sampling(REPO_ROOT, fn, definition, change(body))

    def test_preparation_requires_the_exact_resampling_family(self):
        name = "compile_stratified_cluster_sampling_assumption_union"
        self.assertEqual(self.classify(name)["disposition"], "prepared")
        self.assertIsNone(self.classify(name, lambda text: text.replace(
            "cell: ProgramCell::StratifiedClusterSamplingAssumptionUnion",
            "cell: ProgramCell::ClusterSamplingAssumptionUnion",
        )))

    def test_archive_replay_requires_external_identity_and_success_digest(self):
        name = "consume_stratified_cluster_sampling_assumption_union"
        self.assertEqual(self.classify(name)["disposition"], "consumer")
        for fragment, replacement in (
            ("wire.program_identity != *expected_program.as_bytes()", "false"),
            ("plan.lowered().identity() != expected_program", "false"),
            ("if !matches_archive_fingerprint(&live, wire.result_fingerprint)", "if false"),
        ):
            with self.subTest(expected_check=fragment):
                self.assertIsNone(self.classify(name, lambda text, fragment=fragment, replacement=replacement: text.replace(fragment, replacement)))


if __name__ == "__main__":
    unittest.main()
