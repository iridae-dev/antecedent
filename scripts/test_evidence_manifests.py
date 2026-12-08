"""Engineering tests for the fail-closed manifest currency checker."""
from __future__ import annotations

import sys as _assurance_sys
from pathlib import Path as _assurance_path

_assurance_sys.path.extend(
    str(root / directory)
    for here in (_assurance_path(__file__).resolve(),)
    for root in (here.parents[2 if here.parent.name in {"measurement", "verification", "identity"} else 1],)
    for directory in ("scripts", "assurance", "assurance/measurement", "assurance/verification", "assurance/identity")
    if str(root / directory) not in _assurance_sys.path
)


import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import evidence_manifests as em
import evidence_objects as eo


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "assurance/measurement").mkdir(parents=True)
        self.write("tools/evidence-analyzer/pin.toml",
                   'release = "1.85.1"\ncommit = "abc"\n')
        self.write("src/a.rs", "fn a() { 1; }\n")
        self.binding = {"kind": "verification", "key": "crate::test", "fingerprint": "old", "measurement": None}

    def write(self, path, value):
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(value, encoding="utf-8")
        return target

    def item_entries(self, rel, executed):
        """Item inputs of a record that executed the items at `executed` in `rel`."""
        import evidence_items as ei
        inventory = ei.Inventory.read([json.dumps({"t": "mod", "key": "r#", "file": rel, "chain": [],
                                                   "parent": None, "name": ""})])
        selection = ei.Selection(self.root, inventory)
        selection.file(rel)
        for offset in executed:
            selection.execute(rel, offset)
        entries, tables = selection.entries(em.Checker(self.root, {}), ["src"], "src")
        eo.write(self.root, tables)
        return entries

    def drop(self, address):
        """Remove one object from the store."""
        store = eo.Store(self.root)
        store.compact(store.addresses() - {address})

    def corrupt(self, address, data):
        """Store `data` under `address`, whose content it is not."""
        shard = self.root / eo.shard_name(address)
        lines = [line for line in shard.read_bytes().splitlines(keepends=True)
                 if not line.startswith(address.encode())]
        shard.write_bytes(b"".join(lines) + address.encode() + b" " + data + b"\n")

    def manifest(self, kind="file", key="src/a.rs"):
        checker = em.Checker(self.root, {})
        return {
            "schema": 1, "normalization": em.NORMALIZATION,
            "record": self.binding, "compiler": {"release": "1.85.1", "commit": "abc"},
            "analyzer": em.ANALYZER,
            "inputs": [{"kind": kind, "name" if kind in ("env", "build_env") else "path": key,
                        "digest": checker.input_digest(kind, key), "role": "selection"}],
            "fallbacks": [],
        }

    def store(self, manifest):
        ref, _, _ = em.store_manifest(self.root, manifest)
        return ref

    def test_shared_inputs_are_stored_once_and_a_stored_manifest_restores_them(self):
        manifest = self.manifest()
        stored, objects = em.stored_form(manifest)
        entry = stored["inputs"][0][0]
        self.assertIn(entry["@"], objects)
        ref = self.store(manifest)
        checker = em.Checker(self.root, {})
        self.assertEqual(sorted(checker.load(ref)["inputs"], key=json.dumps),
                         sorted(manifest["inputs"], key=json.dumps))
        # An object whose content does not match its address is refused.
        self.corrupt(entry["@"], b"[]")
        self.assertFalse(em.Checker(self.root, {}).check(self.binding, ref)["current"])

    def check(self, manifest, binding=None):
        return em.Checker(self.root, {}).check(binding or self.binding, self.store(manifest))

    def test_binding_receipts_cannot_be_written_or_replayed(self):
        for kind in ("verification", "measurement"):
            with self.subTest(kind=kind):
                manifest = self.manifest()
                manifest["record"] = {**self.binding, "kind": kind}
                manifest["direct_python"] = {"schema": "python-direct-v1"}
                with self.assertRaisesRegex(em.InvalidManifest, "Rust producer"):
                    self.store(manifest)
                with self.assertRaisesRegex(em.InvalidManifest, "Rust producer"):
                    em.validate(manifest, manifest["record"])

    def test_a_matching_manifest_is_current(self):
        result = self.check(self.manifest())
        self.assertTrue(result["current"])
        self.assertEqual(result["reasons"], [])

    def test_a_standing_pass_loads_and_flags_when_its_input_changes(self):
        from claim_passes import pass_ref, read_index, read_pass, write_pass

        manifest = self.manifest()
        ref = pass_ref("verification", self.binding["key"])
        write_pass(self.root, ref, manifest)
        self.assertTrue(em.Checker(self.root, {}).check(self.binding, ref)["current"])
        self.write("src/a.rs", "fn a() { 2; }\n")
        result = em.Checker(self.root, {}).check(self.binding, ref)
        self.assertFalse(result["current"])
        self.assertTrue(any(reason.startswith("input_changed:") for reason in result["reasons"]))
        # The recorded pass stays. Flagging it does not remove it.
        self.assertEqual(read_pass(self.root, ref)["inputs"], manifest["inputs"])
        self.assertIn(ref, read_index(self.root))

    def test_passes_share_their_inputs(self):
        from claim_passes import pass_ref, read_pass, read_stored_pass, write_pass

        manifest = self.manifest()
        refs = [pass_ref("verification", key) for key in ("crate::one", "crate::two")]
        write_pass(self.root, refs[0], manifest)
        first = len(eo.Store(self.root).addresses())
        write_pass(self.root, refs[1], manifest)
        stored = [read_stored_pass(self.root, ref) for ref in refs]
        self.assertEqual(stored[0]["inputs"], stored[1]["inputs"])
        # A second pass of the same manifest stores nothing new.
        self.assertEqual(len(eo.Store(self.root).addresses()), first)
        restored = read_pass(self.root, refs[1])["inputs"]
        self.assertEqual(sorted(map(em.canonical, restored)), sorted(map(em.canonical, manifest["inputs"])))

    def test_a_long_pass_key_keeps_one_index_entry(self):
        from claim_passes import pass_ref, read_index, read_pass, write_pass

        key = "cov." + ("segment_" * 40)
        ref = pass_ref("measurement", key)
        manifest = self.manifest()
        manifest["record"] = {**self.binding, "kind": "measurement", "key": key}
        write_pass(self.root, ref, manifest)
        write_pass(self.root, ref, manifest)
        self.assertEqual([r for r in read_index(self.root) if r.endswith(key)], [ref])
        self.assertEqual(read_pass(self.root, ref)["record"]["key"], key)

    def test_prune_keeps_the_item_table_a_pass_names(self):
        from claim_passes import pass_ref, write_pass

        source = "fn used() -> i32 { 1 }\n"
        self.write("src/a.rs", source)
        manifest = self.manifest()
        manifest["inputs"] = self.item_entries("src/a.rs", [source.index("{ 1 }")])
        ref = pass_ref("verification", self.binding["key"])
        write_pass(self.root, ref, manifest)
        self.write(
            "assurance/verification/records.toml",
            f'[[record]]\ntest = "crate::test"\nfingerprint = "old"\n'
            f"dependency_manifest = {json.dumps(ref)}\n",
        )
        orphan = self.store(self.manifest())
        removed = em.prune_evidence(self.root)
        self.assertIn(f"{eo.OBJECTS}/{orphan}", removed)
        table = next(entry["table"] for entry in manifest["inputs"] if entry["kind"] == "rust_items")
        self.assertNotIn(f"{eo.OBJECTS}/{table}", removed)
        self.assertTrue(em.Checker(self.root, {}).check(self.binding, ref)["current"])

    def test_a_locked_package_binds_its_lock_entry_only(self):
        lock = ('version = 4\n\n[[package]]\nname = "dep"\nversion = "1.0.0"\n'
                'source = "registry+https://github.com/rust-lang/crates.io-index"\n'
                f'checksum = "{"a" * 64}"\n\n[[package]]\nname = "other"\nversion = "2.0.0"\n'
                'source = "registry+https://github.com/rust-lang/crates.io-index"\n'
                f'checksum = "{"b" * 64}"\n')
        self.write("Cargo.lock", lock)
        manifest = self.manifest()
        manifest["inputs"].append({"kind": "locked_package", "name": "dep 1.0.0", "digest": "a" * 64,
                                   "role": "compile"})
        self.assertTrue(self.check(manifest)["current"])
        # Another package's bump does not owe the record.
        self.write("Cargo.lock", lock.replace('"2.0.0"', '"2.1.0"').replace("b" * 64, "c" * 64))
        self.assertTrue(self.check(manifest)["current"])
        # Its own package's bump does.
        self.write("Cargo.lock", lock.replace('"1.0.0"', '"1.0.1"'))
        self.assertEqual(self.check(manifest)["reasons"], ["input_changed:locked_package:dep 1.0.0"])
        manifest["inputs"][-1]["name"] = "no version"
        self.assertFalse(self.check(manifest)["current"])

    def test_nix_build_claim_is_not_silently_accepted(self):
        for receipt in (None, {}, {"sandbox_verified": True, "binary_sha256": "a" * 64}):
            with self.subTest(receipt=receipt):
                manifest = self.manifest()
                manifest["nix_build"] = receipt
                result = self.check(manifest)
                self.assertFalse(result["current"])
                self.assertIn("manifest_owed:Nix build provenance is not yet supported", result["reasons"])

    def test_a_release_binary_is_bound_only_for_a_measurement_measurement(self):
        from evidence_platforms import DARWIN

        nar = "sha256-" + "A" * 43 + "="
        recipe = {rel: "1" * 64 for rel in DARWIN.recipes}
        release_recipe = {rel: "2" * 64 if rel == "assurance/measurement/measurement-release.nix" else "1" * 64
                          for rel in ("assurance/measurement/measurement-release.nix", "assurance/nix/evidence-common.nix",
                                      "assurance/nix/evidence-toolchain.nix", "flake.lock")}
        source = {"commit": "c" * 40, "store_path": "/nix/store/" + "a" * 32 + "-source", "nar_hash": nar}
        artifact = {"schema": 2, "crate": "c", "target_kind": "test", "target_name": "t",
                    "binary": "targets/c/test/t/bin/test", "binary_sha256": "b" * 64,
                    "build_targets": [{"crate": "c", "kind": "test", "name": "t"}],
                    "source": source["store_path"], "source_nar_hash": nar, "output_nar_hash": nar,
                    "recipe_sha256": recipe}
        receipt = {"schema": "nix-build-v1", "execution": "exact-binary", "artifact": artifact,
                   "source": source, "tools": {"rustc": "1", "rustc_commit": "x", "cargo": "c", "host": "aarch64-apple-darwin"},
                   "policy": {"id": "nix-darwin-private-tmp-audit-v1", "source_projection_allowed": True,
                              "target": "aarch64-apple-darwin",
                              "audit_selection_sha256": "d" * 64},
                   "compiler_graph_sha256": "e" * 64,
                   "release": {"binary": artifact["binary"], "binary_sha256": "f" * 64,
                               "recipe_sha256": release_recipe}}
        inputs = [{"kind": "evidence_file", "path": rel, "digest": digest}
                  for rel, digest in {**recipe, **release_recipe}.items()]
        measurement = {"kind": "measurement", "key": "record-id"}
        em.validate_nix_receipt(receipt, measurement, inputs)
        previous = {**receipt, "artifact": {**artifact, "recipe_sha256": {
            rel: digest for rel, digest in recipe.items() if rel != "assurance/nix/evidence-discovery.nix"
        }}}
        em.validate_nix_receipt(previous, measurement, inputs, prior=True)
        with self.assertRaisesRegex(em.InvalidManifest, "recipe set changed"):
            em.validate_nix_receipt(previous, measurement, inputs)
        with self.assertRaises(em.InvalidManifest):  # a verification assertion never runs it
            em.validate_nix_receipt(receipt, {"kind": "verification", "key": "c::t::x"}, inputs)
        unbound = [i for i in inputs if i["path"] != "assurance/measurement/measurement-release.nix"]
        with self.assertRaises(em.InvalidManifest):  # its recipe must be an input
            em.validate_nix_receipt(receipt, measurement, unbound)
        other = {**receipt, "release": {**receipt["release"], "binary": "targets/c/test/u/bin/test"}}
        with self.assertRaises(em.InvalidManifest):  # the same target as the instrumented build
            em.validate_nix_receipt(other, measurement, inputs)

    def test_body_edit_detected_even_with_preserved_timestamp_and_size(self):
        manifest = self.manifest()
        path = self.root / "src/a.rs"
        stat = path.stat()
        path.write_text("fn a() { 2; }\n", encoding="utf-8")
        os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.assertIn("input_changed:file:src/a.rs", self.check(manifest)["reasons"])

    def test_directory_guard_detects_add_remove_rename_and_untracked_files(self):
        manifest = self.manifest("tree", "src")
        self.write("src/new.rs", "fn new() {}")
        self.assertFalse(self.check(manifest)["current"])
        (self.root / "src/new.rs").unlink()
        (self.root / "src/a.rs").rename(self.root / "src/b.rs")
        self.assertFalse(self.check(manifest)["current"])
        (self.root / "src/b.rs").unlink()
        self.assertFalse(self.check(manifest)["current"])

    def test_unrelated_file_outside_dependencies_does_not_change_snapshot(self):
        manifest = self.manifest()
        self.write("unrelated.rs", "fn unrelated() {}")
        self.assertTrue(self.check(manifest)["current"])

    def test_environment_distinguishes_unset_and_empty(self):
        manifest = self.manifest("env", "ANTECEDENT_EXAMPLE")
        ref = self.store(manifest)
        result = em.Checker(self.root, {"ANTECEDENT_EXAMPLE": ""}).check(self.binding, ref)
        self.assertFalse(result["current"])

    def test_missing_deleted_corrupt_or_misaddressed_manifest_owes(self):
        checker = em.Checker(self.root)
        for ref in (None, "../../escape", "a" * 64):
            self.assertFalse(checker.check(self.binding, ref)["current"])
        ref = self.store(self.manifest())
        self.corrupt(ref, b"{")
        self.assertFalse(em.Checker(self.root).check(self.binding, ref)["current"])
        self.corrupt(ref, json.dumps({"schema": 9}).encode())
        self.assertFalse(em.Checker(self.root).check(self.binding, ref)["current"])

    def test_deleted_input_owes(self):
        manifest = self.manifest()
        (self.root / "src/a.rs").unlink()
        self.assertFalse(self.check(manifest)["current"])

    def test_manifest_cannot_attest_another_record(self):
        manifest = self.manifest()
        self.assertFalse(self.check(manifest, {**self.binding, "key": "other"})["current"])
        self.assertFalse(self.check(manifest, {**self.binding, "fingerprint": "new"})["current"])

    def test_symlink_input_or_tree_member_owes(self):
        manifest = self.manifest("tree", "src")
        (self.root / "src/link").symlink_to(self.root / "src/a.rs")
        self.assertFalse(self.check(manifest)["current"])

    def test_identity_version_and_policy_fail_closed(self):
        for field, value in (("schema", 2), ("normalization", "unknown"),
                             ("compiler", {"release": "different", "commit": "abc"}),
                             ("analyzer", "different")):
            manifest = self.manifest()
            manifest[field] = value
            self.assertFalse(self.check(manifest)["current"], field)

    def test_no_unsupported_item_projection_silently_accepted(self):
        manifest = self.manifest()
        manifest["inputs"][0]["kind"] = "item"
        self.assertFalse(self.check(manifest)["current"])

    def test_item_inputs_track_executed_items_and_ignore_the_rest(self):
        source = 'fn used() -> i32 { 1 }\nfn unused() -> i32 { 7 }\n'
        self.write('src/a.rs', source)
        manifest = self.manifest()
        manifest['inputs'] = self.item_entries('src/a.rs', [source.index('{ 1 }')])
        self.assertTrue(self.check(manifest)['current'])
        self.write('src/a.rs', source.replace('{ 7 }', '{ 8 }'))
        self.assertTrue(self.check(manifest)['current'])
        self.write('src/a.rs', '// a comment\n' + source.replace('{ 7 }', '{ 8 }'))
        self.assertTrue(self.check(manifest)['current'])
        self.write('src/a.rs', source.replace('{ 1 }', '{ 2 }'))
        self.assertFalse(self.check(manifest)['current'])
        self.write('src/a.rs', source.replace('fn used', '#[cfg(any())]\nfn used'))
        self.assertFalse(self.check(manifest)['current'])

    def test_judgment_tracks_the_same_projection_as_the_receipt(self):
        source = 'fn used() -> i32 { 1 }\nfn unused() -> i32 { 7 }\n'
        self.write('src/a.rs', source)
        manifest = self.manifest()
        manifest['inputs'] = self.item_entries('src/a.rs', [source.index('{ 1 }')])
        output = "crates/antecedent/data/matrix_admission.rs"
        self.write(output, "const ADMITTED: bool = false;\n")
        # Also test a legacy receipt that bound this output as a whole file.
        manifest['inputs'] += self.manifest('file', output)['inputs']
        ref = self.store(manifest)

        def judgment():
            return em.Checker(self.root, {}).judgment_fingerprint(self.binding, ref, project=True)

        reviewed = judgment()
        self.write(output, "const ADMITTED: bool = true;\n")
        self.write('src/a.rs', source.replace('{ 7 }', '{ 8 }'))
        self.assertEqual(judgment(), reviewed)
        self.write('src/a.rs', source.replace('{ 1 }', '{ 2 }'))
        self.assertNotEqual(judgment(), reviewed)

    def test_prune_keeps_what_a_record_reaches_and_deletes_the_rest(self):
        source = 'fn used() -> i32 { 1 }\n'
        self.write('src/a.rs', source)
        kept = self.manifest()
        kept['inputs'] = self.item_entries('src/a.rs', [source.index('{ 1 }')])
        kept_ref = self.store(kept)
        # A withdrawn pass: its manifest, group and table are reached by no record.
        earlier = 'fn other() {}\n' + source
        self.write('src/a.rs', earlier)
        old = self.manifest()
        old['inputs'] = self.item_entries('src/a.rs', [earlier.index('{ 1 }')])
        self.write('src/a.rs', source)
        old_ref = self.store(old)
        self.write('assurance/verification/records.toml',
                   f'[[record]]\ntest = "crate::test"\nfingerprint = "old"\ndependency_manifest = "{kept_ref}"\n')
        orphans = em.unreachable_evidence(self.root)
        self.assertIn(f"{eo.OBJECTS}/{old_ref}", orphans)
        self.assertNotIn(f"{eo.OBJECTS}/{kept_ref}", orphans)
        old_table = next(e['table'] for e in old['inputs'] if e['kind'] == 'rust_items')
        self.assertIn(f"{eo.OBJECTS}/{old_table}", orphans)
        self.assertEqual(em.prune_evidence(self.root), orphans)
        self.assertEqual(em.unreachable_evidence(self.root), [])
        self.assertTrue(em.Checker(self.root, {}).check(self.binding, kept_ref)['current'])

    def test_item_inputs_owe_a_vanished_item_or_missing_table(self):
        source = 'fn used() -> i32 { 1 }\n'
        self.write('src/a.rs', source)
        manifest = self.manifest()
        manifest['inputs'] = self.item_entries('src/a.rs', [source.index('{ 1 }')])
        self.write('src/a.rs', 'fn renamed() -> i32 { 1 }\n')
        self.assertFalse(self.check(manifest)['current'])
        self.write('src/a.rs', source + 'fn more() {}\n')
        self.assertTrue(self.check(manifest)['current'])
        table = next(e['table'] for e in manifest['inputs'] if e['kind'] == 'rust_items')
        self.drop(table)
        self.assertFalse(self.check(manifest)['current'])

    def test_fallback_must_hash_its_boundary(self):
        manifest = self.manifest()
        manifest["fallbacks"] = [{"path": "src", "reason": "opaque expansion"}]
        self.assertFalse(self.check(manifest)["current"])
        manifest = self.manifest("tree", "src")
        manifest["fallbacks"] = [{"path": "src", "reason": "opaque expansion"}]
        self.assertTrue(self.check(manifest)["current"])

    def test_deduplicates_shared_inputs_across_records_without_subprocess(self):
        manifest = self.manifest()
        ref = self.store(manifest)
        em._FILE_DIGESTS.clear()  # count this report's reads, not earlier checkers'
        with patch("subprocess.run", side_effect=AssertionError("compiler invoked")), \
             patch("subprocess.check_output", side_effect=AssertionError("compiler invoked")):
            report = em.Checker(self.root, {}).report([(self.binding, ref)] * 1000)
        self.assertEqual(report["counts"]["current"], 1000)
        self.assertEqual(report["timings"]["files_hashed"], 1)

    def test_record_inventory_binds_probes_to_exact_measurement(self):
        self.write("assurance/verification/records.toml", '[[record]]\ntest="t"\nfingerprint="f"\n')
        self.write("assurance/measurement/records.toml", '[[record]]\nid="c"\nmeasurement_sha="m"\nfingerprint="f"\n')
        self.write("assurance/measurement/measurement_probe_attestations.toml", '[[attestation]]\nrecord_id="c"\nmeasurement_sha="m"\nsha="p"\nk=100\nbound=0.03\nresult="pass"\nfingerprint="f"\n')
        rows = em.inventory(self.root)
        self.assertEqual([binding["kind"] for binding, _ in rows], ["verification", "measurement", "probe"])
        self.assertEqual(rows[-1][0]["measurement"], "m")
        self.assertEqual(rows[-1][0]["sha"], "p")
        self.assertEqual(rows[-1][0]["k"], 100)
        self.assertTrue(all(ref is None for _, ref in rows))

    def test_canonical_address_does_not_depend_on_object_key_order(self):
        manifest = self.manifest()
        self.assertEqual(em.manifest_id(manifest), em.manifest_id(dict(reversed(list(manifest.items())))))

    def test_unsafe_paths_are_rejected(self):
        for path in ("../outside", "/tmp/outside", "src/../a", "src//a", "src/./a", "src\\a"):
            with self.assertRaises(em.InvalidManifest, msg=path):
                em.relative_path(path)

    def test_the_checking_process_environment_is_never_an_input(self):
        ref = self.store(self.manifest("env", "ANTECEDENT_EXAMPLE"))
        build = self.manifest("build_env", "RUSTFLAGS")
        with patch.dict(os.environ, {"ANTECEDENT_EXAMPLE": "set", "RUSTFLAGS": "--cfg other"}):
            self.assertTrue(em.Checker(self.root).check(self.binding, ref)["current"])
            self.assertTrue(self.check(build)["current"])

    def test_lint_levels_are_not_build_configuration(self):
        self.assertEqual(em.noncanonical_environment({"RUSTFLAGS": "-D warnings -Wunused --deny=x"}, []), [])
        self.assertEqual(em.noncanonical_environment({"CARGO_ENCODED_RUSTFLAGS": "-D\x1fwarnings"}, []), [])
        self.assertTrue(em.noncanonical_environment({"RUSTFLAGS": "-D warnings -C target-cpu=native"}, []))
        self.assertTrue(em.noncanonical_environment({"CARGO_PROFILE_TEST_OPT_LEVEL": "3"}, []))
        self.assertEqual(em.noncanonical_environment({"ANTECEDENT_X": ""}, ["ANTECEDENT_X"]), ["ANTECEDENT_X=''"])

    def test_unknown_build_environment_input_is_rejected(self):
        manifest = self.manifest("build_env", "RUSTFLAGS")
        manifest["inputs"][0]["name"] = "PATH"
        self.assertFalse(self.check(manifest)["current"])

    def test_a_cached_normalized_file_still_checks_every_receipts_raw_digest(self):
        path = "crates/c/src/lib.rs"
        original = b"fn statistic() {}"
        self.write(path, "// documentation\n" + original.decode())
        manifest = {"nix_build": {"source": {"commit": "1" * 40}}}
        checker = em.Checker(self.root, {})
        with patch.object(em.Checker, "committed_bytes", return_value=original) as git:
            self.assertTrue(checker.same_code_as_bound(path, em.digest(original), manifest))
            self.assertFalse(checker.same_code_as_bound(path, "0" * 64, manifest))
            self.assertTrue(checker.same_code_as_bound(path, em.digest(original), manifest))
        git.assert_called_once_with("1" * 40, path)

    def test_support_route_currency_only_binds_the_exact_units_the_test_reached(self):
        reachable = "AverageEffect/Dag/explicit/Frequentist/none"
        unrelated = "AverageEffect/Dag/explicit/Bayesian/none"
        original = (
            f'[[route]]\ncoordinate = "{reachable.replace("/", ":")}"\nestimator = "linear"\n'
            f'[[route]]\ncoordinate = "{unrelated.replace("/", ":")}"\nestimator = "gcomp"\n'
        )
        manifest = {
            "nix_build": {"execution": "exact-binary", "source": {"commit": "1" * 40}},
            "verification_publication": {"returned": [f"construction\t{reachable}#levels"]},
        }
        scope = em.support_route_scope(manifest)
        self.assertEqual(scope, frozenset({reachable.replace("/", ":")}))
        bound = em.digest(original.encode())
        self.write(em.SUPPORT_ROUTES, original.replace('"gcomp"', '"basis"'))
        checker = em.Checker(self.root, {})
        with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, original.encode())):
            self.assertTrue(checker.same_support_routes_as_bound(bound, manifest, scope))
            self.assertFalse(checker.same_support_routes_as_bound("0" * 64, manifest, scope))
            self.write(em.SUPPORT_ROUTES, original.replace('"linear"', '"aipw"'))
            self.assertFalse(checker.same_support_routes_as_bound(bound, manifest, scope))
        self.assertIsNone(em.support_route_scope({}))

    def test_another_targets_declaration_is_not_an_input_of_a_binary(self):
        git = lambda *args: subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True, text=True)  # noqa: E731
        base = ('[package]\nname = "c"\nautotests = false\n\n[features]\nslow = []\n\n'
                '[[test]]\nname = "mine"\npath = "tests/mine.rs"\nrequired-features = ["slow"]\n')
        self.write("crates/c/Cargo.toml", base)
        git("init", "-q")
        git("-c", "user.email=t@t", "-c", "user.name=t", "add", "crates/c/Cargo.toml")
        git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "bound")
        commit = git("rev-parse", "HEAD").stdout.strip()
        bound = em.digest((self.root / "crates/c/Cargo.toml").read_bytes())
        test = {"nix_build": {"source": {"commit": commit},
                              "artifact": {"target_kind": "test", "target_name": "mine"}}}
        lib = {"nix_build": {"source": {"commit": commit},
                             "artifact": {"target_kind": "lib", "target_name": "c"}}}
        same = lambda manifest: em.Checker(self.root, {}).same_build_manifest_as_bound(  # noqa: E731
            "crates/c/Cargo.toml", bound, manifest)
        added = base + '\n[[test]]\nname = "new"\npath = "tests/new.rs"\nrequired-features = ["slow"]\n'
        self.write("crates/c/Cargo.toml", added + '\n[[bench]]\nname = "b"\n\n[[example]]\nname = "e"\n')
        self.assertTrue(same(test))
        self.assertTrue(same(lib))
        # The record's own declaration, and every table a build reads, stay inputs.
        self.write("crates/c/Cargo.toml", base.replace('required-features = ["slow"]', 'harness = false'))
        self.assertFalse(same(test))
        self.assertTrue(same(lib))
        self.write("crates/c/Cargo.toml", added.replace("slow = []", 'slow = ["dep:x"]'))
        self.assertFalse(same(test))
        self.assertFalse(same(lib))
        self.write("crates/c/Cargo.toml", added + '\n[[bin]]\nname = "tool"\n')
        self.assertFalse(same(test))
        # Bytes the bound commit does not hold, or no build provenance, owe.
        self.write("crates/c/Cargo.toml", added)
        self.assertFalse(em.Checker(self.root, {}).same_build_manifest_as_bound(
            "crates/c/Cargo.toml", em.digest(b"other"), test))
        self.assertFalse(same({}))

        # A reviewed carry can bind the exact bytes of a subsequent revision.
        git("add", "crates/c/Cargo.toml")
        git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "later target")
        carried = em.digest(added.encode())
        checker = em.Checker(self.root, {})
        self.write("crates/c/Cargo.toml", added + '\n[[example]]\nname = "demo"\n')
        self.assertTrue(checker.same_build_manifest_as_bound("crates/c/Cargo.toml", carried, test))
        self.write("crates/c/Cargo.toml", added.replace('slow = []', 'slow = ["new"]'))
        self.assertFalse(checker.same_build_manifest_as_bound("crates/c/Cargo.toml", carried, test))

    def test_effective_integration_target_survives_explicit_discovery(self):
        base = b'[package]\nname = "c"\n'
        explicit = base + b'autotests = false\n[[test]]\nname = "mine"\n'
        bound = em.build_manifest_digest(base, "mine", True)
        self.assertEqual(bound, em.build_manifest_digest(explicit, "mine", True))
        self.assertEqual(em.build_manifest_digest(base, None), em.build_manifest_digest(explicit, None))
        for changed in (base + b'autotests = false\n', explicit + b'path = "tests/other.rs"\n',
                        explicit + b'required-features = ["slow"]\n', explicit + b'harness = false\n'):
            self.assertNotEqual(bound, em.build_manifest_digest(changed, "mine", True))
        self.assertNotEqual(bound, em.build_manifest_digest(base, "mine", False))

    def test_membership_in_a_git_work_tree_skips_ignored_files_only(self):
        git = lambda *args: subprocess.run(["git", *args], cwd=self.root, check=True, capture_output=True)  # noqa: E731
        self.write(".gitignore", ".DS_Store\n*.so\n")
        git("init", "-q")
        git("add", "src/a.rs", ".gitignore")
        manifest = self.manifest("tree", "src")
        membership = self.manifest("membership", "src")
        for path in ("src/.DS_Store", "src/native.so"):
            self.write(path, "ignored host file or build product")
        self.assertTrue(self.check(manifest)["current"])
        self.assertTrue(self.check(membership)["current"])
        self.write("src/new.csv", "a runtime input added after earning")
        self.assertFalse(self.check(manifest)["current"])
        self.assertFalse(self.check(membership)["current"])

    def test_a_shallow_clone_refuses_instead_of_owing_current_records(self):
        git = lambda *args, cwd=self.root: subprocess.run(  # noqa: E731
            ["git", "-c", "user.email=t@t", "-c", "user.name=t", *args], cwd=cwd, check=True, capture_output=True)
        git("init", "-q")
        git("add", "src/a.rs", "tools")
        git("commit", "-qm", "first")
        self.write("src/a.rs", "fn a() { 2; }\n")
        git("commit", "-qam", "second")
        shallow = self.root / "shallow"
        git("clone", "-q", "--depth", "1", self.root.as_uri(), str(shallow))
        with self.assertRaises(em.ShallowClone):
            em.Checker(shallow, {})
        git("fetch", "-q", "--unshallow", cwd=shallow)
        em.Checker(shallow, {})


if __name__ == "__main__":
    unittest.main()
