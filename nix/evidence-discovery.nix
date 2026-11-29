# Resolve metadata once per qualified feature set and a unit graph once per
# Cargo build group. Keep each target's own rooted graph for the policy audit.
{ pkgs, common, targets }:
let
  lib = pkgs.lib;
  metadataFeatures = t: builtins.concatStringsSep "," (map (f: "${t.crate}/${f}") t.features);
  metadataGroups = builtins.attrValues (builtins.groupBy metadataFeatures targets);
  metadata = group: let
    feature = metadataFeatures (builtins.head group);
    args = lib.optionals (feature != "") [ "--features" feature ];
  in ''
    ${pkgs.cargo}/bin/cargo ${lib.escapeShellArgs ([ "metadata" "--format-version=1" "--locked" "--offline" ] ++ args)} > "$TMPDIR/cargo-metadata.json"
    ${lib.concatMapStrings (t: ''
      mkdir -p "$TMPDIR/${common.dir t}"
      cp "$TMPDIR/cargo-metadata.json" "$TMPDIR/${common.dir t}/cargo-metadata.json"
    '') group}
  '';
  graph = group: let
    t = builtins.head group;
    args = [ "test" "--unit-graph" "--locked" "--offline" "--no-run" "-p" t.crate ]
      ++ builtins.concatMap common.targetArgs group ++ common.featureArgs t;
  in ''
    RUSTC_BOOTSTRAP=1 ${pkgs.cargo}/bin/cargo -Z unstable-options ${lib.escapeShellArgs args} > "$TMPDIR/cargo-unit-graph.json"
    python3 - "$TMPDIR" ${lib.escapeShellArg (builtins.toJSON group)} <<'PY'
    import json, pathlib, sys

    scratch = pathlib.Path(sys.argv[1])
    group = json.loads(sys.argv[2])
    graph = json.loads((scratch / "cargo-unit-graph.json").read_text(encoding="utf-8"))
    units, roots = graph["units"], graph["roots"]
    if len(roots) != len(group) or len(set(roots)) != len(roots):
        raise SystemExit("Cargo unit graph roots differ from selected test targets")
    for target in group:
        kind, name = target["kind"], target["name"]
        matching = [
            root for root in roots
            if units[root]["mode"] == "test" and kind in units[root]["target"]["kind"]
            and (kind == "lib" or units[root]["target"]["name"] == name)
        ]
        if len(matching) != 1:
            raise SystemExit(f"expected one Cargo unit graph root for {target}")
        root = matching[0]
        reachable = set()
        pending = [root]
        while pending:
            index = pending.pop()
            if index not in reachable:
                reachable.add(index)
                pending.extend(edge["index"] for edge in units[index]["dependencies"])
        ordered = sorted(reachable)
        indices = {old: new for new, old in enumerate(ordered)}
        sliced = [
            {**units[index], "dependencies": [
                {**edge, "index": indices[edge["index"]]}
                for edge in units[index]["dependencies"]
            ]}
            for index in ordered
        ]
        destination = scratch / "targets" / target["crate"] / kind / (name or "lib")
        (destination / "cargo-unit-graph.json").write_text(
            json.dumps({**graph, "roots": [indices[root]], "units": sliced}), encoding="utf-8")
    PY
  '';
in
lib.concatMapStrings metadata metadataGroups + lib.concatMapStrings graph (common.groups targets)
