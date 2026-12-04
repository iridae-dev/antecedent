# ADR 0046: A relaxed Nix sandbox with a chrooted evidence closure

- Status: Accepted
- Date: 2026-12-04

## Context

Earning refused any Nix daemon whose `/etc/nix/nix.conf` set `sandbox` to anything but `true`.
A developer machine can need `sandbox = relaxed` for other work, and only root can change that
file. Under `relaxed`, Nix builds every derivation in the same sandbox as under `true`, except a
derivation that sets `__noChroot`, which it builds outside the sandbox. `true` instead refuses
such a derivation.

## Decision

The daemon may set `sandbox = true` or `sandbox = relaxed`. Under `relaxed`, earning accepts the
host only when no derivation of the evidence build's closure sets `__noChroot`, and refuses when
any does. The closure is that of the inputs recipe (`assurance/nix/evidence-inputs.nix`) and the
platform's build and release recipes, instantiated without building, with every derivation
they require (`nix-store --query --requisites`). A derivation sets `__noChroot` when its
environment holds a non-empty `__noChroot`, or its structured attributes hold a true one.

The check runs whenever the daemon reports `relaxed`: at `prepare`, before every evidence build
(`require_sandbox`) and in each build's audit (`validate_build`), on every platform. A clean
closure is remembered per platform, recipe set, inputs recipe and `Cargo.lock`, as `prepare`
remembers realised inputs; local state that only skips the same evaluation.

Unchanged: `sandbox-fallback = false` is required, the configuration file must be root-owned
with no include line, the daemon must report the mode the file sets, and it may expose no host
path but the platform's reviewed sandbox paths.

## Consequences

With no `__noChroot` derivation in the closure, every evidence build runs in the sandbox it
would run in under `sandbox = true`, so hermeticity is unchanged. Records do not state the
sandbox mode; a build receipt still attests no sandbox (`sandbox_verified` is false) and names
its trusted daemon as an assumption. A recipe or lock change that brings in a `__noChroot`
derivation refuses on a relaxed host, and earns on a host with `sandbox = true`, where Nix
itself refuses to build it unsandboxed.
