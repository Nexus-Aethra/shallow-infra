# Archived: Rust qwen4-core Clevis plugin (superseded 2026-12-27)

This directory contains the former Rust `cdylib` implementation of
`shallow-infra-qwen4-core` (Cargo.toml / Cargo.lock / src). It is **archived
for reference only and is no longer built**: shallow-infra plugins are now
unified on pure C++17 Clevis plugins. The active implementation is
`../../cpp/clevis_plugin_entry.cpp` + `../../generated/cpp/`, embedding the
self-developed engine in `../../../engine/`.

The archived crate's path dependency on `../../../nexus/clevis/crates/...`
reflects its original location; do not build it from this archived path. Its
expert slot/pin/replacement state machine semantics were ported to
`engine/expert_slot_manager.hpp` (11 unit-test scenarios). The external
scheduler plan/dry-run, cross-process KV tentative reserve/rollback, NexusDB
shared-memory map and explicit upload-event registry RPC semantics were not
1:1 migrated; see the active `../../README.md` "Migration boundaries" section.
