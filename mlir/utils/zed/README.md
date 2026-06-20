# MLIR for Zed

This is a local Zed extension for MLIR text files.

## Current Support

- `.mlir` language registration
- Tree-sitter syntax highlighting from `mlir/utils/tree-sitter-mlir`
- `mlir-lsp-server` integration

The Tree-sitter grammar is provided by `mlir/utils/tree-sitter-mlir` in this
repository. The Zed manifest points at the LLVM monorepo and uses a grammar
`path` entry to select that subdirectory.

The VS Code extension also supports `.mlirbc`, `.pdll`, and `.td`. Those need
additional Zed-specific work: `.mlirbc` depends on VS Code custom editor/file
system APIs, and PDLL/TableGen need Tree-sitter grammars or another Zed parsing
strategy before they can be first-class Zed languages.

## Install

Zed compiles Rust extensions to Wasm. Install Rust via `rustup` first; distro
Rust packages often do not include the `wasm32-wasip1` target that Zed needs.
This directory includes a `rust-toolchain.toml` that asks rustup for that target.

In Zed, run `zed: install dev extension` and select this directory:

```text
mlir/utils/zed
```

If you change `mlir/utils/tree-sitter-mlir`, update the grammar `rev` in
`extension.toml` to a commit that contains the grammar change.

Then configure the MLIR language server path in Zed settings:

```json
{
  "lsp": {
    "mlir-lsp-server": {
      "binary": {
        "path": "/home/ztuowen/llvm-project/build/bin/mlir-lsp-server",
        "arguments": []
      }
    }
  }
}
```

If `mlir-lsp-server` is already on your `PATH`, the explicit `binary.path`
setting is optional.
