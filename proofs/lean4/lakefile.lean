import Lake
open Lake DSL

package «pomacanthus_proofs» where
  version := v!"0.2.0"

require mathlib from git
  "https://github.com/leanprover-community/mathlib4.git"

@[default_target]
lean_lib «Pomacanthus» where
  roots := #[`Pomacanthus]
