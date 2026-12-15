import Lean
import ParqourProofs.Encoding

open Lean

run_cmd do
  let env ← getEnv
  let some idx := env.getModuleIdx? `ParqourProofs.Encoding
    | throwError "Encoding module missing"
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  let mut count : Nat := 0
  -- Use module membership for the audit, including private and generated names.
  for decl in env.header.moduleData[idx.toNat]!.constants do
    for ax in ← collectAxioms decl.name do
      unless allowed.contains ax do
        throwError "{decl.name} depends on unexpected axiom {ax}"
    if decl.isTheorem && decl.name.getPrefix == `ParqourProofs then
      count := count + 1
  if count == 0 then
    throwError "No named theorems found"
  logInfo m!"Audited ParqourProofs.Encoding ({count} named public theorems)"
