import Lean
import ParqourProofs.Encoding

open Lean

run_cmd do
  let env ← getEnv
  let some idx := env.getModuleIdx? `ParqourProofs.Encoding
    | throwError "Encoding module missing"
  let allowed := #[``propext, ``Classical.choice, ``Quot.sound]
  let mut count : Nat := 0
  -- Audit by module, including private helpers and generated declarations.
  -- Only the public theorem count should depend on the proof inventory.
  for decl in env.header.moduleData[idx.toNat]!.constants do
    match decl with
    | .axiomInfo ax => throwError "Unexpected axiom declaration {ax.name}"
    | .thmInfo thm =>
      if thm.name.getPrefix == `ParqourProofs then
        count := count + 1
    | .defnInfo _ | .opaqueInfo _ => pure ()
    | _ => pure ()
    for ax in ← collectAxioms decl.name do
      unless allowed.contains ax do
        throwError "{decl.name} depends on unexpected axiom {ax}"
  if count != 17 then
    throwError "Expected 17 named public theorems in ParqourProofs.Encoding, found {count}"
  logInfo m!"Audited ParqourProofs.Encoding ({count} named public theorems)"
