import Antecedent.Compiler.HandoffCases

def main (args : List String) : IO Unit :=
  match args with
  | [] => IO.print Antecedent.Compiler.handoffCases
  | path :: _ => IO.FS.writeFile path Antecedent.Compiler.handoffCases
