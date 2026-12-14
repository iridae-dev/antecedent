//! Typed source inventory for the on-demand binary64 suite.
#![feature(rustc_private)]
extern crate rustc_driver;
extern crate rustc_hir;
extern crate rustc_interface;
extern crate rustc_middle;
extern crate rustc_span;

use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};

use rustc_driver::{Callbacks, Compilation, run_compiler};
use rustc_hir::def_id::{DefId, LOCAL_CRATE};
use rustc_hir::intravisit::{self, Visitor};
use rustc_hir::{AssignOpKind, BinOpKind, Expr, ExprKind, UnOp};
use rustc_interface::interface;
use rustc_middle::ty::{FloatTy, Ty, TyCtxt, TyKind, TypeckResults};
use rustc_span::Span;
use rustc_span::hygiene::{ExpnKind, MacroKind};

fn binary64(ty: Ty<'_>) -> bool {
    ty.walk()
        .any(|arg| arg.as_type().is_some_and(|ty| matches!(ty.kind(), TyKind::Float(FloatTy::F64))))
}

struct Scan<'tcx> {
    tcx: TyCtxt<'tcx>,
    types: &'tcx TypeckResults<'tcx>,
    sites: BTreeSet<(u32, u32, &'static str)>,
    references: Option<HashSet<DefId>>,
}

impl<'tcx> Scan<'tcx> {
    fn has_float(&self, expr: &Expr<'tcx>) -> bool {
        self.types.expr_ty_opt(expr).is_some_and(binary64)
            || self.types.expr_adjustments(expr).iter().any(|a| binary64(a.target))
    }

    fn call_kind(&self, def: Option<DefId>, touches_float: bool) -> Option<&'static str> {
        let def = def?;
        if def.is_local() {
            return None;
        }
        let name = self.tcx.crate_name(def.krate);
        match name.as_str() {
            "faer" | "faer_traits" | "dyn_stack" if touches_float => Some("linear-algebra"),
            "libm" | "statrs" if touches_float => Some("math-call"),
            "alloc" => None,
            "std" | "core" => {
                let item = self.tcx.item_name(def);
                let path = self.tcx.def_path_str(def);
                if (path.contains("::arch::") || path.contains("::intrinsics::"))
                    && (touches_float
                        || item.as_str().ends_with("_pd")
                        || item.as_str().ends_with("_sd"))
                {
                    return Some("math-call");
                }
                if !touches_float {
                    return None;
                }
                match item.as_str() {
                    "sum" | "product" => Some("reduction"),
                    "from_bits" | "from_le_bytes" | "from_be_bytes" | "from_ne_bytes" => {
                        Some("representation")
                    }
                    _ => None,
                }
            }
            crate_name if crate_name.starts_with("antecedent_") => None,
            _ if touches_float => Some("external-call"),
            _ => None,
        }
    }

    fn classify(&self, expr: &'tcx Expr<'tcx>) -> Option<&'static str> {
        match expr.kind {
            ExprKind::Binary(op, lhs, rhs)
                if self.has_float(lhs) || self.has_float(rhs) || self.has_float(expr) =>
            {
                Some(match op.node {
                    BinOpKind::Add | BinOpKind::Sub => "add-sub",
                    BinOpKind::Mul | BinOpKind::Div | BinOpKind::Rem => "mul-div",
                    BinOpKind::Eq
                    | BinOpKind::Ne
                    | BinOpKind::Lt
                    | BinOpKind::Le
                    | BinOpKind::Gt
                    | BinOpKind::Ge => "comparison",
                    _ => return None,
                })
            }
            ExprKind::AssignOp(op, lhs, rhs) if self.has_float(lhs) || self.has_float(rhs) => {
                match op.node {
                    AssignOpKind::AddAssign | AssignOpKind::SubAssign => Some("add-sub"),
                    AssignOpKind::MulAssign | AssignOpKind::DivAssign | AssignOpKind::RemAssign => {
                        Some("mul-div")
                    }
                    _ => None,
                }
            }
            ExprKind::Cast(from, _) if self.has_float(from) || self.has_float(expr) => Some("cast"),
            ExprKind::Unary(UnOp::Neg, from) if self.has_float(from) => Some("negate"),
            ExprKind::MethodCall(method, recv, args, _) => {
                let def = self.types.type_dependent_def_id(expr.hir_id);
                if matches!(
                    self.types.expr_ty_adjusted(recv).peel_refs().kind(),
                    TyKind::Float(FloatTy::F64)
                ) {
                    return Some(match method.ident.name.as_str() {
                        "is_finite" | "is_infinite" | "is_nan" | "is_sign_positive"
                        | "is_sign_negative" | "is_subnormal" | "is_normal" | "classify"
                        | "total_cmp" | "min" | "max" | "clamp" => "comparison",
                        "to_bits" | "to_le_bytes" | "to_be_bytes" | "to_ne_bytes" => {
                            "representation"
                        }
                        _ => "math-call",
                    });
                }
                let touches_float = self.has_float(expr)
                    || self.has_float(recv)
                    || args.iter().any(|arg| self.has_float(arg));
                self.call_kind(def, touches_float)
            }
            ExprKind::Call(callee, args) => {
                let TyKind::FnDef(def, generics) = self.types.expr_ty(callee).kind() else {
                    return (self.has_float(expr) || args.iter().any(|arg| self.has_float(arg)))
                        .then_some("indirect-call");
                };
                let touches_float = generics.iter().any(|arg| arg.as_type().is_some_and(binary64))
                    || self.has_float(expr)
                    || args.iter().any(|arg| self.has_float(arg));
                self.call_kind(Some(*def), touches_float)
            }
            _ => None,
        }
    }
}

impl<'tcx> Visitor<'tcx> for Scan<'tcx> {
    fn visit_expr(&mut self, expr: &'tcx Expr<'tcx>) {
        if let Some(references) = &mut self.references {
            let called = match expr.kind {
                ExprKind::MethodCall(..) => self.types.type_dependent_def_id(expr.hir_id),
                ExprKind::Call(callee, _) => match self.types.expr_ty(callee).kind() {
                    TyKind::FnDef(def, _) => Some(*def),
                    _ => None,
                },
                _ => None,
            };
            if let Some(def) = called
                && (def.is_local() || tcx_workspace_library(self.tcx, def))
            {
                references.insert(def);
            }
        }
        if let Some(kind) = self.classify(expr) {
            let span = expr.span.source_callsite();
            self.sites.insert((span.lo().0, span.hi().0, kind));
        }
        intravisit::walk_expr(self, expr);
    }
}

fn location(tcx: TyCtxt<'_>, root: &Path, span: Span) -> Option<(String, usize, u32)> {
    let source = tcx.sess.source_map();
    let pos = source.lookup_char_pos(span.lo());
    let filename = pos.file.name.prefer_local_unconditionally().to_string();
    let path = Path::new(&filename);
    let path = if path.is_absolute() { path.strip_prefix(root).ok()? } else { path };
    Some((path.to_str()?.into(), pos.line, span.lo().0 - pos.file.start_pos.0))
}

fn tcx_workspace_library(tcx: TyCtxt<'_>, def: DefId) -> bool {
    !def.is_local() && tcx.crate_name(def.krate).as_str().starts_with("antecedent_")
}

struct Inventory {
    root: PathBuf,
    output: PathBuf,
    collect_references: bool,
    features: BTreeSet<String>,
    target: String,
}

impl Callbacks for Inventory {
    fn after_analysis<'tcx>(&mut self, _: &interface::Compiler, tcx: TyCtxt<'tcx>) -> Compilation {
        let crate_name = tcx.crate_name(LOCAL_CRATE).to_string();
        let features = self.features.iter().cloned().collect::<Vec<_>>().join(",");
        let mut output =
            format!("crate\t{crate_name}\nconfig\t{crate_name}\t{}\t{features}\n", self.target);
        for owner in tcx.hir_body_owners() {
            let span = tcx.def_span(owner);
            if matches!(span.ctxt().outer_expn_data().kind, ExpnKind::Macro(MacroKind::Derive, _)) {
                continue;
            }
            let span = span.source_callsite();
            let Some((file, line, byte)) = location(tcx, &self.root, span) else {
                continue;
            };
            let mut scan = Scan {
                tcx,
                types: tcx.typeck(owner),
                sites: BTreeSet::new(),
                references: self.collect_references.then(HashSet::new),
            };
            scan.visit_body(tcx.hir_body_owned_by(owner));
            let qualified = tcx.def_path_str(owner.to_def_id());
            if let Some(references) = scan.references {
                for def in references {
                    use std::fmt::Write as _;
                    if def.is_local() {
                        writeln!(output, "helper\t{qualified}\t{}", tcx.def_path_str(def)).unwrap();
                        continue;
                    }
                    let Some((file, line, byte)) =
                        location(tcx, &self.root, tcx.def_span(def).source_callsite())
                    else {
                        continue;
                    };
                    writeln!(output, "reference\t{qualified}\t{file}\t{line}\t{byte}").unwrap();
                }
            }
            for (lo, hi, kind) in scan.sites {
                let source = tcx.sess.source_map();
                let start = source.lookup_char_pos(rustc_span::BytePos(lo));
                let end = source.lookup_char_pos(rustc_span::BytePos(hi.saturating_sub(1).max(lo)));
                let start_file = start.file.name.prefer_local_unconditionally().to_string();
                let path = Path::new(&start_file);
                let site_file = if path.is_absolute() {
                    path.strip_prefix(&self.root).ok()
                } else {
                    Some(path)
                };
                let Some(site_file) = site_file.and_then(Path::to_str) else {
                    continue;
                };
                use std::fmt::Write as _;
                writeln!(output, "site\t{crate_name}\t{qualified}\t{file}\t{line}\t{byte}\t{site_file}\t{}\t{}\t{}\t{}\t{kind}",
                    start.line, start.col_display + 1, end.line, end.col_display + 1).unwrap();
            }
        }
        let file = self.output.join(format!("{crate_name}-{}.tsv", std::process::id()));
        std::fs::write(file, output).expect("write numerical inventory");
        Compilation::Continue
    }
}

fn main() {
    let mut args: Vec<_> = std::env::args().collect();
    args.remove(0);
    let library = args.windows(2).any(|pair| {
        pair[0] == "--crate-type"
            && pair[1].split(',').any(|kind| matches!(kind, "lib" | "rlib" | "cdylib"))
    });
    if args.windows(2).any(|pair| pair == ["--crate-name", "antecedent_stats"])
        && std::env::var_os("ANTECEDENT_NUMERIC_CHECK_FAER").is_some()
    {
        args.extend(["--cfg".into(), "antecedent_numerical_integrity".into()]);
    }
    let test = args.iter().any(|arg| arg == "--test");
    if let Ok(clang) = std::env::var("ANTECEDENT_NUMERIC_SHADOW_CLANG") {
        let shadow_linker = std::env::var("ANTECEDENT_NUMERIC_SHADOW_LINKER").ok();
        let test_linker = shadow_linker.as_deref().filter(|_| test);
        let linker = test_linker.unwrap_or(&clang);
        args.extend([
            "-C".into(),
            format!("linker={linker}"),
            "-C".into(),
            "link-arg=-fsanitize=numerical".into(),
            "-C".into(),
            "debuginfo=1".into(),
        ]);
        if shadow_linker.is_some() && (test || library) {
            args.extend(["-C".into(), "codegen-units=8".into()]);
        }
        if test_linker.is_some()
            || (library && std::env::var_os("ANTECEDENT_NUMERIC_SHADOW_IR").is_some())
        {
            args.extend([
                "--emit=llvm-ir".into(), "-C".into(), "split-debuginfo=off".into(),
            ]);
        }
    }
    let enabled = (library || test)
        && std::env::var_os("ANTECEDENT_NUMERIC_COVERAGE").is_some();
    if enabled {
        args.extend([
            "-C".into(),
            "instrument-coverage".into(),
            "-Z".into(),
            "coverage-options=branch".into(),
        ]);
    }
    let features = args
        .windows(2)
        .filter(|pair| pair[0] == "--cfg")
        .filter_map(|pair| pair[1].strip_prefix("feature=\"")?.strip_suffix('"').map(str::to_owned))
        .collect();
    let target = args
        .windows(2)
        .find(|pair| pair[0] == "--target")
        .map_or_else(|| "host".to_owned(), |pair| pair[1].clone());
    let root = std::env::var_os("ANTECEDENT_NUMERIC_ROOT").expect("inventory workspace root");
    let output = std::env::var_os("ANTECEDENT_NUMERIC_INVENTORY").expect("inventory output");
    run_compiler(
        &args,
        &mut Inventory {
            root: root.into(),
            output: output.into(),
            collect_references: std::env::var_os("ANTECEDENT_NUMERIC_REFERENCES").is_some(),
            features,
            target,
        },
    );
}
