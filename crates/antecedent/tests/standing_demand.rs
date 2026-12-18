//! Derive claim demands from production syntax. Check form constraints,
//! terminal functionals and program families independently of producer names.
//! Actual publication needs its own execution and restoration checks.
// SPDX-License-Identifier: MIT OR Apache-2.0

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use quote::ToTokens as _;
use syn::visit::{self, Visit};

/// The construction forms that state a claim demand, with the field that holds it.
const FORMS: [(&str, &str); 5] = [
    ("ClaimDemand", "kind"),
    ("TerminalSpec", "claim"),
    ("ParentSpec", "claim"),
    ("MeasuredIntervalProgram", "claim"),
    ("PointProgram", "claim"),
];

/// One construction that states a claim demand.
#[derive(Clone, Debug)]
struct Construction {
    /// File under `src/`, with `/` separators.
    file: String,
    /// Name of the enclosing function.
    function: String,
    /// The construction form (`ClaimDemand`, `TerminalSpec`, ...).
    form: &'static str,
    /// The demand's expression, whitespace and comments removed.
    kind: String,
    /// A terminal spec's `functional` expression, the same way.
    functional: String,
    /// Program cells named in the enclosing function up to the end of the construction.
    cells: Vec<String>,
}

const fn is_ident(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// Whether an attribute list marks an item as compiled only for tests.
fn test_only(attributes: &[syn::Attribute]) -> bool {
    attributes.iter().any(|attribute| {
        let syn::Meta::List(list) = &attribute.meta else { return false };
        if !list.path.is_ident("cfg") {
            return false;
        }
        let condition = squeeze(&list.tokens.to_string());
        condition == "test" || condition.starts_with("all(test,")
    })
}

/// `text` with every whitespace character removed.
fn squeeze(text: &str) -> String {
    text.split_whitespace().collect()
}

/// A demand expression as source text, whitespace removed.
fn render(expression: &syn::Expr) -> String {
    squeeze(&expression.to_token_stream().to_string())
}

/// Walks the production items of a file, naming each construction that states a demand.
struct Collector<'a> {
    file: &'a str,
    /// The enclosing functions, innermost last, each with the program cells named in it so far.
    functions: Vec<(String, BTreeSet<String>)>,
    /// Program cells named outside any function so far.
    loose: BTreeSet<String>,
    out: Vec<Construction>,
}

impl Collector<'_> {
    fn within(
        &mut self,
        name: &syn::Ident,
        attributes: &[syn::Attribute],
        walk: impl FnOnce(&mut Self),
    ) {
        if test_only(attributes) {
            return;
        }
        self.functions.push((name.to_string(), BTreeSet::new()));
        walk(self);
        self.functions.pop();
    }

    fn cells(&mut self) -> &mut BTreeSet<String> {
        self.functions.last_mut().map_or(&mut self.loose, |(_, cells)| cells)
    }
}

impl<'ast> Visit<'ast> for Collector<'_> {
    fn visit_item_fn(&mut self, node: &'ast syn::ItemFn) {
        self.within(&node.sig.ident, &node.attrs, |this| visit::visit_item_fn(this, node));
    }

    fn visit_impl_item_fn(&mut self, node: &'ast syn::ImplItemFn) {
        self.within(&node.sig.ident, &node.attrs, |this| visit::visit_impl_item_fn(this, node));
    }

    fn visit_trait_item_fn(&mut self, node: &'ast syn::TraitItemFn) {
        self.within(&node.sig.ident, &node.attrs, |this| visit::visit_trait_item_fn(this, node));
    }

    fn visit_item_mod(&mut self, node: &'ast syn::ItemMod) {
        if !test_only(&node.attrs) {
            visit::visit_item_mod(self, node);
        }
    }

    fn visit_item_impl(&mut self, node: &'ast syn::ItemImpl) {
        if !test_only(&node.attrs) {
            // Several routes in the same file use a method named compile.
            // Retain the owner so their expected publications cannot be exchanged.
            let start = self.out.len();
            visit::visit_item_impl(self, node);
            if let syn::Type::Path(ty) = node.self_ty.as_ref()
                && let Some(owner) = ty.path.segments.last()
            {
                for construction in &mut self.out[start..] {
                    construction.function = format!("{}::{}", owner.ident, construction.function);
                }
            }
        }
    }

    fn visit_item_const(&mut self, node: &'ast syn::ItemConst) {
        if !test_only(&node.attrs) {
            visit::visit_item_const(self, node);
        }
    }

    fn visit_item_static(&mut self, node: &'ast syn::ItemStatic) {
        if !test_only(&node.attrs) {
            visit::visit_item_static(self, node);
        }
    }

    fn visit_local(&mut self, node: &'ast syn::Local) {
        if !test_only(&node.attrs) {
            visit::visit_local(self, node);
        }
    }

    fn visit_field_value(&mut self, node: &'ast syn::FieldValue) {
        if !test_only(&node.attrs) {
            visit::visit_field_value(self, node);
        }
    }

    fn visit_path(&mut self, node: &'ast syn::Path) {
        let names: Vec<String> = node.segments.iter().map(|s| s.ident.to_string()).collect();
        for pair in names.windows(2) {
            if pair[0] == "ProgramCell" {
                self.cells().insert(pair[1].clone());
            }
        }
        visit::visit_path(self, node);
    }

    fn visit_expr_struct(&mut self, node: &'ast syn::ExprStruct) {
        // Children first, so the cells named inside the literal count as seen at its end.
        visit::visit_expr_struct(self, node);
        let Some(last) = node.path.segments.last() else { return };
        let Some(&(form, field)) = FORMS.iter().find(|(form, _)| last.ident == form) else {
            return;
        };
        let read = |name: &str| {
            node.fields
                .iter()
                .find(|value| matches!(&value.member, syn::Member::Named(id) if id == name))
                .map_or_else(|| "<absent>".to_owned(), |value| render(&value.expr))
        };
        let (function, cells) = self.functions.last().map_or_else(
            || ("<none>".to_owned(), self.loose.clone()),
            |(n, c)| (n.clone(), c.clone()),
        );
        self.out.push(Construction {
            file: self.file.to_owned(),
            function,
            form,
            kind: read(field),
            functional: if form == "TerminalSpec" { read("functional") } else { String::new() },
            cells: cells.into_iter().collect(),
        });
    }
}

/// Every construction stating a claim demand in `text` (the file `file`), outside the items
/// compiled only for tests.
fn constructions(file: &str, text: &str) -> Vec<Construction> {
    let parsed = syn::parse_file(text).unwrap_or_else(|error| panic!("{file}: {error}"));
    if test_only(&parsed.attrs) {
        return Vec::new();
    }
    let mut collector =
        Collector { file, functions: Vec::new(), loose: BTreeSet::new(), out: Vec::new() };
    collector.visit_file(&parsed);
    collector.out
}

fn sources(dir: &Path, root: &Path, out: &mut Vec<(String, String)>) {
    let mut entries: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap_or_else(|error| panic!("{}: {error}", dir.display()))
        .map(|entry| entry.expect("a directory entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            sources(&path, root, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            let relative = path.strip_prefix(root).expect("under src");
            let name = relative
                .components()
                .map(|c| c.as_os_str().to_string_lossy())
                .collect::<Vec<_>>()
                .join("/");
            let text = std::fs::read_to_string(&path).expect("a UTF-8 source file");
            out.push((name, text));
        }
    }
}

fn src() -> PathBuf {
    Path::new(
        std::env::var("CARGO_MANIFEST_DIR")
            .expect("cargo sets CARGO_MANIFEST_DIR when it runs tests")
            .leak() as &'static str,
    )
    .join("src")
}

/// Every construction stating a claim demand in the crate.
fn scan() -> Vec<Construction> {
    let root = src();
    let mut files = Vec::new();
    sources(&root, &root, &mut files);
    // A route's demand is what its production code states: test modules and test files build
    // demands as fixtures and are not routes.
    files
        .iter()
        .filter(|(name, _)| !name.ends_with("tests.rs") && !name.contains("/tests/"))
        .flat_map(|(name, text)| constructions(name, text))
        .collect()
}

/// The publication a demand expression states, normalized for comparison.
fn publication(kind: &str) -> String {
    let kind = kind.replace("antecedent_contract::", "");
    let fixed = kind
        .strip_prefix("Some(")
        .and_then(|rest| rest.strip_suffix(')'))
        .filter(|inner| inner.starts_with("ClaimKind::") && inner[11..].bytes().all(is_ident))
        .unwrap_or(&kind);
    let named = match fixed {
        "ClaimKind::PolicyValue" => Some("decision"),
        "ClaimKind::Point" => Some("point"),
        "ClaimKind::Bounds" => Some("bounds"),
        "ClaimKind::Response" => Some("response"),
        "ClaimKind::Associational" => Some("association"),
        "ClaimKind::Mixture" => Some("mixture"),
        "None" => Some("none"),
        "spec.claim" | "Some(self.claim)" => Some("forwarded"),
        "status.map(claim_kind)" | "Some(cell.claim)" | "Some(kind)" => Some("sealed"),
        _ => None,
    };
    if let Some(named) = named {
        return named.to_owned();
    }
    let mut kinds: Vec<&str> = kind
        .match_indices("ClaimKind::")
        .map(|(at, _)| {
            let rest = &kind[at + 11..];
            &rest[..rest.bytes().position(|b| !is_ident(b)).unwrap_or(rest.len())]
        })
        .collect();
    kinds.sort_unstable();
    kinds.dedup();
    format!("derived:{}", kinds.join(","))
}

/// Route families by program cell, read from the generator table (rows `Cell => Family;`).
fn families() -> BTreeMap<String, String> {
    fn rows(stream: proc_macro2::TokenStream, out: &mut BTreeMap<String, String>) {
        use proc_macro2::TokenTree::{Group, Ident, Punct};
        let tokens: Vec<_> = stream.into_iter().collect();
        for window in tokens.windows(5) {
            if let [Ident(cell), Punct(eq), Punct(gt), Ident(family), Punct(end)] = window
                && (eq.as_char(), gt.as_char(), end.as_char()) == ('=', '>', ';')
            {
                out.insert(cell.to_string(), family.to_string());
            }
        }
        for token in tokens {
            if let Group(group) = token {
                rows(group.stream(), out);
            }
        }
    }
    let text = std::fs::read_to_string(src().join("analysis/lowering/program_families.rs"))
        .expect("the program family table");
    let parsed = syn::parse_file(&text).expect("the program family table parses");
    let mut out = BTreeMap::new();
    for item in &parsed.items {
        if let syn::Item::Macro(table) = item {
            rows(table.mac.tokens.clone(), &mut out);
        }
    }
    out
}

fn valid_form(form: &str, kind: &str) -> bool {
    let claim = publication(kind);
    match form {
        "ParentSpec" => matches!(claim.as_str(), "none" | "decision"),
        "MeasuredIntervalProgram" => matches!(claim.as_str(), "point" | "response"),
        "PointProgram" => matches!(claim.as_str(), "point" | "response" | "mixture"),
        // The functional and family checks below further constrain these generic forms.
        "ClaimDemand" | "TerminalSpec" => claim != "derived:",
        _ => false,
    }
}

#[test]
fn demand_constructions_respect_their_program_form() {
    let found = scan();
    assert!(!found.is_empty());
    for c in found {
        assert!(valid_form(c.form, &c.kind), "invalid demand {c:?}");
    }
    assert!(!valid_form("PointProgram", "ClaimKind::Bounds"));
    assert!(!valid_form("ParentSpec", "ClaimKind::Response"));
    assert!(!valid_form("ClaimDemand", "<absent>"));
}

#[test]
fn a_terminal_program_demands_the_kind_its_functional_publishes() {
    let mut wrong = Vec::new();
    for c in scan().into_iter().filter(|c| c.form == "TerminalSpec") {
        let publication = publication(&c.kind);
        let functional = c.functional.rsplit("::").next().unwrap_or("").to_owned();
        let admitted: &[&str] = match functional.as_str() {
            // An identified set is bounds, never a point or a decision value.
            "IdentifiedSet" => &["bounds"],
            // A description of the observed law is never a causal point.
            "Association" => &["association", "bounds"],
            // A search, plan, chain adaptation or obligation list publishes no claim.
            "StructureSearch" | "PropagatedChain" | "InterventionalDistribution" => &["none"],
            "PolicyValue" | "RegimeValue" => &["decision", "point", "forwarded"],
            // A counterfactual or path-specific contrast is a causal point.
            "Counterfactual" | "PathSpecific" => &["point"],
            // The declared-observation route picks its functional per query form (a variable,
            // not a literal), and its claim is a mixture for a posterior reading, else a point.
            "functional" => &["derived:Mixture,Point"],
            _ => &[],
        };
        if !admitted.contains(&publication.as_str())
            || (publication == "bounds"
                && functional != "IdentifiedSet"
                && functional != "Association")
        {
            wrong.push(format!(
                "{}::{}: {} demands {}",
                c.file, c.function, c.functional, publication
            ));
        }
    }
    assert!(wrong.is_empty(), "terminal demands that disagree with their functional: {wrong:#?}");
}

#[test]
fn an_associational_program_never_demands_a_causal_claim() {
    let families = families();
    assert!(families.len() >= 100, "the program family table was not read");
    let mut wrong = Vec::new();
    for c in scan() {
        let associational: Vec<&String> = c
            .cells
            .iter()
            .filter(|cell| families.get(*cell).is_some_and(|f| f == "Associational"))
            .collect();
        if associational.is_empty() {
            continue;
        }
        let publication = publication(&c.kind);
        if !["association", "bounds", "none"].contains(&publication.as_str()) {
            wrong.push(format!(
                "{}::{} ({associational:?}) demands {publication}",
                c.file, c.function
            ));
        }
    }
    assert!(wrong.is_empty(), "associational programs demanding a causal claim: {wrong:#?}");
}

#[test]
fn the_demand_scan_reads_every_construction_form() {
    let text = r#"
pub struct ClaimDemand { kind: Option<ClaimKind> }
impl ClaimDemand { fn kind(&self) {} }
fn signature() -> ClaimDemand { todo!() }
fn accessor(&self) -> &ClaimDemand { todo!() }
fn plain() {
    let a = ClaimDemand { uncertainty: UncertaintyReading::None, kind: Some(ClaimKind::Bounds) };
}
fn shorthand(kind: Option<ClaimKind>) {
    let b = ClaimDemand {
        uncertainty, // a kind: Some(ClaimKind::Point), in a comment
        kind,
    };
}
fn nested() {
    let c = ClaimDemand {
        uncertainty: UncertaintyReading::None,
        kind: Some(match target { Target { kind: Inner::Set, .. } => ClaimKind::Bounds, _ => ClaimKind::Response }),
    };
    let d = lower(TerminalSpec { cell: ProgramCell::Example, plan_id: "a{b,c}", functional: FunctionalKind::Association, claim: None });
}
"#;
    let found = constructions("example.rs", text);
    let summary: Vec<(String, &str, String)> =
        found.iter().map(|c| (c.function.clone(), c.form, publication(&c.kind))).collect();
    assert_eq!(
        summary,
        vec![
            ("plain".to_owned(), "ClaimDemand", "bounds".to_owned()),
            ("shorthand".to_owned(), "ClaimDemand", "derived:".to_owned()),
            ("nested".to_owned(), "ClaimDemand", "derived:Bounds,Response".to_owned()),
            ("nested".to_owned(), "TerminalSpec", "none".to_owned()),
        ]
    );
    assert_eq!(found[3].functional, "FunctionalKind::Association");
    assert_eq!(found[3].cells, vec!["Example".to_owned()]);
    // A demand edited to another kind is another publication.
    assert_eq!(publication("Some(ClaimKind::Point)"), "point");
    assert_eq!(publication("Some(antecedent_contract::ClaimKind::PolicyValue)"), "decision");
    assert_eq!(publication("ClaimKind::Mixture"), "mixture");
}
