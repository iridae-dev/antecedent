//! PyO3 typed graph wrappers (`Dag`, `Cpdag`, `Pag`, `Admg`, `TemporalDag`).
//!
// SPDX-License-Identifier: MIT OR Apache-2.0

use antecedent::graph::{
    Dag as RustDag, DenseNodeId, Endpoint, Lag, MarkedEdge, MiddleMark, NodeRef,
    TemporalAdmg as RustTemporalAdmg, TemporalDag as RustTemporalDag,
};
use antecedent::io::{
    admg_to_dot as facade_admg_to_dot, admg_to_gml as facade_admg_to_gml,
    admg_to_json as facade_admg_to_json,
    admg_to_networkx_node_link as facade_admg_to_networkx_node_link,
    admg_with_names_from_dot as facade_admg_with_names_from_dot,
    admg_with_names_from_gml as facade_admg_with_names_from_gml,
    admg_with_names_from_json as facade_admg_with_names_from_json,
    admg_with_names_from_networkx_node_link as facade_admg_with_names_from_networkx_node_link,
    cpdag_to_dot as facade_cpdag_to_dot, cpdag_to_gml as facade_cpdag_to_gml,
    cpdag_to_json as facade_cpdag_to_json,
    cpdag_to_networkx_node_link as facade_cpdag_to_networkx_node_link,
    cpdag_with_names_from_dot as facade_cpdag_with_names_from_dot,
    cpdag_with_names_from_gml as facade_cpdag_with_names_from_gml,
    cpdag_with_names_from_json as facade_cpdag_with_names_from_json,
    cpdag_with_names_from_networkx_node_link as facade_cpdag_with_names_from_networkx_node_link,
    dag_to_dot as facade_dag_to_dot, dag_to_gml as facade_dag_to_gml,
    dag_to_json as facade_dag_to_json,
    dag_to_networkx_adjacency as facade_dag_to_networkx_adjacency,
    dag_to_networkx_node_link as facade_dag_to_networkx_node_link,
    dag_with_names_from_dot as facade_dag_with_names_from_dot,
    dag_with_names_from_gml as facade_dag_with_names_from_gml,
    dag_with_names_from_json as facade_dag_with_names_from_json,
    dag_with_names_from_networkx_adjacency as facade_dag_with_names_from_networkx_adjacency,
    dag_with_names_from_networkx_node_link as facade_dag_with_names_from_networkx_node_link,
    pag_to_dot as facade_pag_to_dot, pag_to_gml as facade_pag_to_gml,
    pag_to_json as facade_pag_to_json,
    pag_to_networkx_node_link as facade_pag_to_networkx_node_link,
    pag_with_names_from_dot as facade_pag_with_names_from_dot,
    pag_with_names_from_gml as facade_pag_with_names_from_gml,
    pag_with_names_from_json as facade_pag_with_names_from_json,
    pag_with_names_from_networkx_node_link as facade_pag_with_names_from_networkx_node_link,
};
use antecedent::prelude::VariableId;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyType};

use crate::{CausalGraphError, py_err};

fn unknown_node(name: &str) -> PyErr {
    CausalGraphError::new_err(format!("unknown node '{name}'"))
}

fn parse_endpoint(s: &str) -> PyResult<Endpoint> {
    match s.to_ascii_lowercase().as_str() {
        "tail" => Ok(Endpoint::Tail),
        "arrow" => Ok(Endpoint::Arrow),
        "circle" => Ok(Endpoint::Circle),
        "conflict" => Ok(Endpoint::Conflict),
        other => Err(crate::value_err(format!(
            "unknown endpoint mark '{other}' (expected tail|arrow|circle|conflict)"
        ))),
    }
}

fn endpoint_str(e: Endpoint) -> &'static str {
    match e {
        Endpoint::Tail => "tail",
        Endpoint::Arrow => "arrow",
        Endpoint::Circle => "circle",
        Endpoint::Conflict => "conflict",
    }
}

fn cpdag_mark_str(edge: MarkedEdge) -> &'static str {
    if edge.is_undirected() {
        "undirected"
    } else if edge.is_conflict() {
        "conflict"
    } else if edge.parent_child().is_some() {
        "directed"
    } else {
        "other"
    }
}

/// Validate that a names list matches the graph's node count.
///
/// Every constructor that builds a graph from parsed names (as opposed to
/// user-supplied names checked elsewhere) must uphold this invariant.
/// Node names identify nodes, so each must be non-empty and appear once.
fn validate_names<'a>(
    names: &'a [String],
    mut insert: impl FnMut(&'a str, usize) -> bool,
) -> PyResult<()> {
    for (i, name) in names.iter().enumerate() {
        if name.is_empty() {
            return Err(crate::value_err("node names must be non-empty"));
        }
        if !insert(name, i) {
            return Err(crate::value_err(format!("duplicate node name {name:?}")));
        }
    }
    Ok(())
}

fn require_unique_names(names: &[String]) -> PyResult<()> {
    let mut seen = std::collections::HashSet::with_capacity(names.len());
    validate_names(names, |name, _| seen.insert(name))
}

fn index_names(names: &[String]) -> PyResult<std::collections::HashMap<&str, usize>> {
    let mut index = std::collections::HashMap::with_capacity(names.len());
    validate_names(names, |name, i| index.insert(name, i).is_none())?;
    Ok(index)
}

fn check_names_len(names: &[String], node_count: usize) -> PyResult<()> {
    require_unique_names(names)?;
    if names.len() != node_count {
        return Err(crate::value_err(format!(
            "names length {} must equal node_count {}",
            names.len(),
            node_count
        )));
    }
    Ok(())
}

/// DOT, JSON, GML, and NetworkX node-link on a second `#[pymethods]` impl.
///
/// `multiple-pymethods` is what lets this sit beside each graph's other
/// methods. Names, parameters, and the name-length check are the same.
macro_rules! named_graph_text {
    (
        $ty:ident,
        $field:ident,
        $from_dot:path,
        $to_dot:path,
        $from_json:path,
        $to_json:path,
        $from_gml:path,
        $to_gml:path,
        $from_nx:path,
        $to_nx:path
    ) => {
        #[pymethods]
        impl $ty {
            #[classmethod]
            fn from_dot(_cls: &Bound<'_, PyType>, dot: &str) -> PyResult<Self> {
                crate::catch_ffi(|| {
                    let (g, names) = $from_dot(dot).map_err(py_err)?;
                    check_names_len(&names, g.node_count())?;
                    Ok(Self { $field: g, names })
                })
            }

            fn to_dot(&self) -> PyResult<String> {
                $to_dot(&self.$field, Some(self.names.as_slice())).map_err(py_err)
            }

            #[classmethod]
            fn from_json(_cls: &Bound<'_, PyType>, json: &str) -> PyResult<Self> {
                crate::catch_ffi(|| {
                    let (g, names) = $from_json(json).map_err(py_err)?;
                    check_names_len(&names, g.node_count())?;
                    Ok(Self { $field: g, names })
                })
            }

            fn to_json(&self) -> PyResult<String> {
                $to_json(&self.$field, Some(self.names.as_slice())).map_err(py_err)
            }

            #[classmethod]
            fn from_gml(_cls: &Bound<'_, PyType>, gml: &str) -> PyResult<Self> {
                crate::catch_ffi(|| {
                    let (g, names) = $from_gml(gml).map_err(py_err)?;
                    check_names_len(&names, g.node_count())?;
                    Ok(Self { $field: g, names })
                })
            }

            fn to_gml(&self) -> PyResult<String> {
                $to_gml(&self.$field, Some(self.names.as_slice())).map_err(py_err)
            }

            #[classmethod]
            fn from_networkx_node_link(_cls: &Bound<'_, PyType>, json: &str) -> PyResult<Self> {
                crate::catch_ffi(|| {
                    let (g, names) = $from_nx(json).map_err(py_err)?;
                    check_names_len(&names, g.node_count())?;
                    Ok(Self { $field: g, names })
                })
            }

            fn to_networkx_node_link(&self) -> PyResult<String> {
                $to_nx(&self.$field, Some(self.names.as_slice())).map_err(py_err)
            }
        }
    };
}

/// Format a lagged node as ``"name[t]"`` (lag 0) or ``"name[t-N]"`` (lag > 0).
fn lagged_node_name(name: &str, lag: u32) -> String {
    if lag == 0 { format!("{name}[t]") } else { format!("{name}[t-{lag}]") }
}

fn dense_index(index: usize) -> PyResult<u32> {
    u32::try_from(index)
        .map_err(|_| CausalGraphError::new_err(format!("node index {index} does not fit in u32")))
}

fn dense_id(index: usize) -> PyResult<DenseNodeId> {
    dense_index(index).map(DenseNodeId::from_raw)
}

fn variable_id(index: usize) -> PyResult<VariableId> {
    dense_index(index).map(VariableId::from_raw)
}

fn resolve_name_index(names: &[String], name: &str) -> PyResult<DenseNodeId> {
    match names.iter().position(|n| n == name) {
        Some(i) => dense_id(i),
        None => Err(unknown_node(name)),
    }
}

fn id_name(names: &[String], id: DenseNodeId) -> PyResult<String> {
    names
        .get(id.as_usize())
        .cloned()
        .ok_or_else(|| CausalGraphError::new_err(format!("dense id {} out of range", id.raw())))
}

/// Named static DAG.
#[pyclass(name = "Dag", from_py_object)]
#[derive(Clone)]
pub struct Dag {
    pub(crate) dag: RustDag,
    pub(crate) names: Vec<String>,
}

impl Dag {
    /// Resolve a variable name to a dense node id.
    pub(crate) fn name_index(&self, name: &str) -> PyResult<DenseNodeId> {
        resolve_name_index(&self.names, name)
    }

    pub(crate) fn from_rust(dag: RustDag, names: Vec<String>) -> PyResult<Self> {
        check_names_len(&names, dag.node_count())?;
        Ok(Self { dag, names })
    }
}

#[pymethods]
impl Dag {
    #[classmethod]
    fn from_edges(
        _cls: &Bound<'_, PyType>,
        names: Vec<String>,
        edges: Vec<(String, String)>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            let index = index_names(&names)?;
            let n = u32::try_from(names.len()).map_err(|_| crate::value_err("too many nodes"))?;
            let resolve = |name: &str| {
                index.get(name).copied().ok_or_else(|| unknown_node(name)).and_then(dense_id)
            };
            let mut resolved = Vec::with_capacity(edges.len());
            for (from, to) in &edges {
                match resolve(from).and_then(|from| resolve(to).map(|to| (from, to))) {
                    Ok(edge) => resolved.push(edge),
                    Err(error) => {
                        // A bad earlier edge takes precedence over a later unknown name.
                        RustDag::from_indexed_edges(n, &resolved).map_err(py_err)?;
                        return Err(error);
                    }
                }
            }
            let dag = RustDag::from_indexed_edges(n, &resolved).map_err(py_err)?;
            Ok(Self { dag, names })
        })
    }

    fn nodes(&self) -> Vec<String> {
        self.names.clone()
    }

    fn edges(&self) -> PyResult<Vec<(String, String)>> {
        crate::catch_ffi(|| {
            let mut out = Vec::new();
            for e in self.dag.edges() {
                let Some((from, to)) = e.parent_child() else {
                    continue;
                };
                out.push((id_name(&self.names, from)?, id_name(&self.names, to)?));
            }
            Ok(out)
        })
    }

    fn parents(&self, name: &str) -> PyResult<Vec<String>> {
        let id = self.name_index(name)?;
        self.dag.parents(id).iter().map(|&p| id_name(&self.names, p)).collect()
    }

    fn children(&self, name: &str) -> PyResult<Vec<String>> {
        let id = self.name_index(name)?;
        self.dag.children(id).iter().map(|&c| id_name(&self.names, c)).collect()
    }

    fn node_count(&self) -> usize {
        self.dag.node_count()
    }

    #[classmethod]
    fn from_networkx_adjacency(_cls: &Bound<'_, PyType>, json: &str) -> PyResult<Self> {
        let (dag, names) = facade_dag_with_names_from_networkx_adjacency(json).map_err(py_err)?;
        Self::from_rust(dag, names)
    }

    fn to_networkx_adjacency(&self) -> PyResult<String> {
        facade_dag_to_networkx_adjacency(&self.dag, Some(self.names.as_slice())).map_err(py_err)
    }

    /// Whether ``x`` is d-separated from ``y`` given ``z``.
    #[pyo3(signature = (x, y, z=None))]
    fn d_separated(&self, x: &str, y: &str, z: Option<Vec<String>>) -> PyResult<bool> {
        crate::catch_ffi(|| {
            use antecedent::graph::DSeparationWorkspace;
            let xid = self.name_index(x)?;
            let yid = self.name_index(y)?;
            let mut zids = Vec::new();
            if let Some(names) = z {
                for n in names {
                    zids.push(self.name_index(&n)?);
                }
            }
            let mut ws = DSeparationWorkspace::default();
            self.dag.is_d_separated(xid, yid, &zids, &mut ws).map_err(py_err)
        })
    }

    /// Latent-project onto ``observed`` variable names; returns an ``Admg``.
    fn latent_project(&self, observed: Vec<String>) -> PyResult<Admg> {
        crate::catch_ffi(|| {
            use antecedent::graph::latent_project;
            let mut obs = Vec::with_capacity(observed.len());
            let mut obs_names = Vec::with_capacity(observed.len());
            for n in &observed {
                obs.push(self.name_index(n)?);
                obs_names.push(n.clone());
            }
            let admg = latent_project(&self.dag, &obs).map_err(py_err)?;
            Ok(Admg { admg, names: obs_names })
        })
    }

    fn __repr__(&self) -> String {
        format!("Dag(nodes={}, edges={})", self.dag.node_count(), self.dag.edges().count())
    }

    /// Number of nodes in the graph.
    fn __len__(&self) -> usize {
        self.dag.node_count()
    }

    /// Whether ``name`` is a node in the graph (node membership, not edge membership).
    fn __contains__(&self, name: &str) -> bool {
        self.names.iter().any(|n| n == name)
    }

    /// Iterate over node names in stable order.
    fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        crate::catch_ffi(|| {
            let py = slf.py();
            let list = PyList::new(py, slf.names.clone())?;
            Ok(list.try_iter()?.into_any().unbind())
        })
    }
}

/// Named static CPDAG.
#[pyclass(name = "Cpdag", from_py_object)]
#[derive(Clone)]
pub struct Cpdag {
    pub(crate) cpdag: antecedent::graph::Cpdag,
    pub(crate) names: Vec<String>,
}

impl Cpdag {
    pub(crate) fn name_index(&self, name: &str) -> PyResult<DenseNodeId> {
        resolve_name_index(&self.names, name)
    }
}

#[pymethods]
impl Cpdag {
    #[classmethod]
    #[pyo3(signature = (names, directed, undirected=None))]
    fn from_directed_undirected(
        _cls: &Bound<'_, PyType>,
        names: Vec<String>,
        directed: Vec<(String, String)>,
        undirected: Option<Vec<(String, String)>>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            require_unique_names(&names)?;
            let n = u32::try_from(names.len()).map_err(|_| crate::value_err("too many nodes"))?;
            let mut g = antecedent::graph::Cpdag::with_variables(n);
            for (from, to) in &directed {
                let f = resolve_name_index(&names, from)?;
                let t = resolve_name_index(&names, to)?;
                g.insert_directed(f, t).map_err(py_err)?;
            }
            if let Some(undirected) = undirected {
                for (a, b) in &undirected {
                    let ia = resolve_name_index(&names, a)?;
                    let ib = resolve_name_index(&names, b)?;
                    g.insert_undirected(ia, ib).map_err(py_err)?;
                }
            }
            Ok(Self { cpdag: g, names })
        })
    }

    #[classmethod]
    fn from_edges(
        _cls: &Bound<'_, PyType>,
        names: Vec<String>,
        edges: Vec<(String, String, String)>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            require_unique_names(&names)?;
            let n = u32::try_from(names.len()).map_err(|_| crate::value_err("too many nodes"))?;
            let mut g = antecedent::graph::Cpdag::with_variables(n);
            for (from, to, kind) in &edges {
                let f = resolve_name_index(&names, from)?;
                let t = resolve_name_index(&names, to)?;
                match kind.to_ascii_lowercase().as_str() {
                    "directed" => g.insert_directed(f, t).map_err(py_err)?,
                    "undirected" => g.insert_undirected(f, t).map_err(py_err)?,
                    other => {
                        return Err(crate::value_err(format!(
                            "unknown edge kind '{other}' (expected directed|undirected)"
                        )));
                    }
                }
            }
            Ok(Self { cpdag: g, names })
        })
    }

    fn nodes(&self) -> Vec<String> {
        self.names.clone()
    }

    fn edges(&self) -> PyResult<Vec<(String, String, String)>> {
        crate::catch_ffi(|| {
            let mut out = Vec::new();
            for e in self.cpdag.edges() {
                let mark = cpdag_mark_str(e);
                if let Some((from, to)) = e.parent_child() {
                    out.push((
                        id_name(&self.names, from)?,
                        id_name(&self.names, to)?,
                        mark.to_string(),
                    ));
                } else {
                    out.push((
                        id_name(&self.names, e.a)?,
                        id_name(&self.names, e.b)?,
                        mark.to_string(),
                    ));
                }
            }
            Ok(out)
        })
    }

    fn parents(&self, name: &str) -> PyResult<Vec<String>> {
        let id = self.name_index(name)?;
        self.cpdag.parents(id).into_iter().map(|p| id_name(&self.names, p)).collect()
    }

    fn children(&self, name: &str) -> PyResult<Vec<String>> {
        let id = self.name_index(name)?;
        self.cpdag.children(id).into_iter().map(|c| id_name(&self.names, c)).collect()
    }

    fn undirected_neighbors(&self, name: &str) -> PyResult<Vec<String>> {
        let id = self.name_index(name)?;
        self.cpdag.undirected_neighbors(id).into_iter().map(|n| id_name(&self.names, n)).collect()
    }

    /// Orient pending undirected edges as `(from, to)` pairs, in order. The class itself
    /// refuses an orientation of an edge that is not undirected and one that would close a
    /// directed cycle.
    fn orient(&self, orientations: Vec<(String, String)>) -> PyResult<Self> {
        crate::catch_ffi(|| {
            let mut graph = self.cpdag.clone();
            for (from, to) in &orientations {
                let f = resolve_name_index(&self.names, from)?;
                let t = resolve_name_index(&self.names, to)?;
                graph.orient_undirected(f, t).map_err(|error| match error {
                    antecedent::graph::GraphError::Cycle { .. } => crate::value_err(format!(
                        "orienting '{from}'->'{to}' would create a directed cycle"
                    )),
                    other => py_err(other),
                })?;
            }
            Ok(Self { cpdag: graph, names: self.names.clone() })
        })
    }

    fn try_into_dag(&self) -> PyResult<Dag> {
        let dag = self.cpdag.try_into_dag().map_err(py_err)?;
        Dag::from_rust(dag, self.names.clone())
    }

    fn node_count(&self) -> usize {
        self.cpdag.node_count()
    }

    fn __repr__(&self) -> String {
        format!("Cpdag(nodes={}, edges={})", self.cpdag.node_count(), self.cpdag.edges().len())
    }

    /// Number of nodes in the graph.
    fn __len__(&self) -> usize {
        self.cpdag.node_count()
    }

    /// Whether ``name`` is a node in the graph (node membership, not edge membership).
    fn __contains__(&self, name: &str) -> bool {
        self.names.iter().any(|n| n == name)
    }

    /// Iterate over node names in stable order.
    fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        crate::catch_ffi(|| {
            let py = slf.py();
            let list = PyList::new(py, slf.names.clone())?;
            Ok(list.try_iter()?.into_any().unbind())
        })
    }
}

/// Named static PAG.
#[pyclass(name = "Pag", from_py_object)]
#[derive(Clone)]
pub struct Pag {
    pub(crate) pag: antecedent::graph::Pag,
    pub(crate) names: Vec<String>,
}

impl Pag {
    pub(crate) fn name_index(&self, name: &str) -> PyResult<DenseNodeId> {
        resolve_name_index(&self.names, name)
    }

    fn separation_query(
        &self,
        x: &str,
        y: &str,
        z: Option<Vec<String>>,
    ) -> PyResult<(DenseNodeId, DenseNodeId, Vec<DenseNodeId>)> {
        let z = z.unwrap_or_default();
        let zids = z.iter().map(|n| self.name_index(n)).collect::<PyResult<Vec<_>>>()?;
        Ok((self.name_index(x)?, self.name_index(y)?, zids))
    }
}

#[pymethods]
impl Pag {
    #[classmethod]
    fn from_marked_edges(
        _cls: &Bound<'_, PyType>,
        names: Vec<String>,
        edges: Vec<(String, String, String, String)>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            require_unique_names(&names)?;
            let n = u32::try_from(names.len()).map_err(|_| crate::value_err("too many nodes"))?;
            let mut g = antecedent::graph::Pag::with_variables(n);
            for (a, b, at_a, at_b) in &edges {
                let ia = resolve_name_index(&names, a)?;
                let ib = resolve_name_index(&names, b)?;
                let edge = MarkedEdge {
                    a: ia,
                    b: ib,
                    at_a: parse_endpoint(at_a)?,
                    at_b: parse_endpoint(at_b)?,
                    middle: MiddleMark::Empty,
                };
                g.insert_marked(edge).map_err(py_err)?;
            }
            Ok(Self { pag: g, names })
        })
    }

    fn nodes(&self) -> Vec<String> {
        self.names.clone()
    }

    fn neighbors(&self, name: &str) -> PyResult<Vec<(String, String, String)>> {
        crate::catch_ffi(|| {
            let id = self.name_index(name)?;
            let mut out = Vec::new();
            for (nbr, at_self, at_nbr) in self.pag.neighbors(id) {
                out.push((
                    id_name(&self.names, nbr)?,
                    endpoint_str(at_self).to_string(),
                    endpoint_str(at_nbr).to_string(),
                ));
            }
            Ok(out)
        })
    }

    fn directed_children(&self, name: &str) -> PyResult<Vec<String>> {
        let id = self.name_index(name)?;
        self.pag.directed_children(id).into_iter().map(|c| id_name(&self.names, c)).collect()
    }

    fn node_count(&self) -> usize {
        self.pag.node_count()
    }

    /// Whether ``x`` and ``y`` are m-separated given ``z`` in every MAG the PAG represents.
    ///
    /// ``True`` and ``False`` are both statements about the whole class. Raises when
    /// the members disagree or the class cannot be examined; use
    /// ``m_separation_status`` for the three-way answer.
    #[pyo3(signature = (x, y, z=None, *, max_paths=32, max_len=6))]
    fn m_separated(
        &self,
        x: &str,
        y: &str,
        z: Option<Vec<String>>,
        max_paths: usize,
        max_len: usize,
    ) -> PyResult<bool> {
        crate::catch_ffi(|| {
            crate::bridge::check_paths(max_paths, max_len)?;
            let (xid, yid, zids) = self.separation_query(x, y, z)?;
            self.pag.is_m_separated(xid, yid, &zids, max_paths, max_len).map_err(py_err)
        })
    }

    /// ``"separated"`` (in every member MAG), ``"connected"`` (in every member) or
    /// ``"undetermined"``.
    #[pyo3(signature = (x, y, z=None, *, max_paths=32, max_len=6))]
    fn m_separation_status(
        &self,
        x: &str,
        y: &str,
        z: Option<Vec<String>>,
        max_paths: usize,
        max_len: usize,
    ) -> PyResult<&'static str> {
        crate::catch_ffi(|| {
            crate::bridge::check_paths(max_paths, max_len)?;
            let (xid, yid, zids) = self.separation_query(x, y, z)?;
            let status = self
                .pag
                .m_separation_status(xid, yid, &zids, max_paths, max_len)
                .map_err(py_err)?;
            Ok(match status {
                antecedent::graph::PagSeparation::Separated => "separated",
                antecedent::graph::PagSeparation::Connected => "connected",
                antecedent::graph::PagSeparation::Undetermined => "undetermined",
            })
        })
    }

    fn __repr__(&self) -> String {
        format!("Pag(nodes={})", self.pag.node_count())
    }

    /// Number of nodes in the graph.
    fn __len__(&self) -> usize {
        self.pag.node_count()
    }

    /// Whether ``name`` is a node in the graph (node membership, not edge membership).
    fn __contains__(&self, name: &str) -> bool {
        self.names.iter().any(|n| n == name)
    }

    /// Iterate over node names in stable order.
    fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        crate::catch_ffi(|| {
            let py = slf.py();
            let list = PyList::new(py, slf.names.clone())?;
            Ok(list.try_iter()?.into_any().unbind())
        })
    }
}

/// Named ADMG (directed + bidirected).
#[pyclass(name = "Admg", from_py_object)]
#[derive(Clone)]
pub struct Admg {
    pub(crate) admg: antecedent::graph::Admg,
    pub(crate) names: Vec<String>,
}

impl Admg {
    /// Copy the named graph into the receiving schema's variable-id namespace.
    /// Projection keeps source VariableIds, while Python tables assign ids from
    /// their column-name order. Dense graph indices and the original graph stay intact.
    pub(crate) fn aligned_to_names(&self, names: &[String]) -> PyResult<antecedent::graph::Admg> {
        check_names_len(&self.names, self.admg.node_count())?;
        let mut aligned = antecedent::graph::Admg::empty();
        for name in &self.names {
            let id = resolve_name_index(names, name)?;
            aligned.add_node(NodeRef::Static(VariableId::from_raw(id.raw()))).map_err(py_err)?;
        }
        for node in 0..self.admg.node_count() {
            let from = DenseNodeId::try_from_usize(node).map_err(py_err)?;
            for &to in self.admg.children(from) {
                aligned.insert_directed(from, to).map_err(py_err)?;
            }
            for &to in self.admg.bidirected_neighbors(from) {
                if from < to {
                    aligned.insert_bidirected(from, to).map_err(py_err)?;
                }
            }
        }
        Ok(aligned)
    }

    pub(crate) fn name_index(&self, name: &str) -> PyResult<DenseNodeId> {
        resolve_name_index(&self.names, name)
    }
}

#[pymethods]
impl Admg {
    #[classmethod]
    #[pyo3(signature = (names, directed, bidirected=None))]
    fn from_edges(
        _cls: &Bound<'_, PyType>,
        names: Vec<String>,
        directed: Vec<(String, String)>,
        bidirected: Option<Vec<(String, String)>>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            require_unique_names(&names)?;
            let n = u32::try_from(names.len()).map_err(|_| crate::value_err("too many nodes"))?;
            let mut g = antecedent::graph::Admg::with_variables(n);
            for (from, to) in &directed {
                let f = resolve_name_index(&names, from)?;
                let t = resolve_name_index(&names, to)?;
                g.insert_directed(f, t).map_err(py_err)?;
            }
            if let Some(bidirected) = bidirected {
                for (a, b) in &bidirected {
                    let ia = resolve_name_index(&names, a)?;
                    let ib = resolve_name_index(&names, b)?;
                    g.insert_bidirected(ia, ib).map_err(py_err)?;
                }
            }
            Ok(Self { admg: g, names })
        })
    }

    fn nodes(&self) -> Vec<String> {
        self.names.clone()
    }

    fn parents(&self, name: &str) -> PyResult<Vec<String>> {
        let id = self.name_index(name)?;
        self.admg.parents(id).iter().map(|&p| id_name(&self.names, p)).collect()
    }

    fn children(&self, name: &str) -> PyResult<Vec<String>> {
        let id = self.name_index(name)?;
        self.admg.children(id).iter().map(|&c| id_name(&self.names, c)).collect()
    }

    fn bidirected_neighbors(&self, name: &str) -> PyResult<Vec<String>> {
        let id = self.name_index(name)?;
        self.admg.bidirected_neighbors(id).iter().map(|&n| id_name(&self.names, n)).collect()
    }

    fn node_count(&self) -> usize {
        self.admg.node_count()
    }

    /// Whether ``x`` is m-separated from ``y`` given ``z``.
    #[pyo3(signature = (x, y, z=None))]
    fn m_separated(&self, x: &str, y: &str, z: Option<Vec<String>>) -> PyResult<bool> {
        crate::catch_ffi(|| {
            use antecedent::graph::DSeparationWorkspace;
            let xid = self.name_index(x)?;
            let yid = self.name_index(y)?;
            let mut zids = Vec::new();
            if let Some(names) = z {
                for n in names {
                    zids.push(self.name_index(&n)?);
                }
            }
            let mut ws = DSeparationWorkspace::default();
            self.admg.is_m_separated(xid, yid, &zids, &mut ws).map_err(py_err)
        })
    }

    fn __repr__(&self) -> String {
        format!("Admg(nodes={})", self.admg.node_count())
    }

    /// Number of nodes in the graph.
    fn __len__(&self) -> usize {
        self.admg.node_count()
    }

    /// Whether ``name`` is a node in the graph (node membership, not edge membership).
    fn __contains__(&self, name: &str) -> bool {
        self.names.iter().any(|n| n == name)
    }

    /// Iterate over node names in stable order.
    fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        crate::catch_ffi(|| {
            let py = slf.py();
            let list = PyList::new(py, slf.names.clone())?;
            Ok(list.try_iter()?.into_any().unbind())
        })
    }
}

/// Named temporal DAG over lagged variables.
#[pyclass(name = "TemporalDag", from_py_object)]
#[derive(Clone)]
pub struct TemporalDag {
    pub(crate) dag: RustTemporalDag,
    /// Base variable names (index = [`VariableId`] raw).
    pub(crate) names: Vec<String>,
}

impl TemporalDag {
    fn node_label(&self, id: DenseNodeId) -> PyResult<(String, u32)> {
        match self.dag.nodes().get(id.as_usize()) {
            Some(NodeRef::Lagged { variable, lag }) => {
                let name = self.names.get(variable.as_usize()).cloned().ok_or_else(|| {
                    CausalGraphError::new_err(format!(
                        "variable id {} out of range",
                        variable.raw()
                    ))
                })?;
                Ok((name, lag.raw()))
            }
            _ => {
                Err(CausalGraphError::new_err(format!("temporal node {} is not lagged", id.raw())))
            }
        }
    }

    /// Lagged node names (``"var[t-lag]"``) in stable (dense-id) order.
    fn node_names(&self) -> PyResult<Vec<String>> {
        let mut out = Vec::with_capacity(self.dag.node_count());
        for i in 0..self.dag.node_count() {
            let id = dense_id(i)?;
            let (name, lag) = self.node_label(id)?;
            out.push(lagged_node_name(&name, lag));
        }
        Ok(out)
    }
}

#[pymethods]
impl TemporalDag {
    #[classmethod]
    fn from_lagged_edges(
        _cls: &Bound<'_, PyType>,
        names: Vec<String>,
        edges: Vec<(String, u32, String, u32)>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            require_unique_names(&names)?;
            let var_of = |nm: &str| -> PyResult<VariableId> {
                match names.iter().position(|n| n == nm) {
                    Some(i) => variable_id(i),
                    None => Err(unknown_node(nm)),
                }
            };
            let g = crate::temporal_dag_from_lagged_edges(var_of, &edges)?;
            Ok(Self { dag: g, names })
        })
    }

    /// Lagged nodes as `(name, lag)` pairs.
    fn nodes(&self) -> PyResult<Vec<(String, u32)>> {
        crate::catch_ffi(|| {
            let mut out = Vec::with_capacity(self.dag.node_count());
            for i in 0..self.dag.node_count() {
                out.push(self.node_label(dense_id(i)?)?);
            }
            Ok(out)
        })
    }

    /// Directed edges as `(src, src_lag, tgt, tgt_lag)`.
    fn edges(&self) -> PyResult<Vec<(String, u32, String, u32)>> {
        crate::catch_ffi(|| {
            let mut out = Vec::new();
            for e in self.dag.edges() {
                let Some((from, to)) = e.parent_child() else {
                    continue;
                };
                let (sn, sl) = self.node_label(from)?;
                let (tn, tl) = self.node_label(to)?;
                out.push((sn, sl, tn, tl));
            }
            Ok(out)
        })
    }

    fn node_count(&self) -> usize {
        self.dag.node_count()
    }

    fn __repr__(&self) -> String {
        format!("TemporalDag(variables={}, nodes={})", self.names.len(), self.dag.node_count())
    }

    /// Number of lagged nodes in the graph.
    fn __len__(&self) -> usize {
        self.dag.node_count()
    }

    /// Whether ``name`` (formatted as ``"var[t-lag]"``) is a lagged node in the graph
    /// (node membership, not edge membership).
    fn __contains__(&self, name: &str) -> PyResult<bool> {
        Ok(self.node_names()?.iter().any(|n| n == name))
    }

    /// Iterate over lagged node names (``"var[t-lag]"``) in stable order.
    fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        crate::catch_ffi(|| {
            let names = slf.node_names()?;
            let py = slf.py();
            let list = PyList::new(py, names)?;
            Ok(list.try_iter()?.into_any().unbind())
        })
    }
}

/// Named temporal CPDAG over lagged variables.
#[pyclass(name = "TemporalCpdag", from_py_object)]
#[derive(Clone)]
pub struct TemporalCpdag {
    pub(crate) cpdag: antecedent::graph::TemporalCpdag,
    pub(crate) names: Vec<String>,
}

impl TemporalCpdag {
    fn node_label(&self, id: DenseNodeId) -> PyResult<(String, u32)> {
        match self.cpdag.nodes().get(id.as_usize()) {
            Some(NodeRef::Lagged { variable, lag }) => {
                let name = self.names.get(variable.as_usize()).cloned().ok_or_else(|| {
                    CausalGraphError::new_err(format!(
                        "variable id {} out of range",
                        variable.raw()
                    ))
                })?;
                Ok((name, lag.raw()))
            }
            _ => {
                Err(CausalGraphError::new_err(format!("temporal node {} is not lagged", id.raw())))
            }
        }
    }

    /// Lagged node names (``"var[t-lag]"``) in stable (dense-id) order.
    fn node_names(&self) -> PyResult<Vec<String>> {
        let mut out = Vec::with_capacity(self.cpdag.node_count());
        for i in 0..self.cpdag.node_count() {
            let id = dense_id(i)?;
            let (name, lag) = self.node_label(id)?;
            out.push(lagged_node_name(&name, lag));
        }
        Ok(out)
    }
}

#[pymethods]
impl TemporalCpdag {
    #[classmethod]
    #[pyo3(signature = (names, directed, undirected=None))]
    fn from_lagged_edges(
        _cls: &Bound<'_, PyType>,
        names: Vec<String>,
        directed: Vec<(String, u32, String, u32)>,
        undirected: Option<Vec<(String, u32, String, u32)>>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            require_unique_names(&names)?;
            let mut g = antecedent::graph::TemporalCpdag::empty();
            let var_of = |nm: &str| -> PyResult<VariableId> {
                match names.iter().position(|n| n == nm) {
                    Some(i) => variable_id(i),
                    None => Err(unknown_node(nm)),
                }
            };
            for (src, slag, tgt, tlag) in &directed {
                let s = ensure_lagged_cpdag(&mut g, var_of(src)?, Lag::from_raw(*slag))?;
                let t = ensure_lagged_cpdag(&mut g, var_of(tgt)?, Lag::from_raw(*tlag))?;
                g.insert_directed(s, t).map_err(py_err)?;
            }
            if let Some(undirected) = undirected {
                for (a, al, b, bl) in &undirected {
                    let ia = ensure_lagged_cpdag(&mut g, var_of(a)?, Lag::from_raw(*al))?;
                    let ib = ensure_lagged_cpdag(&mut g, var_of(b)?, Lag::from_raw(*bl))?;
                    g.insert_undirected(ia, ib).map_err(py_err)?;
                }
            }
            Ok(Self { cpdag: g, names })
        })
    }

    fn try_into_temporal_dag(&self) -> PyResult<TemporalDag> {
        let dag = self.cpdag.try_into_temporal_dag().map_err(py_err)?;
        Ok(TemporalDag { dag, names: self.names.clone() })
    }

    fn node_count(&self) -> usize {
        self.cpdag.node_count()
    }

    fn __repr__(&self) -> String {
        format!("TemporalCpdag(variables={}, nodes={})", self.names.len(), self.cpdag.node_count())
    }

    /// Number of lagged nodes in the graph.
    fn __len__(&self) -> usize {
        self.cpdag.node_count()
    }

    /// Whether ``name`` (formatted as ``"var[t-lag]"``) is a lagged node in the graph
    /// (node membership, not edge membership).
    fn __contains__(&self, name: &str) -> PyResult<bool> {
        Ok(self.node_names()?.iter().any(|n| n == name))
    }

    /// Iterate over lagged node names (``"var[t-lag]"``) in stable order.
    fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        crate::catch_ffi(|| {
            let names = slf.node_names()?;
            let py = slf.py();
            let list = PyList::new(py, names)?;
            Ok(list.try_iter()?.into_any().unbind())
        })
    }
}

/// Named temporal PAG over lagged variables.
#[pyclass(name = "TemporalPag", from_py_object)]
#[derive(Clone)]
pub struct TemporalPag {
    pub(crate) pag: antecedent::graph::TemporalPag,
    pub(crate) names: Vec<String>,
}

impl TemporalPag {
    fn node_label(&self, id: DenseNodeId) -> PyResult<(String, u32)> {
        match self.pag.nodes().get(id.as_usize()) {
            Some(NodeRef::Lagged { variable, lag }) => {
                let name = self.names.get(variable.as_usize()).cloned().ok_or_else(|| {
                    CausalGraphError::new_err(format!(
                        "variable id {} out of range",
                        variable.raw()
                    ))
                })?;
                Ok((name, lag.raw()))
            }
            _ => {
                Err(CausalGraphError::new_err(format!("temporal node {} is not lagged", id.raw())))
            }
        }
    }

    /// Lagged node names (``"var[t-lag]"``) in stable (dense-id) order.
    fn node_names(&self) -> PyResult<Vec<String>> {
        let mut out = Vec::with_capacity(self.pag.node_count());
        for i in 0..self.pag.node_count() {
            let id = dense_id(i)?;
            let (name, lag) = self.node_label(id)?;
            out.push(lagged_node_name(&name, lag));
        }
        Ok(out)
    }
}

#[pymethods]
impl TemporalPag {
    #[classmethod]
    fn from_marked_lagged_edges(
        _cls: &Bound<'_, PyType>,
        names: Vec<String>,
        edges: Vec<(String, u32, String, u32, String, String)>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            require_unique_names(&names)?;
            let mut g = antecedent::graph::TemporalPag::empty();
            let var_of = |nm: &str| -> PyResult<VariableId> {
                match names.iter().position(|n| n == nm) {
                    Some(i) => variable_id(i),
                    None => Err(unknown_node(nm)),
                }
            };
            for (a, al, b, bl, at_a, at_b) in &edges {
                let ia = ensure_lagged_pag(&mut g, var_of(a)?, Lag::from_raw(*al))?;
                let ib = ensure_lagged_pag(&mut g, var_of(b)?, Lag::from_raw(*bl))?;
                let edge = MarkedEdge {
                    a: ia,
                    b: ib,
                    at_a: parse_endpoint(at_a)?,
                    at_b: parse_endpoint(at_b)?,
                    middle: MiddleMark::Empty,
                };
                g.insert_marked(edge).map_err(py_err)?;
            }
            Ok(Self { pag: g, names })
        })
    }

    fn node_count(&self) -> usize {
        self.pag.node_count()
    }

    fn __repr__(&self) -> String {
        format!("TemporalPag(variables={}, nodes={})", self.names.len(), self.pag.node_count())
    }

    /// Number of lagged nodes in the graph.
    fn __len__(&self) -> usize {
        self.pag.node_count()
    }

    /// Whether ``name`` (formatted as ``"var[t-lag]"``) is a lagged node in the graph
    /// (node membership, not edge membership).
    fn __contains__(&self, name: &str) -> PyResult<bool> {
        Ok(self.node_names()?.iter().any(|n| n == name))
    }

    /// Iterate over lagged node names (``"var[t-lag]"``) in stable order.
    fn __iter__(slf: PyRef<'_, Self>) -> PyResult<Py<PyAny>> {
        crate::catch_ffi(|| {
            let names = slf.node_names()?;
            let py = slf.py();
            let list = PyList::new(py, names)?;
            Ok(list.try_iter()?.into_any().unbind())
        })
    }
}

/// Named temporal ADMG: lagged nodes, directed edges, and bidirected latent edges.
#[pyclass(name = "TemporalAdmg", from_py_object)]
#[derive(Clone)]
pub struct TemporalAdmg {
    pub(crate) graph: RustTemporalAdmg,
    /// Variable names in the order the graph's variable ids were numbered, which must be the
    /// data's column order for a study to read it.
    pub(crate) names: Vec<String>,
}

#[pymethods]
impl TemporalAdmg {
    #[classmethod]
    #[pyo3(signature = (names, directed, bidirected=None))]
    fn from_lagged_edges(
        _cls: &Bound<'_, PyType>,
        names: Vec<String>,
        directed: Vec<(String, u32, String, u32)>,
        bidirected: Option<Vec<(String, u32, String, u32)>>,
    ) -> PyResult<Self> {
        crate::catch_ffi(|| {
            require_unique_names(&names)?;
            let var_of = |nm: &str| -> PyResult<VariableId> {
                match names.iter().position(|n| n == nm) {
                    Some(i) => variable_id(i),
                    None => Err(unknown_node(nm)),
                }
            };
            let mut graph = RustTemporalAdmg::empty();
            let ensure =
                |graph: &mut RustTemporalAdmg, name: &str, lag: u32| -> PyResult<DenseNodeId> {
                    let variable = var_of(name)?;
                    let lag = Lag::from_raw(lag);
                    for (i, node) in graph.nodes().iter().enumerate() {
                        if let NodeRef::Lagged { variable: existing, lag: existing_lag } = node
                            && *existing == variable
                            && *existing_lag == lag
                        {
                            return dense_id(i);
                        }
                    }
                    graph.add_lagged(variable, lag).map_err(py_err)
                };
            for (src, src_lag, tgt, tgt_lag) in &directed {
                let from = ensure(&mut graph, src, *src_lag)?;
                let to = ensure(&mut graph, tgt, *tgt_lag)?;
                graph.insert_directed(from, to).map_err(py_err)?;
            }
            for (a, a_lag, b, b_lag) in bidirected.unwrap_or_default() {
                let left = ensure(&mut graph, &a, a_lag)?;
                let right = ensure(&mut graph, &b, b_lag)?;
                graph.insert_bidirected(left, right).map_err(py_err)?;
            }
            Ok(Self { graph, names })
        })
    }

    fn node_count(&self) -> usize {
        self.graph.node_count()
    }

    /// Variable names in id order.
    fn variable_names(&self) -> Vec<String> {
        self.names.clone()
    }

    /// Directed and bidirected lagged edges as `(source, source_lag, target, target_lag)`.
    fn edges(&self) -> PyResult<(Vec<LaggedEdge>, Vec<LaggedEdge>)> {
        crate::catch_ffi(|| {
            let label = |id: DenseNodeId| -> PyResult<(String, u32)> {
                match self.graph.nodes().get(id.as_usize()) {
                    Some(NodeRef::Lagged { variable, lag }) => {
                        let name =
                            self.names.get(variable.as_usize()).cloned().ok_or_else(|| {
                                CausalGraphError::new_err(format!(
                                    "variable id {} out of range",
                                    variable.raw()
                                ))
                            })?;
                        Ok((name, lag.raw()))
                    }
                    _ => Err(CausalGraphError::new_err(format!(
                        "temporal node {} is not lagged",
                        id.raw()
                    ))),
                }
            };
            let mut directed = Vec::new();
            let mut bidirected = Vec::new();
            for index in 0..self.graph.node_count() {
                let from = dense_id(index)?;
                for &to in self.graph.children(from) {
                    let (source, source_lag) = label(from)?;
                    let (target, target_lag) = label(to)?;
                    directed.push((source, source_lag, target, target_lag));
                }
                for &other in self.graph.bidirected_neighbors(from) {
                    if from < other {
                        let (left, left_lag) = label(from)?;
                        let (right, right_lag) = label(other)?;
                        bidirected.push((left, left_lag, right, right_lag));
                    }
                }
            }
            Ok((directed, bidirected))
        })
    }
}

/// A lagged edge as `(source, source_lag, target, target_lag)`.
type LaggedEdge = (String, u32, String, u32);

fn ensure_lagged_cpdag(
    g: &mut antecedent::graph::TemporalCpdag,
    variable: VariableId,
    lag: Lag,
) -> PyResult<DenseNodeId> {
    // Reuse existing node if present.
    for (i, node) in g.nodes().iter().enumerate() {
        if let NodeRef::Lagged { variable: v, lag: l } = node
            && *v == variable
            && *l == lag
        {
            return dense_id(i);
        }
    }
    g.add_lagged(variable, lag).map_err(py_err)
}

fn ensure_lagged_pag(
    g: &mut antecedent::graph::TemporalPag,
    variable: VariableId,
    lag: Lag,
) -> PyResult<DenseNodeId> {
    for (i, node) in g.nodes().iter().enumerate() {
        if let NodeRef::Lagged { variable: v, lag: l } = node
            && *v == variable
            && *l == lag
        {
            return dense_id(i);
        }
    }
    g.add_lagged(variable, lag).map_err(py_err)
}

named_graph_text!(
    Dag,
    dag,
    facade_dag_with_names_from_dot,
    facade_dag_to_dot,
    facade_dag_with_names_from_json,
    facade_dag_to_json,
    facade_dag_with_names_from_gml,
    facade_dag_to_gml,
    facade_dag_with_names_from_networkx_node_link,
    facade_dag_to_networkx_node_link
);
named_graph_text!(
    Cpdag,
    cpdag,
    facade_cpdag_with_names_from_dot,
    facade_cpdag_to_dot,
    facade_cpdag_with_names_from_json,
    facade_cpdag_to_json,
    facade_cpdag_with_names_from_gml,
    facade_cpdag_to_gml,
    facade_cpdag_with_names_from_networkx_node_link,
    facade_cpdag_to_networkx_node_link
);
named_graph_text!(
    Pag,
    pag,
    facade_pag_with_names_from_dot,
    facade_pag_to_dot,
    facade_pag_with_names_from_json,
    facade_pag_to_json,
    facade_pag_with_names_from_gml,
    facade_pag_to_gml,
    facade_pag_with_names_from_networkx_node_link,
    facade_pag_to_networkx_node_link
);
named_graph_text!(
    Admg,
    admg,
    facade_admg_with_names_from_dot,
    facade_admg_to_dot,
    facade_admg_with_names_from_json,
    facade_admg_to_json,
    facade_admg_with_names_from_gml,
    facade_admg_to_gml,
    facade_admg_with_names_from_networkx_node_link,
    facade_admg_to_networkx_node_link
);
