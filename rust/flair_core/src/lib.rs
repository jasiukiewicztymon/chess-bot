//! Recherche MCTS de Flair en Rust.
//!
//! Même algorithme que `flair/mcts.py` (PUCT, virtual loss, lots, recherche adaptative, mat en 1),
//! mais la génération des coups, l'encodage des positions et l'arbre tournent en Rust (shakmaty).
//! Seul le réseau reste en Python : on l'appelle avec un lot de positions encodées (N, 18, 8, 8)
//! et il renvoie (logits de policy (N, 4168), probabilités WDL (N, 3), probabilités aux (N, 2)).

use std::collections::HashMap;
use std::time::{Duration, Instant};

use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::zobrist::Zobrist64;
use shakmaty::{CastlingMode, CastlingSide, Chess, Color, EnPassantMode, Move, Position, Role};

pub const N_PLANES: usize = 18;
pub const N_POLICY: usize = 4096 + 72;

// ------------------------------------------------------------------ encodage

#[inline]
fn flip_sq(sq: usize, flip: bool) -> usize {
    if flip { sq ^ 56 } else { sq }
}

/// Les 18 plans, exactement comme `flair.encode.board_planes`.
pub fn board_planes(pos: &Chess, out: &mut [f32]) {
    debug_assert_eq!(out.len(), N_PLANES * 64);
    out.fill(0.0);
    let turn = pos.turn();
    let flip = turn == Color::Black;
    let board = pos.board();
    for sq in board.occupied() {
        let piece = board.piece_at(sq).unwrap();
        let s = flip_sq(sq as usize, flip);
        let plane = (piece.role as usize - 1) + if piece.color == turn { 0 } else { 6 };
        out[plane * 64 + s] = 1.0;
    }
    let castles = pos.castles();
    let rights = [
        castles.has(turn, CastlingSide::KingSide),
        castles.has(turn, CastlingSide::QueenSide),
        castles.has(!turn, CastlingSide::KingSide),
        castles.has(!turn, CastlingSide::QueenSide),
    ];
    for (k, r) in rights.iter().enumerate() {
        if *r {
            out[(12 + k) * 64..(13 + k) * 64].fill(1.0);
        }
    }
    if let Some(ep) = pos.ep_square(EnPassantMode::Legal) {
        out[16 * 64 + flip_sq(ep as usize, flip)] = 1.0;
    }
    let hm = (pos.halfmoves().min(100) as f32) / 100.0;
    out[17 * 64..18 * 64].fill(hm);
}

/// (départ, arrivée, promotion) au format UCI standard (roque = déplacement du roi : e1g1).
fn uci_parts(m: &Move) -> (usize, usize, Option<Role>) {
    match m.to_uci(CastlingMode::Standard) {
        UciMove::Normal { from, to, promotion } => (from as usize, to as usize, promotion),
        _ => unreachable!("pas de coups spéciaux aux échecs classiques"),
    }
}

/// Indice de coup, exactement comme `flair.encode.move_index`.
pub fn move_index(m: &Move, flip: bool) -> usize {
    let (f, t, promo) = uci_parts(m);
    let (f, t) = (flip_sq(f, flip), flip_sq(t, flip));
    match promo {
        Some(r) if r != Role::Queen => {
            let direction = (t % 8) as isize - (f % 8) as isize + 1;
            let piece = match r {
                Role::Knight => 0,
                Role::Bishop => 1,
                _ => 2,
            };
            4096 + ((f % 8) * 3 + direction as usize) * 3 + piece
        }
        _ => f * 64 + t,
    }
}

pub fn move_uci(m: &Move) -> String {
    m.to_uci(CastlingMode::Standard).to_string()
}

fn hash(pos: &Chess) -> u64 {
    let z: Zobrist64 = pos.zobrist_hash(EnPassantMode::Legal);
    z.0
}

fn find_mate_in_one(pos: &Chess, moves: &[Move]) -> Option<usize> {
    for (i, m) in moves.iter().enumerate() {
        let mut p = pos.clone();
        p.play_unchecked(m.clone());
        if p.is_check() && p.is_checkmate() {
            return Some(i);
        }
    }
    None
}

// ------------------------------------------------------------------ arbre

#[derive(Clone)]
struct Node {
    prior: f32,
    n: u32,
    w: f64, // du point de vue du joueur qui a joué le coup menant ici
    value: f32, // estimation pour le camp qui joue dans ce nœud
    critical: f32,
    expanded: bool,
    first_child: u32,
    n_children: u32,
    mv: Option<Move>,
    mate: Option<u32>, // indice (dans les enfants) du coup qui mate tout de suite
}

impl Node {
    fn new(prior: f32, mv: Option<Move>) -> Self {
        Node { prior, n: 0, w: 0.0, value: 0.0, critical: 0.0, expanded: false, first_child: 0, n_children: 0, mv, mate: None }
    }
    fn q(&self) -> f64 {
        if self.n > 0 { self.w / self.n as f64 } else { 0.0 }
    }
}

#[derive(Clone)]
struct CachedEval {
    priors: Vec<f32>, // dans l'ordre de legal_moves()
    value: f32,
    critical: f32,
}

/// Valeur d'une position terminale pour le camp qui joue, ou None.
fn terminal_value(pos: &Chess, history: &[u64]) -> Option<f32> {
    let legal = pos.legal_moves();
    if legal.is_empty() {
        return Some(if pos.is_check() { -1.0 } else { 0.0 });
    }
    if pos.is_insufficient_material() || pos.halfmoves() >= 100 {
        return Some(0.0);
    }
    // répétition : la position courante (dernier élément) est déjà apparue depuis le dernier coup irréversible
    let n = history.len();
    if n >= 2 {
        let cur = history[n - 1];
        let back = (pos.halfmoves() as usize).min(n - 1);
        if history[n - 1 - back..n - 1].iter().any(|&h| h == cur) {
            return Some(0.0);
        }
    }
    None
}

struct Tree {
    nodes: Vec<Node>,
}

impl Tree {
    fn new() -> Self {
        Tree { nodes: vec![Node::new(1.0, None)] }
    }

    /// Nouvel arbre ne contenant que le sous-arbre de `root` (réutilisation entre deux coups).
    fn reroot(&self, root: usize) -> Tree {
        let mut out = Tree { nodes: Vec::with_capacity(self.nodes.len()) };
        let mut r = self.nodes[root].clone();
        r.mv = None;
        out.nodes.push(r);
        let mut stack = vec![(root, 0usize)];
        while let Some((old, new)) = stack.pop() {
            let o = &self.nodes[old];
            if o.n_children == 0 {
                continue;
            }
            let start = out.nodes.len();
            for k in 0..o.n_children as usize {
                out.nodes.push(self.nodes[o.first_child as usize + k].clone());
            }
            out.nodes[new].first_child = start as u32;
            for k in 0..o.n_children as usize {
                stack.push((o.first_child as usize + k, start + k));
            }
        }
        out
    }

    fn expand(&mut self, idx: usize, pos: &Chess, e: &CachedEval) {
        let moves = pos.legal_moves();
        let start = self.nodes.len();
        for (m, p) in moves.iter().zip(e.priors.iter()) {
            self.nodes.push(Node::new(*p, Some(m.clone())));
        }
        let mate = find_mate_in_one(pos, &moves);
        let node = &mut self.nodes[idx];
        node.first_child = start as u32;
        node.n_children = moves.len() as u32;
        node.value = e.value;
        node.critical = e.critical;
        node.expanded = true;
        node.mate = mate.map(|i| i as u32);
        if mate.is_some() {
            node.value = 1.0; // le camp qui joue gagne : inutile de demander au réseau
        }
    }

    fn select_child(&self, idx: usize, c_puct: f64, fpu_reduction: f64) -> usize {
        let node = &self.nodes[idx];
        if let Some(k) = node.mate {
            return node.first_child as usize + k as usize;
        }
        let sqrt_n = (node.n.max(1) as f64).sqrt();
        let fpu = node.value as f64 - fpu_reduction;
        let mut best = node.first_child as usize;
        let mut best_score = f64::NEG_INFINITY;
        for k in 0..node.n_children as usize {
            let ci = node.first_child as usize + k;
            let c = &self.nodes[ci];
            let q = if c.n > 0 { c.q() } else { fpu };
            let score = q + c_puct * c.prior as f64 * sqrt_n / (1.0 + c.n as f64);
            if score > best_score {
                best_score = score;
                best = ci;
            }
        }
        best
    }

    fn children(&self, idx: usize) -> std::ops::Range<usize> {
        let n = &self.nodes[idx];
        n.first_child as usize..(n.first_child + n.n_children) as usize
    }
}

// ------------------------------------------------------------------ recherche

struct Leaf {
    pos: Chess,
    node: usize,
    path: Vec<usize>,
    terminal: Option<f32>,
}

#[pyclass]
pub struct Search {
    evaluate: Py<PyAny>,
    c_puct: f64,
    fpu_reduction: f64,
    batch: usize,
    cache: HashMap<u64, CachedEval>,
    cache_size: usize,
    tree: Tree,
    root_fen: String,
    root_moves: Vec<String>,
    /// positions évaluées par le réseau, lots envoyés
    #[pyo3(get)]
    positions: u64,
    #[pyo3(get)]
    calls: u64,
    #[pyo3(get)]
    cache_hits: u64,
}

fn parse_position(fen: &str, moves: &[String]) -> PyResult<(Chess, Vec<u64>)> {
    let fen: Fen = fen.parse().map_err(|e| PyValueError::new_err(format!("FEN invalide : {e}")))?;
    let mut pos: Chess = fen
        .into_position(CastlingMode::Standard)
        .map_err(|e| PyValueError::new_err(format!("position invalide : {e}")))?;
    let mut history = vec![hash(&pos)];
    for u in moves {
        let um: UciMove = u.parse().map_err(|_| PyValueError::new_err(format!("coup illisible : {u}")))?;
        let m = um.to_move(&pos).map_err(|_| PyValueError::new_err(format!("coup illégal : {u}")))?;
        pos.play_unchecked(m);
        history.push(hash(&pos));
    }
    Ok((pos, history))
}

impl Search {
    /// Évalue un lot de positions : cache d'abord, puis le réseau (callback Python) pour le reste.
    fn evaluate_batch(&mut self, py: Python<'_>, positions: &[Chess]) -> PyResult<Vec<CachedEval>> {
        let mut out: Vec<Option<CachedEval>> = vec![None; positions.len()];
        let mut todo = Vec::new();
        for (i, p) in positions.iter().enumerate() {
            if let Some(e) = self.cache.get(&hash(p)) {
                out[i] = Some(e.clone());
                self.cache_hits += 1;
            } else {
                todo.push(i);
            }
        }
        if !todo.is_empty() {
            let mut planes = vec![0f32; todo.len() * N_PLANES * 64];
            for (j, &i) in todo.iter().enumerate() {
                board_planes(&positions[i], &mut planes[j * N_PLANES * 64..(j + 1) * N_PLANES * 64]);
            }
            let x = PyArray1::from_vec(py, planes).reshape([todo.len(), N_PLANES, 8, 8])?;
            let res = self.evaluate.call1(py, (x,))?;
            let (pl, wdl, aux): (PyReadonlyArray2<f32>, PyReadonlyArray2<f32>, PyReadonlyArray2<f32>) = res.extract(py)?;
            if pl.shape()[1] != N_POLICY {
                return Err(PyValueError::new_err("la policy doit avoir 4168 colonnes"));
            }
            let (pl, wdl, aux) = (pl.as_slice()?, wdl.as_slice()?, aux.as_slice()?);
            for (j, &i) in todo.iter().enumerate() {
                let pos = &positions[i];
                let flip = pos.turn() == Color::Black;
                let moves = pos.legal_moves();
                let logits: Vec<f32> = moves.iter().map(|m| pl[j * N_POLICY + move_index(m, flip)]).collect();
                let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut p: Vec<f32> = logits.iter().map(|l| (l - mx).exp()).collect();
                let s: f32 = p.iter().sum();
                p.iter_mut().for_each(|v| *v /= s);
                let e = CachedEval { priors: p, value: wdl[j * 3] - wdl[j * 3 + 2], critical: aux[j * 2] };
                if self.cache.len() < self.cache_size {
                    self.cache.insert(hash(pos), e.clone());
                }
                out[i] = Some(e);
            }
            self.positions += todo.len() as u64;
            self.calls += 1;
        }
        Ok(out.into_iter().map(|e| e.unwrap()).collect())
    }

    /// Réutilise l'arbre si la nouvelle position prolonge la précédente.
    fn reuse_tree(&mut self, fen: &str, moves: &[String]) {
        let same_start = fen == self.root_fen && moves.len() >= self.root_moves.len() && moves[..self.root_moves.len()] == self.root_moves[..];
        let mut root = 0usize;
        let mut ok = same_start && self.tree.nodes[0].expanded;
        if ok {
            for u in &moves[self.root_moves.len()..] {
                let found = self.tree.children(root).find(|&c| self.tree.nodes[c].mv.as_ref().map(move_uci).as_deref() == Some(u.as_str()));
                match found {
                    Some(c) if self.tree.nodes[c].expanded => root = c,
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
        }
        self.tree = if ok && root != 0 { self.tree.reroot(root) } else if ok { std::mem::replace(&mut self.tree, Tree::new()) } else { Tree::new() };
        self.root_fen = fen.to_string();
        self.root_moves = moves.to_vec();
    }
}

#[pymethods]
impl Search {
    #[new]
    #[pyo3(signature = (evaluate, c_puct=1.8, fpu_reduction=0.25, batch=128, cache_size=400_000))]
    fn new(evaluate: Py<PyAny>, c_puct: f64, fpu_reduction: f64, batch: usize, cache_size: usize) -> Self {
        Search {
            evaluate, c_puct, fpu_reduction, batch: batch.max(1), cache: HashMap::new(), cache_size,
            tree: Tree::new(), root_fen: String::new(), root_moves: Vec::new(), positions: 0, calls: 0, cache_hits: 0,
        }
    }

    /// Oublie l'arbre et le cache (nouvelle partie).
    fn clear(&mut self) {
        self.tree = Tree::new();
        self.cache.clear();
        self.root_fen.clear();
        self.root_moves.clear();
    }

    /// Cherche le meilleur coup.
    ///
    /// Renvoie (coup UCI, simulations, value de la racine, critical, [(coup, visites, q)], arrêt anticipé).
    #[pyo3(signature = (fen, moves, max_sims=800, adaptive=true, min_sims=16, easy_share=0.92, critical_bonus=2.0, time_limit=None, stop=None, on_batch=None, root_noise=None, noise_eps=0.25))]
    #[allow(clippy::too_many_arguments)]
    fn search(
        &mut self, py: Python<'_>, fen: &str, moves: Vec<String>, max_sims: usize, adaptive: bool, min_sims: usize,
        easy_share: f64, critical_bonus: f64, time_limit: Option<f64>, stop: Option<Py<PyAny>>, on_batch: Option<Py<PyAny>>,
        root_noise: Option<Vec<f32>>, noise_eps: f32,
    ) -> PyResult<(String, usize, f32, f32, Vec<(String, u32, f64)>, bool)> {
        let t0 = Instant::now();
        let deadline = time_limit.map(|s| t0 + Duration::from_secs_f64(s.max(0.0)));
        let (root_pos, history) = parse_position(fen, &moves)?;
        if root_pos.legal_moves().is_empty() {
            return Err(PyValueError::new_err("la partie est terminée dans cette position : aucun coup à chercher"));
        }
        self.reuse_tree(fen, &moves);
        if !self.tree.nodes[0].expanded {
            let e = self.evaluate_batch(py, std::slice::from_ref(&root_pos))?;
            self.tree.expand(0, &root_pos, &e[0]);
        }
        // bruit de Dirichlet à la racine (parties contre soi-même) : explorer d'autres coups que le favori
        if let Some(noise) = &root_noise {
            let r = self.tree.children(0);
            if noise.len() == r.len() {
                for (k, c) in r.enumerate() {
                    let p = &mut self.tree.nodes[c].prior;
                    *p = (1.0 - noise_eps) * *p + noise_eps * noise[k];
                }
            }
        }
        let summary = |tree: &Tree| -> Vec<(String, u32, f64)> {
            let mut v: Vec<(String, u32, f64)> = tree
                .children(0)
                .filter(|&c| tree.nodes[c].n > 0)
                .map(|c| (move_uci(tree.nodes[c].mv.as_ref().unwrap()), tree.nodes[c].n, tree.nodes[c].q()))
                .collect();
            v.sort_by(|a, b| b.1.cmp(&a.1));
            v
        };
        let root = self.tree.nodes[0].clone();
        if let Some(k) = root.mate {
            let m = move_uci(self.tree.nodes[root.first_child as usize + k as usize].mv.as_ref().unwrap());
            return Ok((m.clone(), 0, 1.0, root.critical, vec![(m, 1, 1.0)], true));
        }
        if root.n_children == 1 {
            let m = move_uci(self.tree.nodes[root.first_child as usize].mv.as_ref().unwrap());
            return Ok((m.clone(), 0, root.value, root.critical, vec![(m, 1, root.value as f64)], true));
        }

        let budget = if adaptive && root.critical > 0.5 { (max_sims as f64 * critical_bonus) as usize } else { max_sims };
        let mut sims = 0usize;
        let mut stopped_early = false;
        while sims < budget {
            // 1. descente (sans le GIL : rien de Python ici)
            let (c_puct, fpu, batch) = (self.c_puct, self.fpu_reduction, self.batch);
            let tree = &mut self.tree;
            let hist = &history;
            let leaves: Vec<Leaf> = py.detach(|| {
                let mut leaves = Vec::with_capacity(batch);
                for _ in 0..batch.min(budget - sims) {
                    let mut pos = root_pos.clone();
                    let mut h = hist.clone();
                    let mut node = 0usize;
                    let mut path = vec![0usize];
                    let mut terminal = None;
                    while tree.nodes[node].expanded && tree.nodes[node].n_children > 0 {
                        node = tree.select_child(node, c_puct, fpu);
                        pos.play_unchecked(tree.nodes[node].mv.clone().unwrap());
                        h.push(hash(&pos));
                        path.push(node);
                        terminal = terminal_value(&pos, &h);
                        if terminal.is_some() {
                            break;
                        }
                    }
                    if path.len() == 1 {
                        terminal = terminal_value(&pos, &h);
                    }
                    for &n in &path {
                        // virtual loss
                        tree.nodes[n].n += 1;
                        tree.nodes[n].w -= 1.0;
                    }
                    leaves.push(Leaf { pos, node, path, terminal });
                }
                leaves
            });
            sims += leaves.len();

            // 2. évaluation des nouvelles feuilles (un seul appel au réseau pour tout le lot)
            let mut todo_nodes: Vec<usize> = Vec::new();
            let mut todo_pos: Vec<Chess> = Vec::new();
            for l in &leaves {
                if l.terminal.is_none() && !self.tree.nodes[l.node].expanded && !todo_nodes.contains(&l.node) {
                    todo_nodes.push(l.node);
                    todo_pos.push(l.pos.clone());
                }
            }
            if !todo_pos.is_empty() {
                let evals = self.evaluate_batch(py, &todo_pos)?;
                for ((n, p), e) in todo_nodes.iter().zip(todo_pos.iter()).zip(evals.iter()) {
                    self.tree.expand(*n, p, e);
                }
            }

            // 3. rétropropagation, en annulant la virtual loss ; le signe alterne à chaque coup
            for l in &leaves {
                let v = l.terminal.unwrap_or(self.tree.nodes[l.node].value) as f64;
                let mut sign = -1.0;
                for &n in l.path.iter().rev() {
                    self.tree.nodes[n].w += 1.0 + sign * v;
                    sign = -sign;
                }
            }

            if let Some(cb) = &on_batch {
                let s = summary(&self.tree);
                if let Some((m, n, q)) = s.first() {
                    cb.call1(py, (sims, m.clone(), *n, *q))?;
                }
            }
            if deadline.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            if let Some(f) = &stop {
                if f.call0(py)?.is_truthy(py)? {
                    break;
                }
            }
            if adaptive && sims >= min_sims {
                let mut visits: Vec<u32> = self.tree.children(0).map(|c| self.tree.nodes[c].n).collect();
                visits.sort_unstable_by(|a, b| b.cmp(a));
                let top = visits[0] as usize;
                let second = visits.get(1).copied().unwrap_or(0) as usize;
                let remaining = budget - sims;
                if top - second.min(top) > remaining {
                    stopped_early = true;
                    break;
                }
                let total: usize = visits.iter().map(|&v| v as usize).sum();
                if self.tree.nodes[0].critical < 0.3 && top as f64 / total.max(1) as f64 >= easy_share && sims >= 2 * min_sims {
                    stopped_early = true;
                    break;
                }
            }
        }
        let s = summary(&self.tree);
        let best = s.first().map(|x| x.0.clone()).unwrap();
        let r = &self.tree.nodes[0];
        Ok((best, sims, r.value, r.critical, s, stopped_early))
    }
}

/// Encode une position (FEN + coups) en 18 plans, pour vérifier l'accord avec l'encodage Python.
#[pyfunction]
fn encode<'py>(py: Python<'py>, fen: &str, moves: Vec<String>) -> PyResult<Bound<'py, PyAny>> {
    let (pos, _) = parse_position(fen, &moves)?;
    let mut planes = vec![0f32; N_PLANES * 64];
    board_planes(&pos, &mut planes);
    Ok(PyArray1::from_vec(py, planes).reshape([N_PLANES, 8, 8])?.into_any())
}

/// Coups légaux (UCI) et leurs indices de policy, dans l'ordre de shakmaty.
#[pyfunction]
fn legal_indices(fen: &str, moves: Vec<String>) -> PyResult<Vec<(String, usize)>> {
    let (pos, _) = parse_position(fen, &moves)?;
    let flip = pos.turn() == Color::Black;
    Ok(pos.legal_moves().iter().map(|m| (move_uci(m), move_index(m, flip))).collect())
}

#[pymodule]
fn flair_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Search>()?;
    m.add_function(wrap_pyfunction!(encode, m)?)?;
    m.add_function(wrap_pyfunction!(legal_indices, m)?)?;
    m.add("N_PLANES", N_PLANES)?;
    m.add("N_POLICY", N_POLICY)?;
    Ok(())
}
