//! Cœur de Flair, sans Python : encodage, arbre et recherche MCTS (PUCT, virtual loss, lots, mat en 1).
//! Le réseau est fourni par un `Evaluate` : callback Python (module flair_core) ou ONNX Runtime (exécutable flair).

use std::collections::HashMap;
use std::time::{Duration, Instant};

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

pub fn hash(pos: &Chess) -> u64 {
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
pub struct CachedEval {
    priors: Vec<f32>, // dans l'ordre de legal_moves()
    value: f32,
    critical: f32,
}

/// Valeur d'une position terminale pour le camp qui joue, ou None.
pub fn terminal_value(pos: &Chess, history: &[u64]) -> Option<f32> {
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

/// Le réseau : (N, 18, 8, 8) à plat -> (logits policy N x 4168, probabilités WDL N x 3, probabilités aux N x 2).
pub trait Evaluate {
    fn eval(&mut self, planes: &[f32], n: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String>;
}

pub struct Params {
    pub max_sims: usize,
    pub adaptive: bool,
    pub min_sims: usize,
    pub easy_share: f64,
    pub critical_bonus: f64,
    pub time_limit: Option<f64>,
    pub root_noise: Option<Vec<f32>>,
    pub noise_eps: f32,
}

impl Default for Params {
    fn default() -> Self {
        Params { max_sims: 800, adaptive: true, min_sims: 16, easy_share: 0.92, critical_bonus: 2.0, time_limit: None, root_noise: None, noise_eps: 0.25 }
    }
}

pub struct SearchOut {
    pub best: String,
    pub sims: usize,
    pub value: f32,
    pub critical: f32,
    /// (coup UCI, visites, q), du plus visité au moins visité
    pub visits: Vec<(String, u32, f64)>,
    pub stopped_early: bool,
}

struct Leaf {
    pos: Chess,
    node: usize,
    path: Vec<usize>,
    terminal: Option<f32>,
}

pub fn parse_position(fen: &str, moves: &[String]) -> Result<(Chess, Vec<u64>), String> {
    let fen: Fen = fen.parse().map_err(|e| format!("FEN invalide : {e}"))?;
    let mut pos: Chess = fen.into_position(CastlingMode::Standard).map_err(|e| format!("position invalide : {e}"))?;
    let mut history = vec![hash(&pos)];
    for u in moves {
        let um: UciMove = u.parse().map_err(|_| format!("coup illisible : {u}"))?;
        let m = um.to_move(&pos).map_err(|_| format!("coup illégal : {u}"))?;
        pos.play_unchecked(m);
        history.push(hash(&pos));
    }
    Ok((pos, history))
}

pub struct Engine {
    pub c_puct: f64,
    pub fpu_reduction: f64,
    pub batch: usize,
    cache: HashMap<u64, CachedEval>,
    pub cache_size: usize,
    tree: Tree,
    root_fen: String,
    root_moves: Vec<String>,
    pub positions: u64,
    pub calls: u64,
    pub cache_hits: u64,
}

impl Engine {
    pub fn new(c_puct: f64, fpu_reduction: f64, batch: usize, cache_size: usize) -> Self {
        Engine {
            c_puct, fpu_reduction, batch: batch.max(1), cache: HashMap::new(), cache_size, tree: Tree::new(),
            root_fen: String::new(), root_moves: Vec::new(), positions: 0, calls: 0, cache_hits: 0,
        }
    }

    pub fn clear(&mut self) {
        self.tree = Tree::new();
        self.cache.clear();
        self.root_fen.clear();
        self.root_moves.clear();
    }

    fn evaluate_batch(&mut self, ev: &mut dyn Evaluate, positions: &[Chess]) -> Result<Vec<CachedEval>, String> {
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
            let (pl, wdl, aux) = ev.eval(&planes, todo.len())?;
            if pl.len() < todo.len() * N_POLICY || wdl.len() < todo.len() * 3 || aux.len() < todo.len() * 2 {
                return Err("sorties du réseau trop courtes".into());
            }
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

    fn summary(&self) -> Vec<(String, u32, f64)> {
        let tree = &self.tree;
        let mut v: Vec<(String, u32, f64)> = tree
            .children(0)
            .filter(|&c| tree.nodes[c].n > 0)
            .map(|c| (move_uci(tree.nodes[c].mv.as_ref().unwrap()), tree.nodes[c].n, tree.nodes[c].q()))
            .collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        v
    }

    /// Cherche le meilleur coup. `stop` est consulté après chaque lot ; `on_batch(sims, meilleur coup, visites, q)`.
    pub fn search(
        &mut self, ev: &mut dyn Evaluate, fen: &str, moves: &[String], prm: &Params,
        stop: &mut dyn FnMut() -> bool, on_batch: &mut dyn FnMut(usize, &str, u32, f64),
    ) -> Result<SearchOut, String> {
        let t0 = Instant::now();
        let deadline = prm.time_limit.map(|s| t0 + Duration::from_secs_f64(s.max(0.0)));
        let (root_pos, history) = parse_position(fen, moves)?;
        if root_pos.legal_moves().is_empty() {
            return Err("la partie est terminée dans cette position : aucun coup à chercher".into());
        }
        self.reuse_tree(fen, moves);
        if !self.tree.nodes[0].expanded {
            let e = self.evaluate_batch(ev, std::slice::from_ref(&root_pos))?;
            self.tree.expand(0, &root_pos, &e[0]);
        }
        if let Some(noise) = &prm.root_noise {
            let r = self.tree.children(0);
            if noise.len() == r.len() {
                for (k, c) in r.enumerate() {
                    let p = &mut self.tree.nodes[c].prior;
                    *p = (1.0 - prm.noise_eps) * *p + prm.noise_eps * noise[k];
                }
            }
        }
        let root = self.tree.nodes[0].clone();
        if let Some(k) = root.mate {
            let m = move_uci(self.tree.nodes[root.first_child as usize + k as usize].mv.as_ref().unwrap());
            return Ok(SearchOut { best: m.clone(), sims: 0, value: 1.0, critical: root.critical, visits: vec![(m, 1, 1.0)], stopped_early: true });
        }
        if root.n_children == 1 {
            let m = move_uci(self.tree.nodes[root.first_child as usize].mv.as_ref().unwrap());
            return Ok(SearchOut { best: m.clone(), sims: 0, value: root.value, critical: root.critical, visits: vec![(m, 1, root.value as f64)], stopped_early: true });
        }
        let budget = if prm.adaptive && root.critical > 0.5 { (prm.max_sims as f64 * prm.critical_bonus) as usize } else { prm.max_sims };
        let mut sims = 0usize;
        let mut stopped_early = false;
        while sims < budget {
            let (c_puct, fpu, batch) = (self.c_puct, self.fpu_reduction, self.batch);
            let tree = &mut self.tree;
            let mut leaves = Vec::with_capacity(batch);
            for _ in 0..batch.min(budget - sims) {
                let mut pos = root_pos.clone();
                let mut h = history.clone();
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
                    tree.nodes[n].n += 1;
                    tree.nodes[n].w -= 1.0;
                }
                leaves.push(Leaf { pos, node, path, terminal });
            }
            sims += leaves.len();
            let mut todo_nodes: Vec<usize> = Vec::new();
            let mut todo_pos: Vec<Chess> = Vec::new();
            for l in &leaves {
                if l.terminal.is_none() && !self.tree.nodes[l.node].expanded && !todo_nodes.contains(&l.node) {
                    todo_nodes.push(l.node);
                    todo_pos.push(l.pos.clone());
                }
            }
            if !todo_pos.is_empty() {
                let evals = self.evaluate_batch(ev, &todo_pos)?;
                for ((n, p), e) in todo_nodes.iter().zip(todo_pos.iter()).zip(evals.iter()) {
                    self.tree.expand(*n, p, e);
                }
            }
            for l in &leaves {
                let v = l.terminal.unwrap_or(self.tree.nodes[l.node].value) as f64;
                let mut sign = -1.0;
                for &n in l.path.iter().rev() {
                    self.tree.nodes[n].w += 1.0 + sign * v;
                    sign = -sign;
                }
            }
            if let Some((m, n, q)) = self.summary().first() {
                on_batch(sims, m, *n, *q);
            }
            if deadline.is_some_and(|d| Instant::now() >= d) || stop() {
                break;
            }
            if prm.adaptive && sims >= prm.min_sims {
                let mut visits: Vec<u32> = self.tree.children(0).map(|c| self.tree.nodes[c].n).collect();
                visits.sort_unstable_by(|a, b| b.cmp(a));
                let top = visits[0] as usize;
                let second = visits.get(1).copied().unwrap_or(0) as usize;
                if top - second.min(top) > budget - sims {
                    stopped_early = true;
                    break;
                }
                let total: usize = visits.iter().map(|&v| v as usize).sum();
                if self.tree.nodes[0].critical < 0.3 && top as f64 / total.max(1) as f64 >= prm.easy_share && sims >= 2 * prm.min_sims {
                    stopped_early = true;
                    break;
                }
            }
        }
        let visits = self.summary();
        let best = visits.first().map(|x| x.0.clone()).unwrap();
        let r = &self.tree.nodes[0];
        Ok(SearchOut { best, sims, value: r.value, critical: r.critical, visits, stopped_early })
    }
}
