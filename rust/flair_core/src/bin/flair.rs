//! Flair, moteur d'échecs UCI autonome : un seul exécutable + le réseau (flair.onnx) + ONNX Runtime.
//! Aucune dépendance Python. Utilise le meilleur accélérateur disponible :
//! GPU NVIDIA (CUDA), n'importe quel GPU sous Windows (DirectML), Neural Engine des Mac (Core ML), sinon le processeur.
//!
//! Fichiers attendus à côté de l'exécutable : flair.onnx, la bibliothèque ONNX Runtime, et en option
//! book.json.gz (livre d'ouvertures) et un dossier syzygy/ (tables de finales).

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use flair_core::book::Book;
use flair_core::core::{move_uci, parse_position, Engine, Params};
use flair_core::net::OrtNet;
use shakmaty::{CastlingMode, Chess, Position};
use shakmaty_syzygy::Tablebase;

const NAME: &str = concat!("Flair ", env!("CARGO_PKG_VERSION"));

fn exe_dir() -> PathBuf {
    std::env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)).unwrap_or_else(|| PathBuf::from("."))
}

fn say(s: &str) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{s}");
    let _ = out.flush();
}

fn cp(q: f64) -> i64 {
    let q = q.clamp(-0.999, 0.999);
    (290.68 * (1.548 * q).tan()).round() as i64
}

#[derive(Clone)]
struct Options {
    model: String,
    device: String,
    threads: usize,
    batch: usize,
    book: String,
    own_book: bool,
    syzygy: String,
    max_nodes: usize,
    move_overhead: u64,
}

impl Options {
    fn new() -> Self {
        let d = exe_dir();
        let s = |p: PathBuf| p.to_string_lossy().to_string();
        Options {
            model: s(d.join("flair.onnx")),
            device: "auto".into(),
            threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(8),
            batch: 128,
            book: s(d.join("book.json.gz")),
            own_book: true,
            syzygy: s(d.join("syzygy")),
            max_nodes: 0,
            move_overhead: 100,
        }
    }

    fn print(&self) {
        say(&format!("option name Model type string default {}", self.model));
        say("option name Device type combo default auto var auto var cuda var directml var coreml var ane var cpu");
        say(&format!("option name Threads type spin default {} min 1 max 256", self.threads));
        say(&format!("option name Batch type spin default {} min 1 max 1024", self.batch));
        say(&format!("option name Book type string default {}", self.book));
        say("option name OwnBook type check default true");
        say(&format!("option name SyzygyPath type string default {}", self.syzygy));
        say("option name MaxNodes type spin default 0 min 0 max 100000000");
        say("option name MoveOverhead type spin default 100 min 0 max 5000");
    }

    fn set(&mut self, name: &str, value: &str) -> bool {
        match name.to_ascii_lowercase().as_str() {
            "model" => self.model = value.into(),
            "device" => self.device = value.to_ascii_lowercase(),
            "threads" => self.threads = value.parse().unwrap_or(self.threads),
            "batch" => self.batch = value.parse().unwrap_or(self.batch),
            "book" => self.book = value.into(),
            "ownbook" => self.own_book = value.eq_ignore_ascii_case("true"),
            "syzygypath" => self.syzygy = value.into(),
            "maxnodes" => self.max_nodes = value.parse().unwrap_or(0),
            "moveoverhead" => self.move_overhead = value.parse().unwrap_or(100),
            _ => return false,
        }
        true
    }
}

struct State {
    opts: Options,
    engine: Engine,
    net: Option<OrtNet>,
    book: Option<Book>,
    tb: Option<Tablebase<Chess>>,
    loaded: bool,
    /// simulations par seconde mesurées, pour répartir le temps
    rate: f64,
}

impl State {
    fn load(&mut self) -> Result<(), String> {
        if self.loaded {
            return Ok(());
        }
        let o = self.opts.clone();
        let net = OrtNet::load(Path::new(&o.model), &o.device, o.threads, o.batch)?;
        self.engine = Engine::new(1.8, 0.25, o.batch, 400_000);
        self.net = Some(net);
        self.book = if o.own_book && Path::new(&o.book).exists() { Book::load(&o.book).ok() } else { None };
        self.tb = None;
        if Path::new(&o.syzygy).is_dir() {
            let mut tb = Tablebase::new();
            if tb.add_directory(&o.syzygy).map(|n| n > 0).unwrap_or(false) {
                self.tb = Some(tb);
            }
        }
        // échauffement : premières passes du réseau (compilation Core ML / GPU)
        let mut noop = || false;
        let mut quiet = |_: usize, _: &str, _: u32, _: f64| {};
        let prm = Params { max_sims: 256, adaptive: false, ..Params::default() };
        let start = Chess::default();
        let fen = shakmaty::fen::Fen::from_position(&start, shakmaty::EnPassantMode::Legal).to_string();
        self.engine.search(self.net.as_mut().unwrap(), &fen, &[], &prm, &mut noop, &mut quiet)?;
        self.engine.clear();
        say(&format!(
            "info string Flair prêt · réseau {} · accélérateur demandé : {} · livre : {} · tables : {}",
            o.model, o.device, if self.book.is_some() { "oui" } else { "non" },
            self.tb.as_ref().map(|t| format!("{} pièces", t.max_pieces())).unwrap_or_else(|| "non".into())
        ));
        self.loaded = true;
        Ok(())
    }
}

struct Go {
    movetime: Option<u64>,
    wtime: Option<u64>,
    btime: Option<u64>,
    winc: u64,
    binc: u64,
    movestogo: Option<u64>,
    nodes: Option<usize>,
    infinite: bool,
}

fn parse_go(tokens: &[&str]) -> Go {
    let mut g = Go { movetime: None, wtime: None, btime: None, winc: 0, binc: 0, movestogo: None, nodes: None, infinite: false };
    let mut i = 0;
    while i < tokens.len() {
        let v = tokens.get(i + 1).and_then(|s| s.parse::<u64>().ok());
        match tokens[i] {
            "movetime" => g.movetime = v,
            "wtime" => g.wtime = v,
            "btime" => g.btime = v,
            "winc" => g.winc = v.unwrap_or(0),
            "binc" => g.binc = v.unwrap_or(0),
            "movestogo" => g.movestogo = v,
            "nodes" => g.nodes = v.map(|n| n as usize),
            "infinite" => {
                g.infinite = true;
                i += 1;
                continue;
            }
            _ => {
                i += 1;
                continue;
            }
        }
        i += 2;
    }
    g
}

fn think(state: &Arc<Mutex<State>>, fen: &str, moves: &[String], go: &Go, stop: &Arc<AtomicBool>) {
    let mut st = state.lock().unwrap();
    if let Err(e) = st.load() {
        say(&format!("info string erreur : {e}"));
        let (pos, _) = parse_position(fen, moves).unwrap();
        if let Some(m) = pos.legal_moves().first() {
            say(&format!("bestmove {}", move_uci(m)));
        }
        return;
    }
    let (pos, _) = match parse_position(fen, moves) {
        Ok(p) => p,
        Err(e) => {
            say(&format!("info string erreur : {e}"));
            return;
        }
    };
    if pos.legal_moves().is_empty() {
        say("bestmove 0000");
        return;
    }
    let ply = 2 * (u32::from(pos.fullmoves()) - 1) + u32::from(pos.turn() == shakmaty::Color::Black);
    if let Some(book) = &st.book {
        if let Some(m) = book.pick(&pos, ply) {
            say("info string coup du livre");
            say(&format!("bestmove {}", move_uci(&m)));
            return;
        }
    }
    if let Some(tb) = &st.tb {
        if pos.board().occupied().count() <= tb.max_pieces() && pos.castles().is_empty() {
            if let Ok(Some((m, _))) = tb.best_move(&pos) {
                say("info string coup des tables de finales");
                say(&format!("bestmove {}", move_uci(&m)));
                return;
            }
        }
    }
    // répartition du temps
    let overhead = st.opts.move_overhead as f64 / 1000.0;
    let (time_limit, max_sims) = if st.opts.max_nodes > 0 {
        (None, st.opts.max_nodes)
    } else if let Some(n) = go.nodes {
        (None, n)
    } else if go.infinite {
        (None, 1_000_000_000)
    } else if let Some(mt) = go.movetime {
        let t = (mt as f64 / 1000.0 - overhead).max(0.05);
        (Some(t), ((st.rate * t) as usize).max(32))
    } else {
        let white = pos.turn() == shakmaty::Color::White;
        let left = (if white { go.wtime } else { go.btime }).unwrap_or(60_000) as f64 / 1000.0;
        let inc = (if white { go.winc } else { go.binc }) as f64 / 1000.0;
        let mtg = go.movestogo.unwrap_or(30).max(10) as f64;
        let t = ((left / mtg + 0.8 * inc).min(left * 0.3) - overhead).max(0.05);
        (Some(t), ((st.rate * t) as usize).max(32))
    };
    let prm = Params { max_sims, adaptive: true, time_limit, ..Params::default() };
    let t0 = Instant::now();
    let mut last = Instant::now();
    let stop2 = stop.clone();
    let mut stop_fn = move || stop2.load(Ordering::Relaxed);
    let mut info = |sims: usize, m: &str, _n: u32, q: f64| {
        if last.elapsed().as_secs_f64() >= 0.5 {
            last = Instant::now();
            let el = t0.elapsed().as_secs_f64();
            let depth = (sims.max(2) as f64).log2() as u32;
            say(&format!("info depth {depth} nodes {sims} nps {} score cp {} time {} pv {m}", (sims as f64 / el.max(1e-6)) as u64, cp(q), (el * 1000.0) as u64));
        }
    };
    let State { engine, net, .. } = &mut *st;
    let r = engine.search(net.as_mut().unwrap(), fen, moves, &prm, &mut stop_fn, &mut info);
    match r {
        Ok(r) => {
            let el = t0.elapsed().as_secs_f64();
            if r.sims > 64 && el > 0.05 {
                st.rate = 0.7 * st.rate + 0.3 * r.sims as f64 / el;
            }
            let q = r.visits.first().map(|v| v.2).unwrap_or(r.value as f64);
            say(&format!("info depth {} nodes {} nps {} score cp {} time {} pv {}", (r.sims.max(2) as f64).log2() as u32, r.sims, (r.sims as f64 / el.max(1e-6)) as u64, cp(q), (el * 1000.0) as u64, r.best));
            say(&format!("bestmove {}", r.best));
        }
        Err(e) => {
            say(&format!("info string erreur : {e}"));
            if let Some(m) = pos.legal_moves().first() {
                say(&format!("bestmove {}", move_uci(m)));
            }
        }
    }
}

fn main() {
    let state = Arc::new(Mutex::new(State { opts: Options::new(), engine: Engine::new(1.8, 0.25, 128, 400_000), net: None, book: None, tb: None, loaded: false, rate: 1000.0 }));
    let stop = Arc::new(AtomicBool::new(false));
    let mut worker: Option<thread::JoinHandle<()>> = None;
    let start_fen = shakmaty::fen::Fen::from_position(&Chess::default(), shakmaty::EnPassantMode::Legal).to_string();
    let mut fen = start_fen.clone();
    let mut moves: Vec<String> = Vec::new();
    let _ = CastlingMode::Standard;

    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let tokens: Vec<&str> = line.split_whitespace().collect();
        let Some(&cmd) = tokens.first() else { continue };
        match cmd {
            "uci" => {
                say(&format!("id name {NAME}"));
                say("id author Tymon Jasiukiewicz & Claude");
                state.lock().unwrap().opts.print();
                say("uciok");
            }
            "isready" => {
                if worker.as_ref().is_none_or(|w| w.is_finished()) {
                    if let Err(e) = state.lock().unwrap().load() {
                        say(&format!("info string erreur : {e}"));
                    }
                }
                say("readyok");
            }
            "setoption" => {
                if let Some(i) = tokens.iter().position(|t| *t == "name") {
                    let j = tokens.iter().position(|t| *t == "value").unwrap_or(tokens.len());
                    let name = tokens[i + 1..j].join(" ");
                    let value = if j < tokens.len() { tokens[j + 1..].join(" ") } else { String::new() };
                    let mut st = state.lock().unwrap();
                    if st.opts.set(&name, &value) {
                        st.loaded = false;
                    }
                }
            }
            "ucinewgame" => {
                if let Some(w) = worker.take() {
                    stop.store(true, Ordering::Relaxed);
                    let _ = w.join();
                }
                state.lock().unwrap().engine.clear();
                fen = start_fen.clone();
                moves.clear();
            }
            "position" => {
                let mi = tokens.iter().position(|t| *t == "moves");
                fen = if tokens.get(1) == Some(&"fen") { tokens[2..mi.unwrap_or(tokens.len())].join(" ") } else { start_fen.clone() };
                moves = mi.map(|i| tokens[i + 1..].iter().map(|s| s.to_string()).collect()).unwrap_or_default();
            }
            "go" => {
                if let Some(w) = worker.take() {
                    stop.store(true, Ordering::Relaxed);
                    let _ = w.join();
                }
                stop.store(false, Ordering::Relaxed);
                let go = parse_go(&tokens[1..]);
                let (st, sp, f, m) = (state.clone(), stop.clone(), fen.clone(), moves.clone());
                worker = Some(thread::spawn(move || think(&st, &f, &m, &go, &sp)));
            }
            "stop" => {
                stop.store(true, Ordering::Relaxed);
                if let Some(w) = worker.take() {
                    let _ = w.join();
                }
            }
            "quit" => {
                stop.store(true, Ordering::Relaxed);
                if let Some(w) = worker.take() {
                    let _ = w.join();
                }
                break;
            }
            _ => {}
        }
    }
}
