//! Livre d'ouvertures (même format et mêmes règles que flair/book.py) :
//! { "<clé polyglot hexa>": [[coup uci, parties, score], ...] }, gzippé ou non.

use std::collections::HashMap;
use std::io::Read;

use rand::Rng;
use shakmaty::uci::UciMove;
use shakmaty::{Chess, Move};

use crate::core::hash;

pub struct Book {
    entries: HashMap<u64, Vec<(String, f64, f64)>>,
    pub max_ply: u32,
    min_games: f64,
    min_share: f64,
    max_score_drop: f64,
}

impl Book {
    pub fn load(path: &str) -> Result<Book, String> {
        let raw = std::fs::read(path).map_err(|e| format!("{path} : {e}"))?;
        let text = if path.ends_with(".gz") {
            let mut s = String::new();
            flate2::read::GzDecoder::new(&raw[..]).read_to_string(&mut s).map_err(|e| e.to_string())?;
            s
        } else {
            String::from_utf8(raw).map_err(|e| e.to_string())?
        };
        let json: HashMap<String, Vec<(String, f64, f64)>> = serde_json::from_str(&text).map_err(|e| e.to_string())?;
        let entries = json.into_iter().filter_map(|(k, v)| u64::from_str_radix(&k, 16).ok().map(|k| (k, v))).collect();
        Ok(Book { entries, max_ply: 20, min_games: 20.0, min_share: 0.05, max_score_drop: 0.06 })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Coup du livre (tirage pondéré parmi les coups populaires qui réussissent presque aussi bien que le meilleur).
    pub fn pick(&self, pos: &Chess, ply: u32) -> Option<Move> {
        if ply >= self.max_ply {
            return None;
        }
        let moves = self.entries.get(&hash(pos))?;
        let total: f64 = moves.iter().map(|m| m.1).sum();
        if total < self.min_games {
            return None;
        }
        let ok: Vec<(Move, f64, f64)> = moves
            .iter()
            .filter(|m| m.1 >= self.min_share * total)
            .filter_map(|(u, n, s)| u.parse::<UciMove>().ok()?.to_move(pos).ok().map(|m| (m, *n, *s)))
            .collect();
        if ok.is_empty() {
            return None;
        }
        let nmax = ok.iter().map(|m| m.1).fold(0.0, f64::max);
        let best = ok.iter().filter(|m| m.1 >= 0.2 * nmax).map(|m| m.2).fold(f64::NEG_INFINITY, f64::max);
        let cand: Vec<&(Move, f64, f64)> = ok.iter().filter(|m| m.2 >= best - self.max_score_drop).collect();
        let sum: f64 = cand.iter().map(|m| m.1).sum();
        let mut r = rand::rng().random::<f64>() * sum;
        for c in &cand {
            r -= c.1;
            if r <= 0.0 {
                return Some(c.0.clone());
            }
        }
        cand.last().map(|c| c.0.clone())
    }
}

