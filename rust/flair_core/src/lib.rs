//! Flair en Rust : `core` (recherche, sans Python), le module Python `flair_core` (fonction « python »)
//! et l'exécutable autonome `flair` (fonction « standalone », réseau via ONNX Runtime).

pub mod core;
#[cfg(feature = "standalone")]
pub mod book;
#[cfg(feature = "standalone")]
pub mod net;

#[cfg(feature = "python")]
mod python {
    use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;
    use shakmaty::{Color, Position};

    use crate::core::{board_planes, move_index, move_uci, parse_position, Engine, Evaluate, Params, N_PLANES, N_POLICY};

    struct PyEval<'py> {
        py: Python<'py>,
        f: &'py Py<PyAny>,
    }

    impl Evaluate for PyEval<'_> {
        fn eval(&mut self, planes: &[f32], n: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
            let run = || -> PyResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
                let x = PyArray1::from_slice(self.py, planes).reshape([n, N_PLANES, 8, 8])?;
                let res = self.f.call1(self.py, (x,))?;
                let (pl, wdl, aux): (PyReadonlyArray2<f32>, PyReadonlyArray2<f32>, PyReadonlyArray2<f32>) = res.extract(self.py)?;
                if pl.shape()[1] != N_POLICY {
                    return Err(PyValueError::new_err("la policy doit avoir 4168 colonnes"));
                }
                Ok((pl.as_slice()?.to_vec(), wdl.as_slice()?.to_vec(), aux.as_slice()?.to_vec()))
            };
            run().map_err(|e| e.to_string())
        }
    }

    /// Recherche MCTS en Rust ; le réseau est une fonction Python (N,18,8,8) -> (policy, wdl, aux).
    #[pyclass]
    pub struct Search {
        evaluate: Py<PyAny>,
        engine: Engine,
    }

    #[pymethods]
    impl Search {
        #[new]
        #[pyo3(signature = (evaluate, c_puct=1.8, fpu_reduction=0.25, batch=128, cache_size=400_000))]
        fn new(evaluate: Py<PyAny>, c_puct: f64, fpu_reduction: f64, batch: usize, cache_size: usize) -> Self {
            Search { evaluate, engine: Engine::new(c_puct, fpu_reduction, batch, cache_size) }
        }

        #[getter]
        fn positions(&self) -> u64 {
            self.engine.positions
        }

        fn clear(&mut self) {
            self.engine.clear();
        }

        /// Renvoie (coup UCI, simulations, value de la racine, critical, [(coup, visites, q)], arrêt anticipé).
        #[pyo3(signature = (fen, moves, max_sims=800, adaptive=true, min_sims=16, easy_share=0.92, critical_bonus=2.0, time_limit=None, stop=None, on_batch=None, root_noise=None, noise_eps=0.25))]
        #[allow(clippy::too_many_arguments)]
        fn search(
            &mut self, py: Python<'_>, fen: &str, moves: Vec<String>, max_sims: usize, adaptive: bool, min_sims: usize,
            easy_share: f64, critical_bonus: f64, time_limit: Option<f64>, stop: Option<Py<PyAny>>, on_batch: Option<Py<PyAny>>,
            root_noise: Option<Vec<f32>>, noise_eps: f32,
        ) -> PyResult<(String, usize, f32, f32, Vec<(String, u32, f64)>, bool)> {
            let prm = Params { max_sims, adaptive, min_sims, easy_share, critical_bonus, time_limit, root_noise, noise_eps };
            let mut ev = PyEval { py, f: &self.evaluate };
            let mut err: Option<PyErr> = None;
            let mut stop_fn = || match &stop {
                Some(f) => f.call0(py).and_then(|r| r.is_truthy(py)).unwrap_or(false),
                None => false,
            };
            let mut batch_fn = |sims: usize, m: &str, n: u32, q: f64| {
                if let Some(cb) = &on_batch {
                    if let Err(e) = cb.call1(py, (sims, m.to_string(), n, q)) {
                        err.get_or_insert(e);
                    }
                }
            };
            let r = self.engine.search(&mut ev, fen, &moves, &prm, &mut stop_fn, &mut batch_fn).map_err(PyValueError::new_err)?;
            if let Some(e) = err {
                return Err(e);
            }
            Ok((r.best, r.sims, r.value, r.critical, r.visits, r.stopped_early))
        }
    }

    /// Encode une position (FEN + coups) en 18 plans, pour vérifier l'accord avec l'encodage Python.
    #[pyfunction]
    fn encode<'py>(py: Python<'py>, fen: &str, moves: Vec<String>) -> PyResult<Bound<'py, PyAny>> {
        let (pos, _) = parse_position(fen, &moves).map_err(PyValueError::new_err)?;
        let mut planes = vec![0f32; N_PLANES * 64];
        board_planes(&pos, &mut planes);
        Ok(PyArray1::from_vec(py, planes).reshape([N_PLANES, 8, 8])?.into_any())
    }

    /// Coups légaux (UCI) et leurs indices de policy, dans l'ordre de shakmaty.
    #[pyfunction]
    fn legal_indices(fen: &str, moves: Vec<String>) -> PyResult<Vec<(String, usize)>> {
        let (pos, _) = parse_position(fen, &moves).map_err(PyValueError::new_err)?;
        let flip = pos.turn() == Color::Black;
        Ok(pos.legal_moves().iter().map(|m| (move_uci(m), move_index(m, flip))).collect())
    }

    /// Clé de hachage (polyglot) d'une position, en hexadécimal, pour vérifier le livre d'ouvertures.
    #[pyfunction]
    fn zobrist(fen: &str, moves: Vec<String>) -> PyResult<String> {
        let (pos, _) = parse_position(fen, &moves).map_err(PyValueError::new_err)?;
        Ok(format!("{:016x}", crate::core::hash(&pos)))
    }

    #[pymodule]
    fn flair_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<Search>()?;
        m.add_function(wrap_pyfunction!(encode, m)?)?;
        m.add_function(wrap_pyfunction!(legal_indices, m)?)?;
        m.add_function(wrap_pyfunction!(zobrist, m)?)?;
        m.add("N_PLANES", N_PLANES)?;
        m.add("N_POLICY", N_POLICY)?;
        Ok(())
    }
}
