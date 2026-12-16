//! Le réseau de Flair via ONNX Runtime : GPU NVIDIA (CUDA), n'importe quel GPU sous Windows (DirectML),
//! Neural Engine / GPU Apple (Core ML), ou processeur. La bibliothèque ONNX Runtime est chargée à l'exécution.

use std::path::{Path, PathBuf};

use ort::ep;
use ort::session::Session;
use ort::value::Tensor;

use crate::core::{Evaluate, N_PLANES};

pub struct OrtNet {
    _env: ort::environment::Environment,
    session: Session,
    /// taille de lot fixe (complétée par des positions vides) : Core ML et DirectML préfèrent des formes constantes
    fixed_batch: Option<usize>,
    pub device: String,
}

/// Où chercher la bibliothèque ONNX Runtime : $ORT_DYLIB_PATH, puis à côté de l'exécutable (ou dans lib/).
pub fn find_runtime() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("ORT_DYLIB_PATH") {
        return Some(PathBuf::from(p));
    }
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    let names: &[&str] = if cfg!(windows) {
        &["onnxruntime.dll"]
    } else if cfg!(target_os = "macos") {
        &["libonnxruntime.dylib"]
    } else {
        &["libonnxruntime.so"]
    };
    for d in [dir.to_path_buf(), dir.join("lib")] {
        for n in names {
            if d.join(n).exists() {
                return Some(d.join(n));
            }
        }
        if let Ok(rd) = std::fs::read_dir(&d) {
            for e in rd.flatten() {
                let f = e.file_name().to_string_lossy().to_string();
                if names.iter().any(|n| f.starts_with(n.trim_end_matches(".dll").trim_end_matches(".dylib").trim_end_matches(".so")) && (f.contains(".so") || f.ends_with(".dylib") || f.ends_with(".dll"))) {
                    return Some(e.path());
                }
            }
        }
    }
    None
}

impl OrtNet {
    /// device : "auto", "cuda", "directml", "coreml", "ane", "cpu".
    pub fn load(model: &Path, device: &str, threads: usize, batch: usize) -> Result<OrtNet, String> {
        let lib = find_runtime().ok_or("bibliothèque ONNX Runtime introuvable (onnxruntime.dll / libonnxruntime.* à côté de l'exécutable)")?;
        let env = ort::init_from(&lib)
            .map_err(|e| format!("{} : {e}", lib.display()))?
            .with_name("flair")
            .build()
            .map_err(|e| e.to_string())?;
        let mut eps = Vec::new();
        let want = |d: &str| device == "auto" || device == d;
        if want("cuda") {
            eps.push(ep::CUDA::default().build());
        }
        if want("directml") {
            eps.push(ep::DirectML::default().build());
        }
        if want("coreml") || device == "ane" {
            let units = if device == "ane" { ep::coreml::ComputeUnits::CPUAndNeuralEngine } else { ep::coreml::ComputeUnits::All };
            eps.push(ep::CoreML::default().with_compute_units(units).with_model_format(ep::coreml::ModelFormat::MLProgram).build());
        }
        let b = Session::builder(&env).map_err(|e| e.to_string())?;
        let b = b.with_intra_threads(threads.max(1)).map_err(|e| e.to_string())?;
        let mut b = b.with_execution_providers(eps).map_err(|e| e.to_string())?;
        let session = b.commit_from_file(model).map_err(|e| format!("{} : {e}", model.display()))?;
        let fixed = matches!(device, "coreml" | "ane" | "directml") || (device == "auto" && !cfg!(target_os = "linux"));
        Ok(OrtNet { _env: env, session, fixed_batch: fixed.then_some(batch.max(1)), device: device.to_string() })
    }
}

impl Evaluate for OrtNet {
    fn eval(&mut self, planes: &[f32], n: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), String> {
        let per = N_PLANES * 64;
        let mut pol = Vec::with_capacity(n * crate::core::N_POLICY);
        let mut wdl = Vec::with_capacity(n * 3);
        let mut aux = Vec::with_capacity(n * 2);
        let chunk = self.fixed_batch.unwrap_or(n.max(1));
        let mut start = 0;
        while start < n {
            let m = chunk.min(n - start);
            let b = if self.fixed_batch.is_some() { chunk } else { m };
            let mut x = vec![0f32; b * per];
            x[..m * per].copy_from_slice(&planes[start * per..(start + m) * per]);
            let t = Tensor::from_array(([b, N_PLANES, 8, 8], x)).map_err(|e| e.to_string())?;
            let out = self.session.run(ort::inputs!["x" => t]).map_err(|e| e.to_string())?;
            let (_, p) = out["policy"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            let (_, w) = out["wdl"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            let (_, a) = out["aux"].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
            pol.extend_from_slice(&p[..m * crate::core::N_POLICY]);
            wdl.extend_from_slice(&w[..m * 3]);
            aux.extend_from_slice(&a[..m * 2]);
            start += m;
        }
        Ok((pol, wdl, aux))
    }
}
